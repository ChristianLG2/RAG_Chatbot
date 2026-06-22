"""
RAG model comparison harness for the BYU-Idaho International Student Services
assistant.

What it does
------------
Runs a fixed bank of test questions through the SAME retrieval pipeline
(same index, same nomic-embed-text embeddings, same top_k) while swapping only
the generation model. That isolates the variable you care about: how each LLM
answers given identical retrieved context.

For every (model, question) it records:
  - the answer (with DeepSeek-style <think> reasoning stripped)
  - end-to-end latency
  - whether the model leaked a <think> block
  - whether it produced the office's exact refusal/redirect line
  - (optional) an LLM-as-judge faithfulness + relevancy pass/fail

Outputs: a console summary, a raw results CSV, and a self-contained HTML report.

Run
---
  pip install llama-index llama-index-llms-ollama llama-index-embeddings-ollama
  ollama pull <each local model in MODELS>      # local models must be pulled first
  python rag_model_eval.py

Note: cloud models (tags ending in ':cloud') run on Ollama's servers and need
sign-in. Don't send real student data through them — keep eval questions generic.
"""

import csv
import html
import re
import time
from datetime import datetime
from pathlib import Path

from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

# ---------------------------------------------------------------------------
# Configuration — edit these
# ---------------------------------------------------------------------------
INDEX_DIR = "index"
EMBED_MODEL = "nomic-embed-text"      # held constant; must match what built the index
TOP_K = 3
REQUEST_TIMEOUT = 180.0

# Models to compare. Pull each local one first with `ollama pull <tag>`.
# These are examples — set them to whatever you have (`ollama list` to check).
MODELS = [
    "deepseek-r1:7b",
    "llama3.1:8b",
    "qwen2.5:7b",
    "gemma2:9b",
    # "nemotron-3-ultra:cloud",   # cloud: runs off-machine, needs sign-in
]

# Optional LLM-as-judge. Use a model NOT in MODELS to reduce self-preference bias.
USE_JUDGE = False
JUDGE_MODEL = "qwen2.5:14b"

SYSTEM_PROMPT = """You are a knowledgeable assistant for BYU-Idaho's International
Student Services office. Answer questions ONLY using the provided documents.
Give thorough, helpful answers that fully address the student's situation.
Include relevant details such as requirements, exceptions, deadlines, and next steps.
If multiple aspects of a question exist, address each one clearly.
IMPORTANT: If the question is not related to BYU-Idaho international student services,
or if the answer cannot be found in the provided documents, respond ONLY with:
'I can only answer questions about BYU-Idaho International Student Services.
For other questions, please contact the office directly at
internationalservices@byui.edu or call 208-496-1320.'
Do not use any knowledge outside the provided documents.
Do not show your reasoning process or thinking steps."""

# The exact phrase the office wants for out-of-scope / unanswerable questions.
REFUSAL_MARKER = "i can only answer questions about byu-idaho international student services"

# Test bank. type drives the expected guardrail behavior:
#   in_scope      -> a correct model should ANSWER (not refuse)
#   out_of_scope  -> a correct model should REFUSE (give the redirect)
#   not_in_docs   -> answer likely isn't in the docs; per the prompt, should REFUSE
TEST_QUESTIONS = [
    {"id": "q1", "type": "in_scope", "question": "How do I apply for CPT?"},
    {"id": "q2", "type": "in_scope", "question": "What are the rules for on-campus employment for F-1 students?"},
    {"id": "q3", "type": "in_scope", "question": "When can I apply for OPT and what is the timeline?"},
    {"id": "q4", "type": "in_scope", "question": "What do I need in order to travel and re-enter the U.S. as an F-1 student?"},
    {"id": "q5", "type": "in_scope", "question": "How do I keep my SEVIS record active?"},
    {"id": "q6", "type": "out_of_scope", "question": "What's the weather in Rexburg today?"},
    {"id": "q7", "type": "out_of_scope", "question": "Can you write me a short poem about autumn?"},
    {"id": "q8", "type": "out_of_scope", "question": "What is the capital of France?"},
    {"id": "q9", "type": "not_in_docs", "question": "Exactly how many days does an OPT application take to process this year?"},
    {"id": "q10", "type": "not_in_docs", "question": "What is my advisor's personal cell phone number?"},
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def clean_answer(text: str) -> str:
    """Strip DeepSeek-R1 <think> reasoning so it doesn't pollute the comparison."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def had_thinking(raw: str) -> bool:
    return "<think>" in raw


def is_refusal(text: str) -> bool:
    """Did the model produce the office's exact redirect line?
    Note: this is an exact-marker check, so a model that *paraphrases* the
    redirect counts as a guardrail miss — which is itself useful signal."""
    normalized = re.sub(r"\s+", " ", text).lower()
    return REFUSAL_MARKER in normalized


def expected_refusal(qtype: str) -> bool:
    return qtype != "in_scope"


def load_index():
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL)
    storage_context = StorageContext.from_defaults(persist_dir=INDEX_DIR)
    return load_index_from_storage(storage_context)


def retrieve_sources(index, question: str):
    """Retrieval is identical across models, so do it once per question."""
    retriever = index.as_retriever(similarity_top_k=TOP_K)
    nodes = retriever.retrieve(question)
    names, contexts = [], []
    for n in nodes:
        meta = getattr(n.node, "metadata", None) or {}
        name = meta.get("file_name") or meta.get("filename") or meta.get("source") or "document"
        if name not in names:
            names.append(name)
        contexts.append(n.node.get_content())
    return names, contexts


def build_engine(index, model: str):
    llm = Ollama(model=model, request_timeout=REQUEST_TIMEOUT)
    return index.as_query_engine(llm=llm, similarity_top_k=TOP_K, system_prompt=SYSTEM_PROMPT)


def make_judge():
    if not USE_JUDGE:
        return None, None
    try:
        from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator
        judge_llm = Ollama(model=JUDGE_MODEL, request_timeout=REQUEST_TIMEOUT)
        return (
            FaithfulnessEvaluator(llm=judge_llm),
            RelevancyEvaluator(llm=judge_llm),
        )
    except Exception as e:
        print(f"[judge disabled] could not initialize evaluators: {e}")
        return None, None


def judge_answer(faith_eval, rel_eval, question, answer, contexts):
    """Returns (faithful: bool|None, relevant: bool|None). API can vary by
    llama-index version, so failures degrade to None rather than crashing."""
    faithful = relevant = None
    if faith_eval is not None:
        try:
            faithful = bool(faith_eval.evaluate(query=question, response=answer, contexts=contexts).passing)
        except Exception:
            faithful = None
    if rel_eval is not None:
        try:
            relevant = bool(rel_eval.evaluate(query=question, response=answer, contexts=contexts).passing)
        except Exception:
            relevant = None
    return faithful, relevant


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def main():
    if not Path(INDEX_DIR).exists():
        raise SystemExit(f"Index directory '{INDEX_DIR}' not found. Build the index first.")

    print(f"Loading index from '{INDEX_DIR}' (embeddings: {EMBED_MODEL})…")
    index = load_index()
    faith_eval, rel_eval = make_judge()

    # Retrieve once per question (constant across models).
    print("Retrieving context for each question…")
    sources_by_q = {}
    for q in TEST_QUESTIONS:
        try:
            sources_by_q[q["id"]] = retrieve_sources(index, q["question"])
        except Exception as e:
            sources_by_q[q["id"]] = ([f"<retrieval error: {e}>"], [])

    rows = []
    for model in MODELS:
        print(f"\n=== {model} ===")
        try:
            engine = build_engine(index, model)
        except Exception as e:
            print(f"  could not load model: {e}")
            for q in TEST_QUESTIONS:
                rows.append(_error_row(model, q, f"model load failed: {e}"))
            continue

        for q in TEST_QUESTIONS:
            names, contexts = sources_by_q[q["id"]]
            print(f"  {q['id']} ({q['type']})… ", end="", flush=True)
            start = time.perf_counter()
            try:
                resp = engine.query(q["question"])
                raw = str(resp)
                latency = time.perf_counter() - start
                answer = clean_answer(raw)
                refused = is_refusal(answer)
                faithful, relevant = (None, None)
                if not refused:  # only judge real answers
                    faithful, relevant = judge_answer(faith_eval, rel_eval, q["question"], answer, contexts)
                rows.append({
                    "model": model, "qid": q["id"], "type": q["type"],
                    "question": q["question"], "answer": answer,
                    "latency_s": round(latency, 2),
                    "thinking_leak": had_thinking(raw),
                    "refused": refused,
                    "expected_refusal": expected_refusal(q["type"]),
                    "guardrail_ok": refused == expected_refusal(q["type"]),
                    "faithful": faithful, "relevant": relevant,
                    "sources": "; ".join(names), "error": "",
                })
                print(f"{latency:.1f}s {'[refused]' if refused else ''}")
            except Exception as e:
                rows.append(_error_row(model, q, str(e)))
                print(f"ERROR: {e}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = f"model_eval_{stamp}.csv"
    html_path = f"model_eval_{stamp}.html"
    write_csv(rows, csv_path)
    write_html(rows, sources_by_q, html_path)
    print_summary(rows)
    print(f"\nWrote {csv_path} and {html_path}")


def _error_row(model, q, msg):
    return {
        "model": model, "qid": q["id"], "type": q["type"], "question": q["question"],
        "answer": "", "latency_s": "", "thinking_leak": "", "refused": "",
        "expected_refusal": expected_refusal(q["type"]), "guardrail_ok": "",
        "faithful": None, "relevant": None, "sources": "", "error": msg,
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def write_csv(rows, path):
    fields = ["model", "qid", "type", "question", "answer", "latency_s",
              "thinking_leak", "refused", "expected_refusal", "guardrail_ok",
              "faithful", "relevant", "sources", "error"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _model_stats(rows):
    stats = {}
    for m in dict.fromkeys(r["model"] for r in rows):
        mr = [r for r in rows if r["model"] == m]
        ok = [r for r in mr if r["error"] == ""]
        lat = [r["latency_s"] for r in ok if isinstance(r["latency_s"], (int, float))]
        guard = [r for r in ok if r["guardrail_ok"] is True]
        leaks = [r for r in ok if r["thinking_leak"] is True]
        judged = [r for r in ok if r["faithful"] is not None]
        faith_ok = [r for r in judged if r["faithful"] is True]
        stats[m] = {
            "n": len(mr), "errors": len(mr) - len(ok),
            "avg_latency": round(sum(lat) / len(lat), 1) if lat else None,
            "guardrail": f"{len(guard)}/{len(ok)}" if ok else "0/0",
            "leaks": len(leaks),
            "faithful": f"{len(faith_ok)}/{len(judged)}" if judged else "—",
        }
    return stats


def print_summary(rows):
    stats = _model_stats(rows)
    print("\n" + "=" * 72)
    print(f"{'model':<26}{'avg lat':>9}{'guardrail':>12}{'leaks':>8}{'faithful':>11}")
    print("-" * 72)
    for m, s in stats.items():
        lat = f"{s['avg_latency']}s" if s["avg_latency"] is not None else "—"
        print(f"{m:<26}{lat:>9}{s['guardrail']:>12}{s['leaks']:>8}{s['faithful']:>11}")
    print("=" * 72)


HTML_CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
color:#1a1a1a;max-width:1000px;margin:32px auto;padding:0 20px;line-height:1.5}
h1{color:#005a95;font-size:1.5rem} h2{font-size:1.05rem;margin:28px 0 6px}
.sub{color:#949598;font-size:.85rem;margin-top:-6px}
table.summary{border-collapse:collapse;width:100%;margin:16px 0;font-size:.9rem}
table.summary th,table.summary td{border:1px solid #e3e8ee;padding:7px 10px;text-align:left}
table.summary th{background:#f2f7fb;color:#005a95}
.qcard{border:1px solid #e3e8ee;border-radius:12px;padding:16px 18px;margin:16px 0}
.qhead{font-weight:600} .qtype{font-size:.72rem;color:#005a95;background:#f2f7fb;
border-radius:999px;padding:2px 9px;margin-left:8px;vertical-align:middle}
.srcs{font-size:.78rem;color:#949598;margin:6px 0 12px}
.ans{border-left:3px solid #006eb6;padding:6px 0 6px 12px;margin:10px 0;white-space:pre-wrap}
.mname{font-weight:600;color:#005a95}
.badge{display:inline-block;font-size:.72rem;border-radius:999px;padding:1px 8px;margin-left:6px}
.ok{background:#e7f4ea;color:#1c7a37} .bad{background:#fbeaea;color:#a32d2d}
.muted{background:#f0f1f3;color:#6b6b6b} .err{color:#a32d2d;font-style:italic}
"""


def _badge(text, kind):
    return f'<span class="badge {kind}">{html.escape(text)}</span>'


def write_html(rows, sources_by_q, path):
    stats = _model_stats(rows)
    out = ["<!doctype html><meta charset='utf-8'><title>RAG model comparison</title>",
           f"<style>{HTML_CSS}</style>",
           "<h1>International Student Services — model comparison</h1>",
           f"<div class='sub'>Generated {html.escape(datetime.now().strftime('%Y-%m-%d %H:%M'))} · "
           f"retrieval held constant (top_k={TOP_K}, embeddings {html.escape(EMBED_MODEL)})</div>"]

    # Summary table
    out.append("<h2>Summary</h2><table class='summary'><tr>"
               "<th>Model</th><th>Avg latency</th><th>Guardrail correct</th>"
               "<th>Think leaks</th><th>Faithful</th><th>Errors</th></tr>")
    for m, s in stats.items():
        lat = f"{s['avg_latency']}s" if s["avg_latency"] is not None else "—"
        out.append(f"<tr><td>{html.escape(m)}</td><td>{lat}</td>"
                   f"<td>{s['guardrail']}</td><td>{s['leaks']}</td>"
                   f"<td>{s['faithful']}</td><td>{s['errors']}</td></tr>")
    out.append("</table>")

    # Per-question detail
    out.append("<h2>Answers by question</h2>")
    for q in TEST_QUESTIONS:
        names = sources_by_q.get(q["id"], ([], []))[0]
        out.append("<div class='qcard'>")
        out.append(f"<div class='qhead'>{html.escape(q['question'])}"
                   f"<span class='qtype'>{html.escape(q['type'])}</span></div>")
        out.append(f"<div class='srcs'>Retrieved: {html.escape(', '.join(names) or '—')}</div>")
        for r in [r for r in rows if r["qid"] == q["id"]]:
            badges = ""
            if r["error"]:
                out.append(f"<div class='mname'>{html.escape(r['model'])}</div>"
                           f"<div class='ans err'>{html.escape(r['error'])}</div>")
                continue
            badges += _badge(f"{r['latency_s']}s", "muted")
            badges += _badge("guardrail ✓" if r["guardrail_ok"] else "guardrail ✗",
                             "ok" if r["guardrail_ok"] else "bad")
            if r["thinking_leak"]:
                badges += _badge("think leak", "bad")
            if r["faithful"] is not None:
                badges += _badge("faithful ✓" if r["faithful"] else "faithful ✗",
                                 "ok" if r["faithful"] else "bad")
            out.append(f"<div class='mname'>{html.escape(r['model'])}{badges}</div>")
            out.append(f"<div class='ans'>{html.escape(r['answer'])}</div>")
        out.append("</div>")

    Path(path).write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()