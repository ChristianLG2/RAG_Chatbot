from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core.storage import StorageContext
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
import os

# Point to DeepSeek running in Ollama
Settings.llm = Ollama(model="deepseek-r1:7b", request_timeout=120.0)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

print("Loading documents from /data folder...")
documents = SimpleDirectoryReader("data").load_data()
print(f"Loaded {len(documents)} documents")

print("Building index — this takes a few minutes the first time...")
index = VectorStoreIndex.from_documents(documents, show_progress=True)

print("Saving index to /index folder...")
index.storage_context.persist(persist_dir="index")
print("Done. Run app.py to start the chatbot.")