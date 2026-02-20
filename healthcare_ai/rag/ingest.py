# rag/ingest.py
import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer

DATA_PATH = "../data"
DB_PATH = "vector_store.pkl"

model = SentenceTransformer("all-MiniLM-L6-v2")

documents = []
file_names = []

for file in os.listdir(DATA_PATH):
    with open(os.path.join(DATA_PATH, file), "r") as f:
        text = f.read()
        documents.append(text)
        file_names.append(file)

embeddings = model.encode(documents)

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

with open(DB_PATH, "wb") as f:
    pickle.dump((index, documents, file_names), f)

print("Vector DB built with", len(documents), "documents")
