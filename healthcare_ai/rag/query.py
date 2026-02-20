# rag/query.py
import faiss
import pickle
import ollama
from sentence_transformers import SentenceTransformer

DB_PATH = "vector_store.pkl"

with open(DB_PATH, "rb") as f:
    index, documents, file_names = pickle.load(f)

model = SentenceTransformer("all-MiniLM-L6-v2")

def ask(question):
    q_embedding = model.encode([question])
    distances, indices = index.search(q_embedding, k=1)

    context = documents[indices[0][0]]
    source = file_names[indices[0][0]]

    prompt = f"""
You are a medical assistant.
Answer ONLY from the context below.

Context:
{context}

Question:
{question}
"""

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\nSource:", source)
    print("Answer:", response["message"]["content"])

while True:
    q = input("\nAsk medical question: ")
    ask(q)
