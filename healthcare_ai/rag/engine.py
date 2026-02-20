# rag/engine.py
import faiss
import pickle
import ollama
from sentence_transformers import SentenceTransformer

DB_PATH = "rag/vector_store.pkl"

with open(DB_PATH, "rb") as f:
    index, documents, file_names = pickle.load(f)

model = SentenceTransformer("all-MiniLM-L6-v2")

def rag_answer(question: str):
    q_embedding = model.encode([question])
    distances, indices = index.search(q_embedding, k=1)

    score = distances[0][0]   # lower = more similar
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

    return {
        "answer": response["message"]["content"],
        "source": source,
        "score": score
    }
