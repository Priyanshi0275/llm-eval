"""
rag.py  (Bonus: small RAG setup)
Splits kb/tadka_policies.md into one chunk per "## " section, stores the chunks
in a local ChromaDB, and retrieves the most relevant ones for a customer message.

Setup:
    pip install chromadb
    (the first run downloads Chroma's default small embedding model, ~80 MB)
Run:
    python rag.py          builds the index and tests a few Hinglish queries
Use in other scripts:
    import rag
    hits = rag.retrieve("order cancel karna hai", k=3)
    context = rag.format_context(hits)
"""
import re
from pathlib import Path

KB_PATH = Path("kb/tadka_policies.md")
DB_DIR = "chroma_db"
COLLECTION = "tadka_policies"


def load_chunks():
    """One chunk per '## ' section (each section is a single policy)."""
    text = KB_PATH.read_text(encoding="utf-8")
    chunks = []
    for part in re.split(r"\n(?=## )", text):
        part = part.strip()
        if not part.startswith("## "):
            continue                              # skips the top '# title' line
        title = part.split("\n", 1)[0][3:].strip()
        chunks.append({
            "id": re.sub(r"\W+", "-", title.lower()).strip("-"),
            "title": title,
            "text": part,
        })
    return chunks


def get_collection(rebuild=False):
    import chromadb                               # imported here so load_chunks works without it
    client = chromadb.PersistentClient(path=DB_DIR)
    if rebuild:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    col = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    if col.count() == 0:                          # index once, reuse afterwards
        chunks = load_chunks()
        col.add(ids=[c["id"] for c in chunks],
                documents=[c["text"] for c in chunks],
                metadatas=[{"title": c["title"]} for c in chunks])
    return col


def retrieve(query, k=3):
    col = get_collection()
    res = col.query(query_texts=[query], n_results=k)
    return [{"title": m["title"], "text": d, "distance": round(dist, 3)}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0],
                                  res["distances"][0])]


def format_context(hits):
    return "\n\n".join(h["text"] for h in hits)


if __name__ == "__main__":
    get_collection(rebuild=True)
    print(f"Indexed {len(load_chunks())} policy chunks into ./{DB_DIR}\n")
    queries = [
        "mera order kyo late hai? literally 20 min se wait krrhe hai.",
        "mujhe order cancel krna hai aur refund chahiye mujhe nhi pata aur kuch.",
        "kitna ganda khaya worst service by your company. poora stale khaana hai smell aarhi hai",
        "delivery wale bhaiya ne badtameezi ki",
        "refund kab milega",
    ]
    for q in queries:
        print("Q:", q)
        for h in retrieve(q, k=3):
            print(f"   {h['distance']:.3f}  {h['title']}")
        print()