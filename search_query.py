import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings

VECTOR_DIR = "vectordb"

def main():
    embedder = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.load_local(VECTOR_DIR, embedder, allow_dangerous_deserialization=True)

    print("Enter your question:")
    while True:
        q = input("\n> ")
        if not q:
            break

        docs = db.similarity_search(q, k=5)

        print("\nTop Retrieved Chunks:\n")
        for i, d in enumerate(docs, 1):
            print(f"--- Chunk {i} (from {d.metadata.get('source')}) ---")
            print(d.page_content[:500], "\n")

if __name__ == "__main__":
    main()
