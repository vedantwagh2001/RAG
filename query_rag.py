# query_rag.py
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatOpenAI
from langchain import RetrievalQA

VECTORSTORE_DIR = os.environ.get("VECTORSTORE_DIR", "./vectordb")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.0"))

def load_vectorstore():
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    db = FAISS.load_local(VECTORSTORE_DIR, embeddings)
    return db

def main():
    if not os.path.exists(VECTORSTORE_DIR):
        raise SystemExit("Vectorstore not found. Run build_vectorstore.py first.")

    db = load_vectorstore()
    retriever = db.as_retriever(search_type="hybrid", search_kwargs={"k": 6})
    llm = ChatOpenAI(model=LLM_MODEL, temperature=TEMPERATURE)
    qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True)

    print("RAG ready. Type questions (empty line to exit).")
    while True:
        query = input("\n> ").strip()
        if not query:
            break
        res = qa(query)
        answer = res.get("result") or res.get("answer")
        sources = res.get("source_documents", [])
        print("\n--- Answer ---\n")
        print(answer)
        if sources:
            print("\n--- Sources ---")
            for doc in sources:
                src = doc.metadata.get("source", "unknown")
                # show a snippet and source
                snippet = doc.page_content[:300].replace("\n", " ")
                print(f"- {src}: \"{snippet}...\"")

if __name__ == "__main__":
    main()
