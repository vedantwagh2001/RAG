import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from tqdm import tqdm

PDF_FOLDER = "pdfs"
VECTOR_DIR = "vectordb"

def load_pdfs():
    docs = []
    for f in os.listdir(PDF_FOLDER):
        if f.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(PDF_FOLDER, f))
            pages = loader.load()
            for p in pages:
                p.metadata["source"] = f
                docs.append(p)
    return docs

def main():
    print("Loading PDFs...")
    docs = load_pdfs()

    print("Splitting text...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    print("Embedding...")
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    if os.path.exists(VECTOR_DIR):
        db = FAISS.load_local(VECTOR_DIR, embeddings, allow_dangerous_deserialization=True)
        db.add_documents(chunks)
    else:
        db = FAISS.from_documents(chunks, embeddings)

    db.save_local(VECTOR_DIR)
    print("Vector DB saved!")

if __name__ == "__main__":
    main()
7