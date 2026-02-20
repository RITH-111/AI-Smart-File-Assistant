from pathlib import Path
from langchain_core.documents import Document

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

def build_faiss_index(documents):
    """
    Takes a list of LangChain Documents
    Returns a FAISS vector store
    """
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.from_documents(documents, embedding_model)
# --------------------------------------------------
# PATH CONFIG
# --------------------------------------------------
CHUNKS_DIR = Path("../../Milestone 1/tasks/output_chunks")
VECTOR_STORE_DIR = Path("vector_store")

VECTOR_STORE_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# LOAD BERT EMBEDDING MODEL
# --------------------------------------------------
print("🔄 Loading embedding model...")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# --------------------------------------------------
# LOAD CHUNKS FROM MILESTONE 1
# --------------------------------------------------
documents = []

for chunk_file in CHUNKS_DIR.iterdir():
    if chunk_file.suffix != ".txt":
        continue

    print(f"[READING] {chunk_file.name}")
    content = chunk_file.read_text(encoding="utf-8")

    raw_chunks = content.split("===== CHUNK")

    for chunk in raw_chunks:
        chunk = chunk.strip()
        if len(chunk) > 50:
            documents.append(Document(page_content=chunk))

print(f"\n✅ Total chunks loaded: {len(documents)}")

# --------------------------------------------------
# CREATE FAISS VECTOR STORE
# --------------------------------------------------
print("\n🔄 Creating FAISS vector store...")
vectorstore = FAISS.from_documents(documents, embedding_model)

# --------------------------------------------------
# SAVE FAISS INDEX
# --------------------------------------------------
vectorstore.save_local(str(VECTOR_STORE_DIR / "faiss_index"))

print("\n🎯 FAISS vector store created and saved successfully!")
