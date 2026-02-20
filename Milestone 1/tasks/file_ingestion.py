from pathlib import Path

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    UnstructuredHTMLLoader,
    UnstructuredWordDocumentLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter

# --------------------------------------------------
# DIRECTORIES
# --------------------------------------------------
BASE_DIR = Path(__file__).parent

RAW_DIR = BASE_DIR / "output_raw"
CHUNK_DIR = BASE_DIR / "output_chunks"

RAW_DIR.mkdir(exist_ok=True)
CHUNK_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# TEXT SPLITTER
# --------------------------------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=200
)

def load_and_chunk_files(file_paths):
    """
    Takes a list of file paths
    Returns:
        - raw_texts: dict {filename: full_text}
        - chunks: list of LangChain Document chunks
    """
    all_documents = []
    raw_texts = {}

    for file_path in file_paths:
        file_path = Path(file_path)
        ext = file_path.suffix.lower()

        try:
            if ext == ".txt":
                loader = TextLoader(
                    str(file_path),
                    encoding="utf-8",
                    autodetect_encoding=True
                )
            elif ext == ".pdf":
                loader = PyPDFLoader(str(file_path))
            elif ext == ".docx":
                loader = UnstructuredWordDocumentLoader(str(file_path))
            elif ext == ".html":
                loader = UnstructuredHTMLLoader(str(file_path))
            else:
                continue

            documents = loader.load()
            all_documents.extend(documents)

            raw_texts[file_path.name] = "\n\n".join(
                doc.page_content for doc in documents
            )

        except Exception as e:
            print(f"[ERROR] {file_path.name}: {e}")

    chunks = splitter.split_documents(all_documents)
    return raw_texts, chunks





# --------------------------------------------------
# FILE INGESTION (FOR LOOP – NO HARDCODED NAMES)
# --------------------------------------------------
for file_path in BASE_DIR.iterdir():

    # Process only files
    if not file_path.is_file():
        continue

    ext = file_path.suffix.lower()

    if ext not in [".txt", ".pdf", ".docx", ".html"]:
        continue

    if file_path.name.endswith(".py"):
        continue

    try:
        # -------- Select loader based on file type --------
        if ext == ".txt":
            loader = TextLoader(
                str(file_path),
                encoding="utf-8",
                autodetect_encoding=True
            )
        elif ext == ".pdf":
            loader = PyPDFLoader(str(file_path))
        elif ext == ".docx":
            loader = UnstructuredWordDocumentLoader(str(file_path))
        elif ext == ".html":
            loader = UnstructuredHTMLLoader(str(file_path))

        print(f"[READING] {file_path.name}")
        documents = loader.load()

    except Exception as e:
        print(f"[ERROR] {file_path.name}: {e}")
        continue

    # --------------------------------------------------
    # TASK 1 — SAVE RAW TEXT (SAME NAME AS INPUT FILE)
    # --------------------------------------------------
    raw_output_path = RAW_DIR / f"{file_path.stem}.txt"

    with open(raw_output_path, "w", encoding="utf-8") as f:
        for doc in documents:
            f.write(doc.page_content + "\n\n")

    # --------------------------------------------------
    # TASK 2 — CHUNK & SAVE (SAME NAME + _chunks)
    # --------------------------------------------------
    chunks = splitter.split_documents(documents)

    chunk_output_path = CHUNK_DIR / f"{file_path.stem}_chunks.txt"

    with open(chunk_output_path, "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks, start=1):
            f.write(f"\n\n===== CHUNK {i} =====\n\n")
            f.write(chunk.page_content)

    print(f"✅ Stored outputs for: {file_path.name}")

print("\n🎯 ALL FILES PROCESSED SUCCESSFULLY")
