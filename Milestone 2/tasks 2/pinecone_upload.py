from pathlib import Path
from pinecone import Pinecone
from dotenv import load_dotenv
import os
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index("smart-file-assistant")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def upload_chunks_to_pinecone(chunks):
    """
    Takes a list of LangChain Document chunks
    Uploads them to Pinecone with metadata
    """
    vectors = []
    id_counter = 0

    for chunk in chunks:
        text = chunk.page_content.strip()

        if len(text) < 50:
            continue

        embedding = embedding_model.embed_query(text)

        vectors.append({
            "id": f"chunk-{id_counter}",
            "values": embedding,
            "metadata": {
                "source": chunk.metadata.get("source", "uploaded_doc"),
                "text": text
            }
        })

        id_counter += 1

    BATCH_SIZE = 100

    for i in range(0, len(vectors), BATCH_SIZE):
        index.upsert(vectors=vectors[i:i + BATCH_SIZE])

CHUNKS_DIR = Path("../../Milestone 1/tasks/output_chunks")

vectors = []
id_counter = 0

for chunk_file in CHUNKS_DIR.iterdir():
    if chunk_file.suffix != ".txt":
        continue

    content = chunk_file.read_text(encoding="utf-8")
    raw_chunks = content.split("===== CHUNK")

    for chunk in raw_chunks:
        chunk = chunk.strip()
        if len(chunk) > 50:
            embedding = embedding_model.embed_query(chunk)
            vectors.append(
                {
                    "id": f"chunk-{id_counter}",
                    "values": embedding,
                    "metadata": {
                        "source": chunk_file.name,
                        "text": chunk  # 👈 STORE ACTUAL SNIPPET
                    }
                }
            )
            id_counter += 1

# -----------------------------
# Upload to Pinecone in batches
# -----------------------------
BATCH_SIZE = 100

print(f"⬆️ Uploading {len(vectors)} vectors to Pinecone in batches...")

for i in range(0, len(vectors), BATCH_SIZE):
    batch = vectors[i:i + BATCH_SIZE]
    index.upsert(vectors=batch)
    print(f"Uploaded batch {i // BATCH_SIZE + 1}")

print("✅ Upload complete!")

