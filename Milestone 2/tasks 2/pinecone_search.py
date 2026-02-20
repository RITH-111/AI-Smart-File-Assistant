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

def search_similar_chunks(query, top_k=5):
    """
    Returns Pinecone search results (documents + scores)
    """
    query_vector = embedding_model.embed_query(query)

    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True
    )

    matches = []
    for match in results["matches"]:
        text = match["metadata"].get("text", "")
        score = match["score"]
        source = match["metadata"].get("source", "unknown")

        matches.append({
            "text": text,
            "score": score,
            "source": source
        })

    return matches


if __name__ == "__main__":
    while True:
        query = input("\nEnter your query (or 'exit'): ")
        if query.lower() == "exit":
            break
        results = search_similar_chunks(query)
        for r in results:
            print(r["score"], r["source"])
