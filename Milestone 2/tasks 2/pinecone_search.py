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

def search_query(query, top_k=5):
    query_vector = embedding_model.embed_query(query)

    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True
    )

    print(f"\n🔍 Query: {query}")
    print("\nTop Relevant Snippets:\n")

    for i, match in enumerate(results["matches"], start=1):
        print(f"Result {i}")
        print(f"Score: {match['score']}")
        print(f"Source: {match['metadata'].get('source')}")
        print("Snippet:")
        print(match['metadata'].get('text')[:800])  # show first 800 chars
        print("-" * 60)

if __name__ == "__main__":
    while True:
        query = input("\nEnter your query (or 'exit'): ")
        if query.lower() == "exit":
            break
        search_query(query)
