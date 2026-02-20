import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from groq import Groq

# ---------------------------------
# PAGE CONFIG
# ---------------------------------
st.set_page_config(
    page_title="AI-Based Smart File Assistant",
    layout="wide"
)

load_dotenv()

# ---------------------------------
# SESSION STATE INIT
# ---------------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "answer" not in st.session_state:
    st.session_state.answer = None

# ---------------------------------
# LOGIN PAGE
# ---------------------------------
if not st.session_state.logged_in:
    st.title("🔐 Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "admin123":
            st.session_state.logged_in = True
            st.success("Login successful!")
            st.rerun()
        else:
            st.error("Invalid credentials")

    st.stop()

# ---------------------------------
# CONFIG
# ---------------------------------
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = "smart-file-assistant"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ---------------------------------
# LOAD MODELS (CACHED)
# ---------------------------------
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

@st.cache_resource
def load_pinecone_index():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    return pc.Index(INDEX_NAME)

@st.cache_resource
def load_groq_client():
    return Groq(api_key=GROQ_API_KEY)

embedding_model = load_embedding_model()
index = load_pinecone_index()
groq_client = load_groq_client()

# ---------------------------------
# SIDEBAR — FILE UPLOAD
# ---------------------------------
st.sidebar.header("📤 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    with st.spinner("Processing and indexing documents..."):
        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            chunks = splitter.split_documents(docs)

            vectors = []
            for i, chunk in enumerate(chunks):
                embedding = embedding_model.embed_query(chunk.page_content)
                vectors.append({
                    "id": f"{uploaded_file.name}-{i}",
                    "values": embedding,
                    "metadata": {
                        "source": uploaded_file.name,
                        "text": chunk.page_content
                    }
                })

            if vectors:
                index.upsert(vectors=vectors)

    st.sidebar.success("✅ Documents indexed successfully")

# ---------------------------------
# MAIN UI
# ---------------------------------
st.title("📄 AI-Based Smart File Assistant")

query = st.text_input("Ask a question based on uploaded documents:")

# ---------------------------------
# SEARCH + ANSWER
# ---------------------------------
if st.button("Ask") and query:
    with st.spinner("Searching relevant documents..."):
        query_vector = embedding_model.embed_query(query)

        results = index.query(
            vector=query_vector,
            top_k=5,
            include_metadata=True
        )

    st.subheader("🔍 Top Relevant Snippets")

    context_chunks = []

    for i, match in enumerate(results["matches"], start=1):
        st.markdown(f"### Result {i}")
        st.write(f"**Score:** {match['score']:.4f}")
        st.write(f"**Source:** {match['metadata'].get('source')}")
        st.write(match["metadata"].get("text")[:800])
        st.divider()

        context_chunks.append(match["metadata"]["text"])

    context = "\n\n".join(context_chunks)

    with st.spinner("Generating answer..."):
        prompt = f"""
You are an AI assistant answering questions strictly from the given context.

Context:
{context}

Question:
{query}

Answer clearly and concisely.
"""

        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )

        st.session_state.answer = response.choices[0].message.content

# ---------------------------------
# DISPLAY ANSWER
# ---------------------------------
if st.session_state.answer:
    st.subheader("🤖 Answer")
    st.write(st.session_state.answer)
