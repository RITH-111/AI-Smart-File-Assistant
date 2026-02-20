 AI-Based Smart File Assistant


📌 Project Overview

AI-Based Smart File Assistant is a Streamlit-based web application that enables users to upload multiple PDF documents and interact with them using AI-powered semantic search and context-aware question answering.

The system processes documents by extracting text, splitting them into manageable chunks, converting them into vector embeddings, and storing them in a vector database. When a user asks a question, the application retrieves the most relevant document sections and generates an accurate response using a Large Language Model (LLM).

This solution reduces manual effort in searching large documents and enhances productivity for researchers, students, legal professionals, and businesses.

🏗️ Milestones Overview
🔹 Milestone 1 – Document Ingestion & Chunking

Objective:
Build a system to read multiple file formats and prepare the data for AI processing.

Key Features:

Supports .pdf, .txt, .docx, .html

Extracts raw text from documents

Splits text using RecursiveCharacterTextSplitter

Chunk size: 2000

Chunk overlap: 200

Stores:

Raw extracted text

Chunked text files

Technologies Used:

LangChain document loaders

RecursiveCharacterTextSplitter

🔹 Milestone 2 – Vector Embeddings & Semantic Search

Objective:
Convert text chunks into embeddings and enable semantic search.

Key Features:

Uses sentence-transformers/all-MiniLM-L6-v2 for embeddings

Stores vectors in Pinecone vector database

Uploads embeddings in batches

Performs cosine similarity search

Retrieves top relevant chunks

Technologies Used:

Sentence Transformers

Pinecone Vector Database

LangChain Embeddings

🔹 Milestone 3 – Streamlit UI & LLM Integration

Objective:
Develop an interactive web application for real-time document upload and AI-based question answering.

Key Features:

Login authentication system

Real-time PDF upload via UI

Automatic chunking and embedding

Pinecone indexing

Context-aware answer generation using Groq LLM

Displays:

Top relevant snippets

Final synthesized answer

Technologies Used:

Streamlit

Pinecone

Groq (LLaMA 3.1 8B Instant)

HuggingFace Embeddings

▶️ How to Run the Application

1️⃣ Clone the Repository
git clone <repository-url>
cd AI-Based Smart File Assistant

2️⃣ Create Virtual Environment
python -m venv venv
venv\Scripts\activate

3️⃣ Install Required Packages
pip install streamlit pinecone langchain langchain-community langchain-huggingface sentence-transformers groq python-dotenv

4️⃣ Configure Environment Variables

Create a .env file in the root directory:

PINECONE_API_KEY=your_pinecone_key
GROQ_API_KEY=your_groq_key

5️⃣ Run the Application
streamlit run "Milestone 3/tasks 3/app.py"

🔐 Default Login Credentials
Username: admin
Password: admin123
🧠 System Flow

1 User logs in

2 User uploads PDF documents

3 Documents are chunked and embedded

4 Embeddings are stored in Pinecone

5 User asks a question

6 Relevant chunks are retrieved

7 Groq LLM generates a context-based answer

 8 Response is displayed in UI
