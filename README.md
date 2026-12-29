# Personal Cybersecurity RAG Bot

A Retrieval-Augmented Generation (RAG) assistant for cybersecurity topics, built with LangChain, ChromaDB, and OpenAI-compatible embeddings and chat models.

## Project Structure

```text
.
├── data/
│   ├── sqli-text1.txt
│   └── sqli-text2.txt
├── src/
│   ├── ingestion-pipeline.py   # Loads, splits, embeds, and stores documents in ChromaDB
│   └── rag-chain.py            # Retrieves relevant chunks and answers user questions
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Prerequisites

- Python 3.10+
- An OpenAI or OpenAI-compatible API key (e.g., [OpenRouter](https://openrouter.ai/))

## Setup

1. **Create and activate a virtual environment**

   ```bash
   python -m venv .venv
   ```

   - **Windows (PowerShell):**
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   Copy `.env.example` to `.env` and fill in your credentials:

   ```env
   OPENAI_API_KEY="your-api-key-here"
   OPENAI_API_BASE="https://openrouter.ai/api/v1"
   ```

   > If you are using the OpenAI API directly instead of OpenRouter, you can omit `OPENAI_API_BASE`.

## Usage

1. **Run the ingestion pipeline** to generate the local ChromaDB vector store (`db/chroma_db`):

   ```bash
   python src/ingestion-pipeline.py
   ```

2. **Run the RAG chain** to ask questions against the indexed documents:

   ```bash
   python src/rag-chain.py
   ```
