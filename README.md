# OmniDoc AI

> 🤖 AI-powered Document Intelligence — Upload your PDFs, Ask questions, Get intelligent answers

OmniDoc AI is a RAG (Retrieval-Augmented Generation) powered document Q&A system that enables you to upload PDF or TXT documents and ask questions in natural language. It combines vector similarity search with DeepSeek LLM to deliver accurate, context-aware answers drawn directly from your documents.

---

## 🎯 How It Works

```
📄 Upload PDF/TXT
        │
        ▼
🔪 Smart Chunking          ← 500 words, 50-word overlap
        │
        ▼
🧠 Vector Embedding        ← all-MiniLM-L6-v2
        │
        ▼
💾 Supabase/pgvector       ← stored for retrieval
        │
        ▼
❓ You Ask a Question
        │
        ▼
🔍 Cosine Similarity       ← finds top 5 relevant chunks
        │
        ▼
🤖 DeepSeek LLM            ← generates grounded answer
```

---

## ⚡ Features

### Document Processing
- **Multi-format support** — PDF and TXT file upload
- **Smart text chunking** — Documents split into overlapping chunks (500 words, 50-word overlap) for precise retrieval
- **Semantic embeddings** — Every chunk converted to vector embeddings using `all-MiniLM-L6-v2`

### Storage Options
- **Temporary (Session-only)** — Documents exist only in your current session, cleared when the app closes
- **Permanent (Database)** — Documents stored in Supabase/pgvector for persistent retrieval across sessions

### AI Q&A Engine
- **RAG pipeline** — Combines retrieved document context with LLM prompting for grounded answers
- **DeepSeek LLM** — Powers the language model for detailed, well-formatted responses
- **Cosine similarity search** — Finds the most relevant document chunks to your query
- **Dual-source retrieval** — Queries both session memory and permanent database simultaneously

### Developer API
- **FastAPI backend** — RESTful endpoints for programmatic access
- **`POST /query`** — Ask a question and get an AI answer
- **`POST /upload`** — Upload a document programmatically
- **`GET /health`** — Health check endpoint

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Streamlit UI                           │
│  ┌─────────────────┐    ┌─────────────────────────────┐   │
│  │  Upload Widget  │    │      Chat Interface         │   │
│  └─────────────────┘    └─────────────────────────────┘   │
└────────────────────────────┬────────────────────────────────┘
                             │
          ┌──────────────────┴──────────────────┐
          │                                     │
   ┌──────▼──────┐                       ┌─────▼─────┐
   │   FastAPI   │                       │   RAG     │
   │   Backend   │                       │  Engine   │
   └──────┬──────┘                       └─────┬─────┘
          │                                     │
   ┌──────▼──────┐                       ┌─────▼─────┐
   │  Supabase   │◄───────────────────────►│  DeepSeek │
   │ /pgvector   │    Vector Search      │    API    │
   └─────────────┘                       └───────────┘
```

### Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **UI** | Streamlit | Interactive web interface |
| **LLM** | DeepSeek Chat | Answer generation |
| **Embeddings** | `all-MiniLM-L6-v2` | Semantic text vectors |
| **Vector DB** | Supabase/pgvector | Chunk storage + similarity search |
| **Backend API** | FastAPI + Uvicorn | REST endpoints |
| **PDF Parsing** | PyMuPDF | Text extraction from PDFs |
| **Env Config** | python-dotenv | API key management |

---

## 📁 Project Structure

```
OmniDoc-AI/
├── app/
│   ├── app.py              # Streamlit main application
│   ├── api/
│   │   └── main.py         # FastAPI REST endpoints
│   └── utils/
│       ├── extractor.py    # PDF/TXT text extraction
│       ├── chunker.py      # Text chunking with overlap
│       └── embedder.py     # Embedding generation
├── requirements.txt         # Python dependencies
├── Dockerfile              # Container configuration
├── .env.example            # Environment variables template
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11+
- Supabase account (with pgvector extension enabled)
- DeepSeek API key

### Environment Setup

Create a `.env` file in the project root:

```env
SUPABASE_URL=your_supabase_url
SUPABASE_KEY=your_supabase_key
DEEPSEEK_API_KEY=your_deepseek_api_key
```

### Local Development

```bash
# Clone the repository
git clone https://github.com/Fanis3310/rag-document-qa.git
cd rag-document-qa

# Create virtual environment
python -m venv venv
source venv/bin/activate      # macOS/Linux
# or: venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Launch Streamlit UI
streamlit run app/app.py

# OR launch FastAPI server (in a separate terminal)
uvicorn app.api.main:app --reload
```

### Docker Deployment

```bash
# Build the image
docker build -t omni-doc-ai .

# Run the container
docker run -p 8501:8501 --env-file .env omni-doc-ai
```

### Database Setup (Supabase/pgvector)

In your Supabase SQL editor, run:

```sql
-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create documents table with vector support
CREATE TABLE documents (
    id BIGINT PRIMARY KEY GENERATED BY DEFAULT AS IDENTITY,
    content TEXT NOT NULL,
    embedding VECTOR(384)
);

-- Create index for efficient similarity search
CREATE INDEX ON documents USING ivfflat (embedding vector_cosine_ops);

-- Enable Row Level Security (optional but recommended)
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;

-- Create matching function for vector search
CREATE OR REPLACE FUNCTION match_documents(
    query_embedding VECTOR(384),
    match_threshold FLOAT DEFAULT 0.1,
    match_count INT DEFAULT 5
)
RETURNS TABLE(id BIGINT, content TEXT, similarity FLOAT)
AS $$
BEGIN
    RETURN QUERY
    SELECT
        d.id,
        d.content,
        1 - (d.embedding <=> query_embedding) AS similarity
    FROM documents d
    WHERE 1 - (d.embedding <=> query_embedding) > match_threshold
    ORDER BY d.embedding <=> query_embedding
    LIMIT match_count;
END;
$$ LANGUAGE plpgsql;
```

---

## 🔌 API Reference

### Health Check

```
GET /health
```

**Response:**
```json
{
  "status": "healthy"
}
```

### Query Documents

```
POST /query
Content-Type: application/json

{
  "question": "What is the main topic of the document?",
  "match_threshold": 0.1,
  "match_count": 5
}
```

**Response:**
```json
{
  "answer": "The document discusses machine learning fundamentals...",
  "sources": ["Chunk 1 content...", "Chunk 2 content..."],
  "scores": [0.89, 0.85, 0.82]
}
```

### Upload Document

```
POST /upload
Content-Type: multipart/form-data

file: <your-document.pdf>
permanent: true
```

**Response:**
```json
{
  "status": "saved",
  "chunks": 12
}
```

---

## 🔒 Security Notes

- **Never commit `.env`** — contains your API keys
- **Enable Row Level Security** on your Supabase table in production
- Consider using Supabase anon keys with RLS policies instead of service keys in frontend code

---

## 📄 License

MIT License — feel free to use and modify for your projects.