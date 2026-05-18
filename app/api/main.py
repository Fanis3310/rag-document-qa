"""FastAPI endpoints for RAG system."""
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import os
from dotenv import load_dotenv

load_dotenv()

from supabase import create_client, Client
from openai import OpenAI

# Initialize clients
supabase: Client = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_KEY"]
)
llm_client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com"
)

app = FastAPI(title="RAG API", version="1.0.0")


class QueryRequest(BaseModel):
    question: str
    match_threshold: float = 0.1
    match_count: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    scores: List[float]


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest):
    """Query the document knowledge base."""
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity

    # Load embedding model
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    query_vector = embed_model.encode(request.question).tolist()

    # Search in database
    try:
        response = supabase.rpc("match_documents", {
            "query_embedding": query_vector,
            "match_threshold": request.match_threshold,
            "match_count": request.match_count
        }).execute()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")

    if not response.data:
        raise HTTPException(status_code=404, detail="No relevant documents found")

    # Build context
    context = "\n\n".join([doc["content"] for doc in response.data])
    scores = [doc.get("similarity", 0.5) for doc in response.data]
    sources = [doc["content"][:100] + "..." for doc in response.data]

    # Generate answer
    prompt = f"""You are an AI assistant that answers questions based on documents.
- Answer with clarity and in detail.
- Don't just answer "Yes" or "No" - explain your answer.

DOCUMENTS:
{context}

QUESTION: {request.question}

ANSWER (in English, detailed):"""

    llm_response = llm_client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=1000
    )

    answer = llm_response.choices[0].message.content

    return QueryResponse(answer=answer, sources=sources, scores=scores)


@app.post("/upload")
def upload_document(file: UploadFile = File(...), permanent: bool = False):
    """Upload and process a document."""
    from .chunker import chunk_text
    from sentence_transformers import SentenceTransformer

    # Extract text
    if file.filename.endswith(".pdf"):
        import fitz
        doc = fitz.open(stream=file.read(), filetype="pdf")
        text = "\n\n".join([page.get_text() for page in doc])
        doc.close()
    else:
        text = file.file.read().decode("utf-8")

    # Chunk text
    chunks = chunk_text(text)

    if not chunks:
        raise HTTPException(status_code=400, detail="No text to process")

    # Generate embeddings
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    vectors = embed_model.encode(chunks).tolist()

    if permanent:
        # Save to database
        for chunk, vector in zip(chunks, vectors):
            supabase.table("documents").insert({
                "content": chunk,
                "embedding": vector
            }).execute()
        return {"status": "saved", "chunks": len(chunks)}
    else:
        return {"status": "temporary", "chunks": len(chunks)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)