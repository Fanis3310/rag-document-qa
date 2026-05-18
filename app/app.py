import os
import streamlit as st
from dotenv import load_dotenv
from supabase import create_client, Client
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import fitz
import numpy as np

load_dotenv()

supabase: Client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
llm_client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

embed_model = load_embedding_model()

st.title("Enterprise RAG System")

# --- Document counter ---
try:
    count_result = supabase.table("documents").select("id", count="exact").limit(0).execute()
    doc_count = count_result.count or 0
except Exception:
    doc_count = 0

st.caption(f"📄 Documents in database: {doc_count}")

# --- Session state for temporary file storage (not saved to DB) ---
if "temp_chunks" not in st.session_state:
    st.session_state.temp_chunks = []
if "temp_embeddings" not in st.session_state:
    st.session_state.temp_embeddings = []

# --- PDF text extraction ---
def extract_text_from_pdf(file):
    doc = fitz.open(stream=file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text() + "\n\n"
    doc.close()
    return text

# --- Chunking with overlap ---
def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk.strip())
    return chunks

# --- Vectorize helper ---
def get_embeddings(chunks):
    return embed_model.encode(chunks).tolist()

# --- DATA INGESTION ---
st.divider()
st.subheader("📤 Upload Document")

uploaded_file = st.file_uploader("Upload a file (.txt or .pdf)", type=["txt", "pdf"])

# Storage mode: session-only or permanent
storage_mode = st.radio(
    "Storage:",
    ["🔒 Temporary (this session only)", "💾 Permanent (save to database)"],
    horizontal=True,
    index=0,
    captions=["Deleted when app closes", "Saved forever in database"]
)

if uploaded_file and st.button("Upload"):
    try:
        if uploaded_file.type == "application/pdf" or uploaded_file.name.endswith(".pdf"):
            text = extract_text_from_pdf(uploaded_file)
        else:
            text = uploaded_file.read().decode("utf-8")

        chunks = chunk_text(text)

        if not chunks:
            st.warning("The file doesn't contain enough text to process.")
            st.stop()

        # Generate embeddings
        embeddings = get_embeddings(chunks)

        if storage_mode.startswith("🔒"):  # Session-only
            st.session_state.temp_chunks.extend(chunks)
            st.session_state.temp_embeddings.extend(embeddings)
            st.success(f"✅ Uploaded temporarily! ({len(chunks)} chunks - deleted when app closes)")
        else:  # Permanent database
            try:
                with st.spinner(f"Creating vectors and saving {len(chunks)} chunks..."):
                    for i, chunk in enumerate(chunks):
                        vector = embeddings[i] if i < len(embeddings) else embed_model.encode(chunk).tolist()
                        supabase.table("documents").insert({"content": chunk, "embedding": vector}).execute()
                st.success(f"✅ Saved permanently! ({len(chunks)} chunks)")
            except Exception as db_err:
                st.error(f"❌ Database not available: {db_err}")
                st.info("💡 Try temporary storage instead")
        st.rerun()
    except Exception as e:
        st.error(f"❌ Error: {e}")

# --- RAG ENGINE ---
st.divider()
st.subheader("💬 Ask a Question")

query = st.chat_input("Ask a question about your documents...")

if query:
    st.chat_message("user").write(query)

    with st.spinner("Searching & Processing..."):
        try:
            query_vector = embed_model.encode(query).tolist()

            # Get documents from BOTH temp session and permanent DB
            retrieved_docs = []

            # 1. Search in temporary session chunks first
            if st.session_state.temp_embeddings:
                similarities = cosine_similarity([query_vector], st.session_state.temp_embeddings)[0]
                temp_scores = sorted(enumerate(similarities), key=lambda x: x[1], reverse=True)[:5]
                for idx, score in temp_scores:
                    if score > 0.1:
                        retrieved_docs.append({"content": st.session_state.temp_chunks[idx], "score": float(score)})

            # 2. Try to search in permanent database (if table exists)
            try:
                db_response = supabase.rpc("match_documents", {
                    "query_embedding": query_vector,
                    "match_threshold": 0.1,
                    "match_count": 5
                }).execute()
                if db_response.data:
                    for doc in db_response.data:
                        doc["score"] = doc.get("similarity", 0.5)
                        retrieved_docs.append(doc)
            except Exception as db_err:
                st.caption(f"⚠️ Database not available: {db_err}")

            if not retrieved_docs:
                st.warning("⚠️ No relevant documents found. Upload a file first.")
                st.stop()

            # Sort by score and take top 5
            retrieved_docs.sort(key=lambda x: x.get("score", 0), reverse=True)
            top_docs = retrieved_docs[:5]
            context = "\n\n".join([doc["content"] for doc in top_docs])

            st.write("🔍 Context retrieved:", context[:300] if len(context) > 300 else context)

            prompt = f"""You are an AI assistant that answers questions based on documents.
                        - Answer with clarity and in detail.
                        - Don't just answer "Yes" or "No" - explain your answer.
                        - If the question cannot be answered from the text, answer honestly but politely.
                        - Use formatting (lists, bold) if it helps readability.

                        DOCUMENTS:
                        {context}

                        QUESTION: {query}

                        ANSWER (in English, detailed):"""

            llm_response = llm_client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=1000
            )

            answer = llm_response.choices[0].message.content
            st.chat_message("assistant").write(answer)

        except Exception as e:
            st.error(f"❌ Error: {e}")