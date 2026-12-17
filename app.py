import os
import io
import glob
import streamlit as st
from pypdf import PdfReader
from groq import Groq
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# -------------------------------------------------
# Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="Pakistan Food Composition RAG",
    page_icon="🥗",
    layout="wide"
)

st.title("🥗 Pakistan Food Composition Table — RAG Assistant")
st.caption("Ask any nutritional question about foods in the Pakistan Food Composition Table (Powered by FAISS & Groq).")

# -------------------------------------------------
# Configuration
# -------------------------------------------------
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # Free, fast, lightweight for Streamlit Cloud
DEFAULT_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 5


def get_api_key() -> str:
    """Retrieve Groq API key from Streamlit secrets, environment, or sidebar."""
    if "GROQ_API_KEY" in st.secrets:
        return st.secrets["GROQ_API_KEY"]
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    return ""


def find_local_pdf() -> str | None:
    """Find the Pakistan Food Composition Table PDF in the project directory."""
    preferred_names = [
        "pakistan_food_composition_table.pdf",
        "Pakistan_Food_Composition_Table.pdf",
        "PFCT.pdf",
    ]
    for name in preferred_names:
        if os.path.exists(name):
            return name
    pdfs = glob.glob("*.pdf")
    return pdfs[0] if pdfs else None


def extract_text_from_pdf(pdf_bytes: bytes) -> list[dict]:
    """Extract text page by page from raw PDF bytes."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    return pages


def chunk_pages(pages: list[dict], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Split extracted PDF pages into overlapping text chunks with page references."""
    chunks = []
    for page_obj in pages:
        page_num = page_obj["page"]
        text = page_obj["text"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({"page": page_num, "text": chunk_text})
            start += chunk_size - overlap
    return chunks


# -------------------------------------------------
# Cached Startup Pipeline (Runs once on startup)
# -------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_resource(show_spinner="Reading PDF & building FAISS embeddings...")
def build_vector_store(pdf_bytes: bytes, file_id: str, _embed_model):
    pages = extract_text_from_pdf(pdf_bytes)
    if not pages:
        return None, [], "no_text"

    chunks = chunk_pages(pages)
    texts = [c["text"] for c in chunks]
    embeddings = _embed_model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    embeddings = np.array(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Cosine similarity via normalized inner product
    index.add(embeddings)
    return index, chunks, "ok"


def retrieve_context(query: str, index, chunks: list[dict], embed_model, top_k: int = TOP_K) -> list[dict]:
    """Retrieve the most relevant chunks from FAISS for a user query."""
    query_vec = embed_model.encode([query], convert_to_numpy=True)
    query_vec = np.array(query_vec, dtype="float32")
    faiss.normalize_L2(query_vec)

    scores, indices = index.search(query_vec, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            item = chunks[idx].copy()
            item["score"] = float(score)
            results.append(item)
    return results


def ask_groq(api_key: str, model_name: str, question: str, retrieved_chunks: list[dict]) -> str:
    """Send retrieved context + question to Groq LLM and return the grounded answer."""
    client = Groq(api_key=api_key)

    context_blocks = []
    for i, c in enumerate(retrieved_chunks, start=1):
        context_blocks.append(f"[Excerpt {i} | Page {c['page']}]\n{c['text']}")
    context_text = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are an expert nutrition assistant answering strictly based on the provided "
        "excerpts from the Pakistan Food Composition Table PDF.\n"
        "Rules:\n"
        "1. Answer accurately using ONLY the provided data (calories, protein, fat, carbs, vitamins, minerals, etc.).\n"
        "2. Always include units (e.g., g, mg, µg, kcal per 100g) and cite the page number when present.\n"
        "3. Format comparisons or multi-nutrient answers as clean Markdown tables.\n"
        "4. If the exact answer is not in the retrieved excerpts, clearly state that it was not found in the table data."
    )

    user_prompt = (
        f"CONTEXT FROM PAKISTAN FOOD COMPOSITION TABLE:\n{context_text}\n\n"
        f"USER QUESTION: {question}"
    )

    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=1024,
    )
    return completion.choices[0].message.content


# -------------------------------------------------
# Sidebar Controls
# -------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    api_key = get_api_key()
    if not api_key:
        api_key = st.text_input("Groq API Key", type="password", help="Get a free key at console.groq.com")
    else:
        st.success("Groq API Key loaded from secrets/env.")

    selected_model = st.selectbox("Groq Model", DEFAULT_GROQ_MODELS, index=0)
    top_k = st.slider("Retrieved Chunks (Top-K)", min_value=3, max_value=10, value=TOP_K)

    st.divider()
    st.subheader("📄 Data Source")
    local_pdf = find_local_pdf()
    uploaded_pdf = st.file_uploader(
        "Upload PDF (optional if included in GitHub repo)",
        type=["pdf"]
    )

    if local_pdf and not uploaded_pdf:
        st.info(f"Using repo PDF: `{local_pdf}`")
    elif uploaded_pdf:
        st.info(f"Using uploaded PDF: `{uploaded_pdf.name}`")
    else:
        st.warning("No PDF found in folder. Upload the Pakistan Food Composition Table PDF above.")

# -------------------------------------------------
# Initialize Embeddings & Vector Store on Startup
# -------------------------------------------------
embed_model = load_embedding_model()

index = None
chunks = []
status = None

if uploaded_pdf is not None:
    pdf_bytes = uploaded_pdf.getvalue()
    index, chunks, status = build_vector_store(pdf_bytes, uploaded_pdf.name, embed_model)
elif local_pdf is not None:
    with open(local_pdf, "rb") as f:
        pdf_bytes = f.read()
    index, chunks, status = build_vector_store(pdf_bytes, local_pdf, embed_model)

if status == "ok":
    st.sidebar.success(f"FAISS Ready: {len(chunks)} chunks indexed")
elif status == "no_text":
    st.sidebar.error("PDF uploaded, but no selectable text was found (it may be a scanned/image PDF).")

# -------------------------------------------------
# Chat Interface
# -------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("View Retrieved PDF Excerpts"):
                for s in msg["sources"]:
                    st.markdown(f"**Page {s['page']}** (score: `{s['score']:.2f}`)\n\n{s['text']}")

if prompt := st.chat_input("e.g., Compare protein and iron in chickpeas vs. lentils per 100g"):
    if not api_key:
        st.error("Please add your `GROQ_API_KEY` in the sidebar or Streamlit Secrets.")
        st.stop()
    if status == "no_text":
        st.error("The uploaded PDF contains no selectable text (likely scanned images). Please use a text-based PDF or add OCR.")
        st.stop()
    if index is None:
        st.error("Please add the Pakistan Food Composition Table PDF to the repo or upload it in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching table & generating answer..."):
            retrieved = retrieve_context(prompt, index, chunks, embed_model, top_k=top_k)
            try:
                answer = ask_groq(api_key, selected_model, prompt, retrieved)
                st.markdown(answer)
                with st.expander("View Retrieved PDF Excerpts"):
                    for s in retrieved:
                        st.markdown(f"**Page {s['page']}** (score: `{s['score']:.2f}`)\n\n{s['text']}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": retrieved
                })
            except Exception as e:
                st.error(f"Error calling Groq API: {e}")