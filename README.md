# pak_food_table
# Pakistan Food Composition Table — RAG App (Streamlit + FAISS + Groq)

A free, lightweight Retrieval-Augmented Generation (RAG) web app built with **Streamlit**, **FAISS**, **Sentence-Transformers**, and the **Groq API** to answer nutritional questions directly from the Pakistan Food Composition Table PDF.

## Project Files
- `app.py` — Streamlit UI, PDF parser, startup FAISS embedding builder, and Groq RAG pipeline.
- `requirements.txt` — Python dependencies.
- `readme.md` — Deployment guide for GitHub, Streamlit Community Cloud, and Google Colab.
- *(Add your PDF)* `pakistan_food_composition_table.pdf` — Upload your PDF in the same folder so embeddings are created automatically on startup.

---

## Deployment Steps: GitHub Upload (UI) → Streamlit Community Cloud

### Step 1: Upload to GitHub (Through UI)
1. Go to [GitHub](https://github.com) and create a **New Repository** (e.g., `pakistan-food-rag`).
2. Click **uploading an existing file**.
3. Upload these files directly to the root of the repo:
   - `app.py`
   - `requirements.txt`
   - `readme.md`
   - `pakistan_food_composition_table.pdf` *(your PDF file)*
4. Click **Commit changes**.

### Step 2: Deploy on Streamlit Community Cloud (Free)
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** → **Yup, I have an app**.
3. Select your repository (`pakistan-food-rag`), branch (`main`), and main file path (`app.py`).
4. Click **Advanced settings...** and add your Groq API key inside **Secrets**:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_groq_api_key_here"
