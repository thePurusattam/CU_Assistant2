# 🎓 CU AI Assistant

An intelligent academic assistant built for **Chandigarh University** students.
It uses **Retrieval-Augmented Generation (RAG)** with **Google Gemini 2.5 Flash**
to answer queries from course PDFs, timetables, and study materials.

---

## 🚀 Features

- 🧠 AI-powered answers grounded in your actual course PDFs
- 🔍 Semantic search using FAISS + Sentence Transformer embeddings
- 💬 Chat history saved locally in SQLite
- ⚙️ Re-index PDFs anytime (via UI button or CLI script)
- 📄 OCR support for scanned/image-based PDFs
- 🏆 CrossEncoder reranker for improved retrieval accuracy
- 🧮 DAA algorithm implementations (BFS, DFS, A*, Quick Sort, 0/1 Knapsack)

---

## 🧩 Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.12+ |
| UI | Streamlit (chat interface) |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`) |
| Vector Store | FAISS + Pickle |
| LLM | Google Gemini 2.5 Flash (via API) |
| Reranker | CrossEncoder (`ms-marco-MiniLM-L-6-v2`) |
| PDF Parsing | PyMuPDF (fitz) + OCR fallback |
| Database | SQLite |

---

## 🛠️ Setup

```bash
git clone https://github.com/<your-username>/CU_Assistant.git
cd CU_Assistant
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
GEMINI_KEY=your_gemini_api_key_here
```

Index your PDFs (place them in `data/pdfs/` first):

```bash
python scripts/index_all.py
```

Run the app:

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
CU_Assistant/
├── data/
│   ├── pdfs/               # Place your course PDFs here
│   ├── embeddings/          # FAISS index + metadata (auto-generated)
│   └── chat_history.db      # SQLite chat history (auto-generated)
├── modules/
│   ├── pdf_loader.py        # PDF text extraction (PyMuPDF)
│   ├── ocr_loader.py        # OCR-based PDF loading (scanned PDFs)
│   ├── embedder.py          # Text chunking + vector embedding + FAISS indexing
│   ├── retriever.py         # Semantic search over FAISS index
│   ├── reranker.py          # CrossEncoder reranking for better accuracy
│   ├── generator_gemini.py  # Gemini API integration for answer generation
│   ├── database.py          # SQLite chat history management
│   └── algorithms.py        # BFS, DFS, A*, Quick Sort, 0/1 Knapsack
├── scripts/
│   └── index_all.py         # Batch PDF indexing script
├── assets/                  # Logo, icons
├── app.py                   # Streamlit app entry point
├── .env                     # Gemini API key (not committed)
├── requirements.txt
├── CLAUDE.md
└── README.md
```

---

## ⚙️ How It Works

**Indexing (one-time per PDF set):**
1. PDFs in `data/pdfs/` are read using PyMuPDF
2. Text is chunked and encoded into 384-dim vectors using `all-MiniLM-L6-v2`
3. Vectors are stored in a FAISS index for fast similarity search

**Querying (every user question):**
1. User asks a question in the Streamlit chat UI
2. The question is encoded into a vector and searched against the FAISS index
3. Top-K relevant chunks are retrieved with source metadata
4. Chunks + question are sent to Gemini 2.5 Flash, which generates a grounded answer
5. The conversation is saved to SQLite for history

---

## 🔮 Future Enhancements

- 🗣️ Speech-to-text and voice output
- 🌐 Flask API + deployment on CU internal server
- 🤖 WhatsApp integration via Twilio
- 📊 Subject-wise performance analytics
- 🔁 Wire the CrossEncoder reranker into the main query pipeline

---

## 📄 License

MIT License © 2025 Purusattam Mandal
