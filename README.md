# 📚 Document Q&A Bot

An AI-powered chatbot that answers questions from your own PDF documents using RAG (Retrieval Augmented Generation).

## 🔍 What it Does
- Upload your PDF/Word documents
- Ask any question about them
- Get accurate answers with source citations (filename + page number)
- No hallucinations — answers only from your documents

## 🛠️ Tech Stack
- **Python 3.11**
- **Google Gemini AI** — for embeddings and answer generation
- **FAISS** — vector database for similarity search
- **PyPDF** — PDF text extraction
- **Streamlit** — web interface
- **python-dotenv** — secure API key management


## ⚙️ How it Works
1. **Ingest** — PDFs are read, split into chunks, converted to vectors and stored in FAISS
2. **Query** — User question is converted to vector, similar chunks are retrieved
3. **Generate** — Gemini AI answers using only the retrieved chunks with citations

## 🚀 Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/Godavarikandalam/document-qa-bot.git
cd document-qa-bot
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your API key
Create a `.env` file

### 5. Add documents
Place your PDF files in the `data/` folder.

### 6. Run ingestion
```bash
python -m src.ingest
```

### 7. Run the app
```bash
streamlit run app.py
```

## 🌐 Live Demo
https://document-app-bot-mn2rt7jccnxhh6vhvzrt7s.streamlit.app/
