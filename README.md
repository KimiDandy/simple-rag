# 🤖 Simple RAG Chatbot

Aplikasi chatbot sederhana dengan **Retrieval-Augmented Generation (RAG)** untuk pembelajaran. Dibangun dengan Python, LangChain, Pinecone, dan OpenAI.

## 📋 Daftar Isi

- [Apa itu RAG?](#apa-itu-rag)
- [Struktur Project](#struktur-project)
- [Instalasi](#instalasi)
- [Cara Menjalankan](#cara-menjalankan)
- [Penjelasan Alur RAG](#penjelasan-alur-rag)
- [API Endpoints](#api-endpoints)
- [Troubleshooting](#troubleshooting)

---

## 🧠 Apa itu RAG?

**RAG (Retrieval-Augmented Generation)** adalah teknik yang menggabungkan:

1. **Retrieval**: Mengambil informasi relevan dari database berdasarkan pertanyaan
2. **Generation**: Menggunakan LLM untuk menghasilkan jawaban berdasarkan informasi tersebut

### Mengapa RAG?

- LLM memiliki "knowledge cutoff" (tidak tahu informasi setelah tanggal training)
- RAG memungkinkan LLM mengakses informasi terkini dari dokumen kita
- Lebih akurat karena jawaban berdasarkan dokumen spesifik

### Alur RAG Sederhana:

```
User Question → Embed Question → Search Vector DB → Get Relevant Docs →
Format Prompt (Context + Question) → Send to LLM → Generate Answer
```

---

## 📁 Struktur Project

```
simple-rag/
├── app.py                    # Flask server (entry point)
├── requirements.txt          # Dependencies
├── .env                      # API keys (JANGAN commit!)
├── .env.example              # Template untuk .env
├── README.md                 # Dokumentasi ini
│
├── config/                   # Konfigurasi
│   ├── __init__.py
│   └── settings.py           # Load environment variables
│
├── prompts/                  # Prompt templates
│   ├── __init__.py
│   ├── system_prompt.py      # Persona AI
│   └── rag_prompt.py         # Template RAG
│
├── services/                 # Core services
│   ├── __init__.py
│   ├── embedding_service.py  # Embed & upsert ke Pinecone
│   ├── retrieval_service.py  # Query vector database
│   └── chat_service.py       # Chat dengan RAG
│
├── utils/                    # Utilities
│   ├── __init__.py
│   ├── document_loader.py    # Load file markdown
│   └── text_splitter.py      # Split dokumen ke chunks
│
├── logger/                   # Logging system
│   ├── __init__.py
│   └── rag_logger.py         # Structured logging
│
├── logs/                     # Log files (auto-created)
│
├── scripts/                  # One-time scripts
│   └── embed_documents.py    # Script untuk embed dokumen
│
├── static/                   # Frontend assets
│   ├── css/style.css
│   └── js/chat.js
│
├── templates/                # HTML templates
│   └── index.html
│
└── data/                     # Data storage
    └── conversations/        # Conversation history (JSON)
```

---

## ⚙️ Instalasi

### 1. Prerequisites

- Python 3.11 atau lebih baru
- pip (Python package manager)
- API Key OpenAI
- Akun Pinecone dengan index yang sudah dibuat

### 2. Clone/Download Project

```bash
cd d:\Programming\simple-rag
```

### 3. (Opsional) Buat Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate  # Windows
# atau
source venv/bin/activate  # Mac/Linux
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Konfigurasi .env

Copy `.env.example` ke `.env` dan isi dengan API keys kamu:

```bash
cp .env.example .env
```

Edit file `.env`:

```env
# OpenAI
OPENAI_API_KEY=sk-proj-xxx...
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

# Pinecone
PINECONE_API_KEY=xxx...
PINECONE_INDEX_NAME=your-index-name
PINECONE_NAMESPACE=simple-rag
```

---

## 🚀 Cara Menjalankan

### Step 1: Embed Dokumen ke Pinecone

```bash
python scripts/embed_documents.py
```

Script ini akan:

1. Load file markdown dari folder (default: `Daily Market Insight 13 Februari 2025_enhanced.md`)
2. Split menjadi chunks (~1000 karakter)
3. Generate embeddings dengan OpenAI
4. Upsert ke Pinecone

Output yang diharapkan:

```
============================================
📚 SIMPLE RAG - Document Embedding Script
============================================

📄 Dokumen: Daily Market Insight 13 Februari 2025_enhanced.md
📊 Index Pinecone: your-index-name
📁 Namespace: simple-rag

STEP 1: Loading dokumen...
✅ Berhasil load 1 dokumen

STEP 2: Splitting dokumen menjadi chunks...
✅ Dokumen dipecah menjadi 45 chunks

STEP 3: Embedding dan upsert ke Pinecone...
✅ EMBEDDING SELESAI!
   📊 Dokumen di-embed: 45
   ⏱️ Durasi: 12.5 detik

🎉 SELESAI!
```

### Step 2: Jalankan Flask Server

```bash
python app.py
```

Output:

```
============================================
🚀 SIMPLE RAG CHATBOT - Starting Server
============================================

📊 Configuration:
   Chat Model: gpt-5.1
   Embedding Model: text-embedding-3-small
   Pinecone Index: your-index-name
   Namespace: simple-rag

🌐 Server URL: http://127.0.0.1:5000
```

### Step 3: Buka Browser

1. Buka `http://127.0.0.1:5000`
2. Mulai chat dengan pertanyaan tentang dokumen yang sudah di-embed

---

## 🔄 Penjelasan Alur RAG

### 1. Document Processing (Sekali Saja)

```
Markdown File → Load → Split Chunks → Embed → Store di Pinecone
```

**File terkait:**

- `utils/document_loader.py` - Load file markdown
- `utils/text_splitter.py` - Split ke chunks
- `services/embedding_service.py` - Generate embeddings & upsert

### 2. Chat Flow (Setiap Pertanyaan)

```
User Question
    ↓
[Embed Question dengan OpenAI]
    ↓
[Search Pinecone → Dapat Top-5 Chunks]
    ↓
[Format: System Prompt + Context + Question]
    ↓
[Kirim ke GPT]
    ↓
[Return Answer ke User]
```

**File terkait:**

- `services/retrieval_service.py` - Query Pinecone
- `services/chat_service.py` - Orchestrate RAG + Chat
- `prompts/system_prompt.py` - Persona AI
- `prompts/rag_prompt.py` - Template prompt

### 3. Logging (Untuk Debugging)

Semua log disimpan di folder `logs/`:

- `app.log` - Log aplikasi umum
- `retrieval.log` - Log proses retrieval (query, dokumen yang diambil)
- `api_calls.log` - Log panggilan API OpenAI

---

## 📡 API Endpoints

| Method | Endpoint                  | Deskripsi              |
| ------ | ------------------------- | ---------------------- |
| GET    | `/`                       | Halaman chat           |
| POST   | `/api/chat`               | Kirim pesan            |
| GET    | `/api/conversations`      | List conversations     |
| POST   | `/api/conversations/new`  | Buat conversation baru |
| GET    | `/api/conversations/{id}` | Get history            |
| DELETE | `/api/conversations/{id}` | Hapus conversation     |
| GET    | `/api/health`             | Health check           |

### Contoh Request Chat

```bash
curl -X POST http://127.0.0.1:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Berapa inflasi AS?", "conversation_id": null}'
```

### Response

```json
{
  "success": true,
  "data": {
    "answer": "Berdasarkan dokumen...",
    "conversation_id": "xxx-xxx-xxx",
    "retrieved_documents": [...],
    "tokens_used": {
      "prompt_tokens": 1234,
      "completion_tokens": 256,
      "total_tokens": 1490
    }
  }
}
```

---

## 🔍 Troubleshooting

### Error: "File tidak ditemukan"

Pastikan file markdown yang ingin di-embed ada di root folder project.

### Error: "Invalid API Key"

Cek konfigurasi di file `.env`:

- Pastikan API key benar
- Pastikan tidak ada spasi di sekitar nilai

### Error: "Index not found"

- Buat index di Pinecone dashboard
- Pastikan nama index di `.env` sesuai

### Error: "Dimension mismatch"

- Model `text-embedding-3-small` menghasilkan vektor 1536 dimensi
- Pastikan index Pinecone juga 1536 dimensi

### Mau Reset Data?

1. Hapus namespace di Pinecone dashboard
2. Jalankan ulang `python scripts/embed_documents.py`

---

## 📚 Resources untuk Belajar

- [LangChain Documentation](https://docs.langchain.com)
- [Pinecone Documentation](https://docs.pinecone.io)
- [OpenAI API Reference](https://platform.openai.com/docs)
- [RAG Tutorial by LangChain](https://python.langchain.com/docs/tutorials/rag/)

---

## 🤝 Kontribusi

Project ini dibuat untuk pembelajaran. Silakan fork dan modifikasi sesuai kebutuhan

---
