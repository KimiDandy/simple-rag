"""
============================================
Embed Documents Script
============================================
Script ini digunakan untuk embed dokumen markdown
ke Pinecone vector database.

CARA PENGGUNAAN:
================
1. Pastikan file .env sudah dikonfigurasi
2. Pastikan dependencies sudah terinstall:
   pip install -r requirements.txt
3. Jalankan script:
   python scripts/embed_documents.py

Script akan:
1. Load file markdown (Daily Market Insight)
2. Split menjadi chunks
3. Generate embeddings dengan OpenAI
4. Upsert ke Pinecone namespace "simple-rag-kimi"

PENJELASAN PROSES:
==================
1. LOADING: Membaca file markdown
2. SPLITTING: Memecah menjadi chunks ~1000 karakter
3. EMBEDDING: Mengubah text menjadi vektor 1536 dimensi
4. UPSERTING: Menyimpan vektor ke Pinecone
============================================
"""

import sys
import os
from pathlib import Path

# Add parent directory to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Change working directory to project root for .env loading
os.chdir(project_root)

from config import settings
from utils import load_markdown_document, split_documents
from services import EmbeddingService
from logger import log_app, get_logger


def main():
    """
    Main function untuk embedding dokumen.
    
    Proses:
    1. Load dokumen markdown
    2. Split menjadi chunks
    3. Embed dan upsert ke Pinecone
    """
    logger = get_logger()
    
    print("=" * 60)
    print("📚 SIMPLE RAG - Document Embedding Script")
    print("=" * 60)
    
    # Path ke dokumen knowledge base
    # Sesuaikan path ini dengan lokasi file markdown kamu
    DOCUMENT_PATH = Path(__file__).parent.parent / "Daily Market Insight 13 Februari 2025_enhanced.md"
    
    # Validasi file exists
    if not DOCUMENT_PATH.exists():
        print(f"❌ Error: File tidak ditemukan: {DOCUMENT_PATH}")
        print("Pastikan file markdown sudah ada di folder project.")
        return
    
    print(f"\n📄 Dokumen: {DOCUMENT_PATH.name}")
    print(f"📊 Index Pinecone: {settings.pinecone_index_name}")
    print(f"📁 Namespace: {settings.pinecone_namespace}")
    print(f"🧮 Embedding Model: {settings.openai_embedding_model}")
    
    # Step 1: Load dokumen
    print("\n" + "-" * 40)
    print("STEP 1: Loading dokumen...")
    print("-" * 40)
    
    try:
        documents = load_markdown_document(str(DOCUMENT_PATH))
        print(f"✅ Berhasil load {len(documents)} dokumen")
        
        # Show preview
        if documents:
            content_preview = documents[0].page_content[:200]
            print(f"📝 Preview: {content_preview}...")
            print(f"📎 Metadata: {documents[0].metadata}")
        
        log_app("info", "Documents loaded", count=len(documents))
        
    except Exception as e:
        print(f"❌ Error loading dokumen: {e}")
        logger.log_error(e, context="Loading documents")
        return
    
    # Step 2: Split dokumen menjadi chunks
    print("\n" + "-" * 40)
    print("STEP 2: Splitting dokumen menjadi chunks...")
    print("-" * 40)
    
    try:
        chunks = split_documents(
            documents,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )
        
        print(f"✅ Dokumen dipecah menjadi {len(chunks)} chunks")
        print(f"📏 Chunk size: {settings.chunk_size} karakter")
        print(f"🔄 Overlap: {settings.chunk_overlap} karakter")
        
        # Show first chunk preview
        if chunks:
            print(f"\n📋 Contoh Chunk #1:")
            print(f"   Panjang: {len(chunks[0].page_content)} karakter")
            print(f"   Preview: {chunks[0].page_content[:150]}...")
        
        log_app(
            "info",
            "Documents split",
            chunk_count=len(chunks),
            chunk_size=settings.chunk_size
        )
        
    except Exception as e:
        print(f"❌ Error splitting dokumen: {e}")
        logger.log_error(e, context="Splitting documents")
        return
    
    # Step 3: Embed dan upsert ke Pinecone
    print("\n" + "-" * 40)
    print("STEP 3: Embedding dan upsert ke Pinecone...")
    print("-" * 40)
    
    print("⏳ Proses ini mungkin memakan waktu beberapa menit...")
    print("   (Tergantung jumlah chunks dan kecepatan network)")
    
    try:
        # Inisialisasi embedding service
        embedding_service = EmbeddingService()
        
        # Optional: Hapus data lama di namespace
        # Uncomment baris berikut jika ingin reset data
        # print("\n🗑️ Menghapus data lama di namespace...")
        # embedding_service.delete_namespace()
        
        # Embed dan upsert
        result = embedding_service.embed_documents(chunks)
        
        print(f"\n✅ EMBEDDING SELESAI!")
        print(f"   📊 Dokumen di-embed: {result['documents_embedded']}")
        print(f"   📁 Namespace: {result['namespace']}")
        print(f"   ⏱️ Durasi: {result['duration_seconds']} detik")
        
        # Get index stats
        stats = embedding_service.get_index_stats()
        print(f"\n📈 Index Stats:")
        print(f"   Total vectors: {stats.get('total_vectors', 'N/A')}")
        
        log_app("info", "Embedding completed", **result)
        
    except Exception as e:
        print(f"❌ Error embedding: {e}")
        logger.log_error(e, context="Embedding documents")
        raise
    
    print("\n" + "=" * 60)
    print("🎉 SELESAI! Dokumen sudah tersimpan di Pinecone.")
    print("=" * 60)
    print("\nSelanjutnya, jalankan Flask server:")
    print("   python app.py")
    print("\nLalu buka browser ke http://127.0.0.1:5000")


if __name__ == "__main__":
    main()
