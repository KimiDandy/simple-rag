"""
============================================
Embedding Service - Untuk Embed Dokumen ke Vector Database
============================================
File ini berisi service untuk:
1. Generate embeddings dari teks menggunakan OpenAI
2. Upsert embeddings ke Pinecone vector database

PENJELASAN UNTUK PEMBELAJARAN:
==========================================

Apa itu Embedding?
Embedding adalah representasi numerik (vektor) dari teks.
Model embedding mengubah teks menjadi array angka yang
menangkap makna semantik dari teks tersebut.

Contoh:
"kucing" → [0.1, 0.5, -0.3, ...]  (vektor 1536 dimensi)
"anjing" → [0.15, 0.48, -0.25, ...]

Teks dengan makna mirip akan memiliki vektor yang "dekat"
dalam ruang vektor (similarity tinggi).

Alur Embedding:
1. Load dokumen → chunks
2. Kirim chunks ke OpenAI Embedding API
3. Dapat vektor untuk setiap chunk
4. Simpan vektor + metadata ke Pinecone
============================================
"""

import time
from typing import List, Optional, Dict, Any
from pathlib import Path

from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from pinecone import Pinecone

# Import dari modules internal
import sys
sys.path.append(str(Path(__file__).parent.parent))

from config import settings
from logger import get_logger, log_app


class EmbeddingService:
    """
    Service class untuk mengelola embedding dan vector store.
    
    Class ini menangani:
    - Inisialisasi koneksi ke OpenAI dan Pinecone
    - Generate embeddings dari dokumen
    - Upsert embeddings ke vector database
    
    Contoh penggunaan:
        service = EmbeddingService()
        
        # Embed dokumen
        documents = [Document(page_content="...")]
        result = service.embed_documents(documents)
        
        print(f"Berhasil embed {result['documents_embedded']} dokumen")
    """
    
    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        pinecone_api_key: Optional[str] = None,
        index_name: Optional[str] = None,
        namespace: Optional[str] = None,
        embedding_model: Optional[str] = None
    ):
        """
        Inisialisasi EmbeddingService.
        
        Args:
            openai_api_key: OpenAI API key (default dari settings)
            pinecone_api_key: Pinecone API key (default dari settings)
            index_name: Nama Pinecone index (default dari settings)
            namespace: Namespace untuk vectors (default dari settings)
            embedding_model: Model embedding (default dari settings)
        """
        self.logger = get_logger()
        
        # Gunakan nilai dari settings jika tidak di-pass
        self.openai_api_key = openai_api_key or settings.openai_api_key
        self.pinecone_api_key = pinecone_api_key or settings.pinecone_api_key
        self.index_name = index_name or settings.pinecone_index_name
        self.namespace = namespace or settings.pinecone_namespace
        self.embedding_model = embedding_model or settings.openai_embedding_model
        
        # Inisialisasi embeddings model
        self.embeddings = OpenAIEmbeddings(
            model=self.embedding_model,
            openai_api_key=self.openai_api_key
        )
        
        # Inisialisasi Pinecone client
        self.pinecone_client = Pinecone(api_key=self.pinecone_api_key)
        
        # Get index reference
        self.index = self.pinecone_client.Index(self.index_name)
        
        log_app(
            "info",
            f"EmbeddingService initialized",
            embedding_model=self.embedding_model,
            index_name=self.index_name,
            namespace=self.namespace
        )
    
    def get_vector_store(self) -> PineconeVectorStore:
        """
        Get atau create PineconeVectorStore instance.
        
        PineconeVectorStore adalah wrapper LangChain untuk
        berinteraksi dengan Pinecone vector database.
        
        Returns:
            PineconeVectorStore: Vector store instance
        """
        return PineconeVectorStore(
            index=self.index,
            embedding=self.embeddings,
            namespace=self.namespace
        )
    
    def embed_documents(
        self,
        documents: List[Document],
        batch_size: int = 100
    ) -> Dict[str, Any]:
        """
        Embed list dokumen dan upsert ke Pinecone.
        
        Method ini melakukan:
        1. Generate embeddings untuk setiap dokumen
        2. Upsert embeddings ke Pinecone dengan metadata
        3. Return statistik proses
        
        Args:
            documents: List Document objects untuk di-embed
            batch_size: Jumlah dokumen per batch (untuk efisiensi)
        
        Returns:
            dict: Statistik proses embedding
                - documents_embedded: Jumlah dokumen yang di-embed
                - namespace: Namespace yang digunakan
                - duration_seconds: Waktu proses
        
        Contoh:
            service = EmbeddingService()
            docs = load_markdown_document("file.md")
            chunks = split_documents(docs)
            
            result = service.embed_documents(chunks)
            print(f"Selesai dalam {result['duration_seconds']:.2f} detik")
        """
        if not documents:
            log_app("warning", "No documents to embed")
            return {"documents_embedded": 0, "duration_seconds": 0}
        
        start_time = time.time()
        
        log_app(
            "info",
            f"Starting embedding process",
            document_count=len(documents),
            batch_size=batch_size
        )
        
        # Get vector store
        vector_store = self.get_vector_store()
        
        # Process in batches
        total_embedded = 0
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            batch_num = (i // batch_size) + 1
            total_batches = (len(documents) + batch_size - 1) // batch_size
            
            log_app(
                "info",
                f"Processing batch {batch_num}/{total_batches}",
                batch_size=len(batch)
            )
            
            try:
                # Upsert ke Pinecone
                # add_documents akan otomatis:
                # 1. Generate embeddings
                # 2. Upsert ke Pinecone dengan metadata
                vector_store.add_documents(batch)
                
                total_embedded += len(batch)
                
                log_app(
                    "info",
                    f"Batch {batch_num} completed",
                    documents_in_batch=len(batch),
                    total_embedded=total_embedded
                )
                
            except Exception as e:
                self.logger.log_error(e, context=f"Embedding batch {batch_num}")
                raise
        
        duration = time.time() - start_time
        
        result = {
            "documents_embedded": total_embedded,
            "namespace": self.namespace,
            "index_name": self.index_name,
            "embedding_model": self.embedding_model,
            "duration_seconds": round(duration, 2)
        }
        
        log_app("info", "Embedding process completed", **result)
        
        return result
    
    def delete_namespace(self) -> bool:
        """
        Hapus semua vectors di namespace current.
        
        HATI-HATI: Ini akan menghapus semua data di namespace!
        Berguna untuk reset atau update knowledge base.
        
        Returns:
            bool: True jika berhasil
        """
        try:
            self.index.delete(
                delete_all=True,
                namespace=self.namespace
            )
            log_app(
                "info",
                f"Deleted all vectors in namespace",
                namespace=self.namespace
            )
            return True
        except Exception as e:
            self.logger.log_error(e, context="Delete namespace")
            return False
    
    def get_index_stats(self) -> Dict[str, Any]:
        """
        Get statistik index Pinecone.
        
        Berguna untuk monitoring dan debugging.
        
        Returns:
            dict: Statistik index
        """
        try:
            stats = self.index.describe_index_stats()
            return {
                "total_vectors": stats.total_vector_count,
                "dimension": stats.dimension,
                "namespaces": dict(stats.namespaces)
            }
        except Exception as e:
            self.logger.log_error(e, context="Get index stats")
            return {"error": str(e)}


def embed_documents(
    documents: List[Document],
    namespace: Optional[str] = None
) -> Dict[str, Any]:
    """
    Convenience function untuk embed dokumen.
    
    Wrapper sederhana yang membuat EmbeddingService
    dan langsung melakukan embedding.
    
    Args:
        documents: List dokumen untuk di-embed
        namespace: Namespace Pinecone (optional)
    
    Returns:
        dict: Hasil embedding
    
    Contoh:
        from utils import load_markdown_document, split_documents
        from services import embed_documents
        
        docs = load_markdown_document("knowledge.md")
        chunks = split_documents(docs)
        
        result = embed_documents(chunks)
        print(f"Berhasil embed {result['documents_embedded']} chunks")
    """
    service = EmbeddingService(namespace=namespace)
    return service.embed_documents(documents)
