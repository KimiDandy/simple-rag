"""
============================================
Embedding Service - Vektorisasi Dokumen ke Pinecone
============================================
Service untuk embed dokumen ke vector database.

Pendekatan:
- Direct Pinecone SDK (bukan LangChain wrapper)
- embeddings.embed_documents() untuk generate vector
- pinecone_index.upsert() untuk simpan ke Pinecone
============================================
"""

import time
import json
from typing import List, Optional, Dict, Any

from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from pinecone import Pinecone

from config import settings
from logger import get_logger, log_app


class EmbeddingService:
    """
    Service untuk mengelola embedding dan penyimpanan ke Pinecone.
    
    Menggunakan direct Pinecone SDK untuk stabilitas.
    """
    
    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        pinecone_api_key: Optional[str] = None,
        index_name: Optional[str] = None,
        namespace: Optional[str] = None,
        embedding_model: Optional[str] = None
    ):
        """Inisialisasi EmbeddingService."""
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
        
        # Lazy initialization untuk Pinecone
        self._pinecone_client = None
        self._index = None
        
        log_app(
            "info",
            f"EmbeddingService initialized (lazy mode)",
            embedding_model=self.embedding_model,
            index_name=self.index_name,
            namespace=self.namespace
        )
    
    @property
    def pinecone_client(self):
        """Lazy initialization untuk Pinecone client."""
        if self._pinecone_client is None:
            log_app("info", "Connecting to Pinecone...")
            self._pinecone_client = Pinecone(api_key=self.pinecone_api_key)
            log_app("info", "Pinecone client initialized")
        return self._pinecone_client
    
    @property
    def index(self):
        """Lazy initialization untuk Pinecone index."""
        if self._index is None:
            log_app("info", f"Getting Pinecone index: {self.index_name}")
            self._index = self.pinecone_client.Index(self.index_name)
            log_app("info", "Pinecone index connected")
        return self._index
    
    def _sanitize_metadata(self, md: dict) -> dict:
        """
        Pastikan metadata kompatibel dengan Pinecone.
        Pinecone hanya mendukung: string, number, boolean, list of strings.
        """
        cleaned = {}
        for k, v in md.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                cleaned[k] = v
            elif isinstance(v, list):
                if all(isinstance(item, (str, int, float, bool)) for item in v):
                    cleaned[k] = [str(item) for item in v]
                else:
                    cleaned[k] = json.dumps(v, ensure_ascii=False)
            else:
                try:
                    cleaned[k] = json.dumps(v, ensure_ascii=False)
                except Exception:
                    cleaned[k] = str(v)
        return cleaned
    
    def embed_documents(
        self,
        documents: List[Document],
        batch_size: int = 100
    ) -> Dict[str, Any]:
        """
        Embed list dokumen dan upsert ke Pinecone.
        
        Args:
            documents: List Document objects untuk di-embed
            batch_size: Jumlah dokumen per batch
        
        Returns:
            dict: Statistik proses embedding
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
        
        # Extract texts dan metadata dari documents
        texts = []
        metadatas = []
        
        for i, doc in enumerate(documents):
            texts.append(doc.page_content)
            md = {
                "chunk_index": i,
                "namespace": self.namespace,
                **doc.metadata
            }
            metadatas.append(self._sanitize_metadata(md))
        
        # Step 1: Generate embeddings
        log_app("info", f"Generating embeddings for {len(texts)} chunks...")
        embeddings_list = self.embeddings.embed_documents(texts)
        log_app("info", f"Embeddings generated: {len(embeddings_list)} vectors")
        
        # Step 2: Prepare vectors untuk Pinecone
        vectors_to_upsert = []
        for i, (text, metadata, embedding) in enumerate(zip(texts, metadatas, embeddings_list)):
            vector_id = f"simple-rag_{self.namespace}_{i}"
            vectors_to_upsert.append({
                "id": vector_id,
                "values": embedding,
                "metadata": {
                    **metadata,
                    "text": text
                }
            })
        
        # Step 3: Upsert ke Pinecone dalam batches
        log_app("info", f"Upserting {len(vectors_to_upsert)} vectors to Pinecone...")
        
        num_batches = (len(vectors_to_upsert) + batch_size - 1) // batch_size
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i:i + batch_size]
            batch_num = (i // batch_size) + 1
            log_app("info", f"Upserting batch {batch_num}/{num_batches}...")
            self.index.upsert(vectors=batch, namespace=self.namespace)
        
        duration = time.time() - start_time
        
        result = {
            "documents_embedded": len(documents),
            "namespace": self.namespace,
            "index_name": self.index_name,
            "embedding_model": self.embedding_model,
            "duration_seconds": round(duration, 2)
        }
        
        log_app("info", "Embedding process completed", **result)
        
        return result
    
    def delete_namespace(self) -> bool:
        """Hapus semua vectors di namespace current."""
        try:
            self.index.delete(delete_all=True, namespace=self.namespace)
            log_app("info", f"Deleted all vectors in namespace", namespace=self.namespace)
            return True
        except Exception as e:
            self.logger.log_error(e, context="Delete namespace")
            return False
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistik index Pinecone."""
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
    """Convenience function untuk embed dokumen."""
    service = EmbeddingService(namespace=namespace)
    return service.embed_documents(documents)
