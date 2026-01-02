"""
============================================
Retrieval Service - Query Vector Database
============================================
Service untuk retrieve dokumen dari Pinecone.

Pendekatan:
- Direct Pinecone SDK (bukan LangChain wrapper)
- embeddings.embed_query() untuk generate query vector
- pinecone_index.query() untuk similarity search
============================================
"""

from typing import List, Optional, Dict, Any, Tuple

from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from pinecone import Pinecone

from config import settings
from logger import get_logger, log_retrieval, log_app


class RetrievalService:
    """
    Service untuk retrieval dokumen dari Pinecone.
    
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
        """Inisialisasi RetrievalService."""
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
            "RetrievalService initialized (lazy mode)",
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
    
    def search(
        self,
        query: str,
        top_k: int = None,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Search dokumen menggunakan direct Pinecone query.
        
        Args:
            query: Pertanyaan user
            top_k: Jumlah dokumen yang diambil
            filter_dict: Filter metadata (optional)
        
        Returns:
            List[Document]: Dokumen yang relevan
        """
        if top_k is None:
            top_k = settings.rag_top_k
        
        log_app("info", f"Retrieving documents for query: '{query[:50]}...'")
        log_app("info", f"Namespace: {self.namespace}, k={top_k}")
        
        try:
            # Step 1: Generate query embedding
            query_embedding = self.embeddings.embed_query(query)
            log_app("info", f"Generated embedding ({len(query_embedding)} dims)")
            
            # Step 2: Direct Pinecone query
            results = self.index.query(
                namespace=self.namespace,
                vector=query_embedding,
                top_k=top_k,
                filter=filter_dict if filter_dict else None,
                include_metadata=True
            )
            
            matches = results.get('matches', [])
            log_app("info", f"Retrieved {len(matches)} documents from Pinecone")
            
            # Step 3: Convert to LangChain Documents
            documents = []
            scores = []
            
            for match in matches:
                metadata = match.get('metadata', {})
                text = metadata.get('text', '')
                
                clean_metadata = {k: v for k, v in metadata.items() if k != 'text'}
                clean_metadata['score'] = match.get('score', 0.0)
                clean_metadata['id'] = match.get('id', '')
                
                doc = Document(
                    page_content=text,
                    metadata=clean_metadata
                )
                documents.append(doc)
                scores.append(match.get('score', 0.0))
            
            log_retrieval(
                query=query,
                documents=documents,
                scores=scores,
                namespace=self.namespace,
                top_k=top_k
            )
            
            return documents
            
        except Exception as e:
            self.logger.log_error(e, context="Similarity search")
            log_app("error", f"Error during retrieval: {e}")
            return []
    
    def search_with_scores(
        self,
        query: str,
        top_k: int = None,
        score_threshold: float = 0.0
    ) -> List[Tuple[Document, float]]:
        """Search dokumen dengan similarity scores."""
        if top_k is None:
            top_k = settings.rag_top_k
        
        documents = self.search(query, top_k)
        
        results = []
        for doc in documents:
            score = doc.metadata.get('score', 0.0)
            if score >= score_threshold:
                results.append((doc, score))
        
        return results


def retrieve_documents(
    query: str,
    top_k: int = None,
    namespace: Optional[str] = None
) -> List[Document]:
    """Convenience function untuk retrieve dokumen."""
    service = RetrievalService(namespace=namespace)
    return service.search(query, top_k)


def format_retrieved_context(documents: List[Document]) -> str:
    """Format list dokumen menjadi satu string konteks."""
    if not documents:
        return "Tidak ada informasi relevan yang ditemukan."
    
    formatted_parts = []
    for i, doc in enumerate(documents, 1):
        content = doc.page_content
        score = doc.metadata.get('score', 'N/A')
        formatted_parts.append(f"[Dokumen {i}] (Score: {score})\n{content}")
    
    return "\n\n---\n\n".join(formatted_parts)
