"""
============================================
Retrieval Service - Untuk Query Vector Database
============================================
File ini berisi service untuk mengambil dokumen
yang relevan dari Pinecone berdasarkan query user.

PENJELASAN UNTUK PEMBELAJARAN:
==========================================

Bagaimana Retrieval Bekerja?
1. User mengirim query (pertanyaan)
2. Query di-embed menjadi vektor
3. Pinecone mencari vektor yang paling mirip
4. Return dokumen dengan similarity score tertinggi

Similarity Search:
Pinecone menggunakan cosine similarity untuk
mengukur kedekatan antar vektor:
- Score 1.0 = Identik
- Score 0.0 = Tidak mirip sama sekali
- Score negatif = Berlawanan makna

Top-K Retrieval:
Kita hanya ambil K dokumen teratas (misal K=5)
untuk diberikan ke LLM sebagai konteks.
============================================
"""

from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path

from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from pinecone import Pinecone

# Import dari modules internal
import sys
sys.path.append(str(Path(__file__).parent.parent))

from config import settings
from logger import get_logger, log_retrieval, log_app


class RetrievalService:
    """
    Service class untuk retrieval dokumen dari vector database.
    
    Class ini menangani:
    - Query ke Pinecone untuk similarity search
    - Filtering berdasarkan metadata
    - Formatting hasil retrieval
    
    Contoh penggunaan:
        service = RetrievalService()
        
        # Search dokumen relevan
        docs = service.search("Berapa inflasi AS?")
        
        for doc in docs:
            print(doc.page_content)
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
        Inisialisasi RetrievalService.
        
        Args:
            openai_api_key: OpenAI API key
            pinecone_api_key: Pinecone API key
            index_name: Nama Pinecone index
            namespace: Namespace untuk vectors
            embedding_model: Model embedding
        """
        self.logger = get_logger()
        
        # Gunakan nilai dari settings jika tidak di-pass
        self.openai_api_key = openai_api_key or settings.openai_api_key
        self.pinecone_api_key = pinecone_api_key or settings.pinecone_api_key
        self.index_name = index_name or settings.pinecone_index_name
        self.namespace = namespace or settings.pinecone_namespace
        self.embedding_model = embedding_model or settings.openai_embedding_model
        
        # Inisialisasi embeddings model (sama dengan yang digunakan saat embedding)
        self.embeddings = OpenAIEmbeddings(
            model=self.embedding_model,
            openai_api_key=self.openai_api_key
        )
        
        # Inisialisasi Pinecone
        self.pinecone_client = Pinecone(api_key=self.pinecone_api_key)
        self.index = self.pinecone_client.Index(self.index_name)
        
        # Create vector store untuk retrieval
        self.vector_store = PineconeVectorStore(
            index=self.index,
            embedding=self.embeddings,
            namespace=self.namespace
        )
        
        log_app(
            "info",
            "RetrievalService initialized",
            index_name=self.index_name,
            namespace=self.namespace
        )
    
    def search(
        self,
        query: str,
        top_k: int = None,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Search dokumen yang relevan dengan query.
        
        Method ini melakukan:
        1. Embed query menjadi vektor
        2. Similarity search di Pinecone
        3. Return top-K dokumen
        
        Args:
            query: Pertanyaan atau search query dari user
            top_k: Jumlah dokumen yang diambil (default dari settings)
            filter_dict: Filter berdasarkan metadata (optional)
        
        Returns:
            List[Document]: Dokumen yang relevan
        
        Contoh:
            service = RetrievalService()
            
            docs = service.search(
                query="Berapa inflasi AS bulan Januari?",
                top_k=5
            )
            
            for doc in docs:
                print(doc.page_content[:200])
        """
        if top_k is None:
            top_k = settings.rag_top_k
        
        log_app(
            "info",
            "Starting similarity search",
            query=query[:100],
            top_k=top_k
        )
        
        try:
            # Similarity search
            if filter_dict:
                documents = self.vector_store.similarity_search(
                    query=query,
                    k=top_k,
                    filter=filter_dict
                )
            else:
                documents = self.vector_store.similarity_search(
                    query=query,
                    k=top_k
                )
            
            # Log retrieval
            log_retrieval(
                query=query,
                documents=documents,
                namespace=self.namespace,
                top_k=top_k
            )
            
            return documents
            
        except Exception as e:
            self.logger.log_error(e, context="Similarity search")
            return []
    
    def search_with_scores(
        self,
        query: str,
        top_k: int = None,
        score_threshold: float = 0.0
    ) -> List[Tuple[Document, float]]:
        """
        Search dokumen dengan similarity scores.
        
        Sama seperti search() tapi juga return score
        untuk setiap dokumen. Berguna untuk debugging
        atau filtering berdasarkan relevance.
        
        Args:
            query: Search query
            top_k: Jumlah dokumen
            score_threshold: Minimum score untuk include dokumen
        
        Returns:
            List[Tuple[Document, float]]: Pasangan (dokumen, score)
        
        Contoh:
            results = service.search_with_scores(
                query="inflasi Indonesia",
                score_threshold=0.5  # Hanya ambil score > 0.5
            )
            
            for doc, score in results:
                print(f"Score: {score:.2f}")
                print(doc.page_content[:100])
        """
        if top_k is None:
            top_k = settings.rag_top_k
        
        try:
            # Search with scores
            results = self.vector_store.similarity_search_with_score(
                query=query,
                k=top_k
            )
            
            # Filter by score threshold
            if score_threshold > 0:
                results = [
                    (doc, score) for doc, score in results 
                    if score >= score_threshold
                ]
            
            # Log dengan scores
            documents = [doc for doc, _ in results]
            scores = [score for _, score in results]
            
            log_retrieval(
                query=query,
                documents=documents,
                scores=scores,
                namespace=self.namespace,
                top_k=top_k
            )
            
            return results
            
        except Exception as e:
            self.logger.log_error(e, context="Search with scores")
            return []
    
    def get_retriever(self, top_k: int = None):
        """
        Get LangChain Retriever untuk digunakan dalam chain.
        
        Retriever adalah interface standar LangChain untuk
        retrieval yang bisa langsung digunakan di chain.
        
        Args:
            top_k: Jumlah dokumen yang diambil
        
        Returns:
            VectorStoreRetriever: Retriever instance
        
        Contoh:
            retriever = service.get_retriever(top_k=5)
            
            # Gunakan dalam chain
            from langchain_core.runnables import RunnablePassthrough
            
            chain = (
                {"context": retriever, "question": RunnablePassthrough()}
                | prompt
                | llm
            )
        """
        if top_k is None:
            top_k = settings.rag_top_k
        
        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k}
        )


def retrieve_documents(
    query: str,
    top_k: int = None,
    namespace: Optional[str] = None
) -> List[Document]:
    """
    Convenience function untuk retrieve dokumen.
    
    Args:
        query: Search query
        top_k: Jumlah dokumen
        namespace: Pinecone namespace
    
    Returns:
        List[Document]: Dokumen relevan
    
    Contoh:
        from services import retrieve_documents
        
        docs = retrieve_documents("Bagaimana kondisi pasar?")
        for doc in docs:
            print(doc.page_content)
    """
    service = RetrievalService(namespace=namespace)
    return service.search(query, top_k)


def format_retrieved_context(documents: List[Document]) -> str:
    """
    Format list dokumen menjadi satu string konteks.
    
    Fungsi ini menggabungkan konten dari semua dokumen
    yang di-retrieve menjadi satu string yang siap
    dimasukkan ke prompt.
    
    Args:
        documents: List Document objects
    
    Returns:
        str: Konteks yang diformat
    
    Contoh:
        docs = retrieve_documents("inflasi")
        context = format_retrieved_context(docs)
        print(context)
    """
    if not documents:
        return "Tidak ada informasi relevan yang ditemukan."
    
    formatted_parts = []
    
    for i, doc in enumerate(documents, 1):
        content = doc.page_content
        
        # Tambahkan separator dan nomor
        formatted_parts.append(f"[Dokumen {i}]\n{content}")
    
    return "\n\n---\n\n".join(formatted_parts)
