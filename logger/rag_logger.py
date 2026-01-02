"""
============================================
RAG Logger - Sistem Logging untuk RAG Application
============================================
File ini berisi sistem logging yang terstruktur untuk
mencatat semua aktivitas RAG, termasuk:
- Proses retrieval dokumen dari Pinecone
- API calls ke OpenAI
- Error dan exception

Log akan disimpan dalam format yang mudah dibaca
di folder logs/ dengan file terpisah untuk setiap jenis log.

PENTING UNTUK PEMBELAJARAN:
Logging sangat penting untuk debugging dan memahami
bagaimana sistem RAG bekerja. Dengan log yang baik,
kamu bisa melihat:
1. Query apa yang dikirim ke vector database
2. Dokumen apa yang dikembalikan
3. Berapa token yang digunakan API
4. Error apa yang terjadi dan kapan
============================================
"""

import os
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from functools import wraps


# Direktori untuk menyimpan log files
LOG_DIR = Path(__file__).parent.parent / "logs"


def ensure_log_directory():
    """
    Memastikan direktori logs/ ada.
    Jika tidak ada, akan dibuat secara otomatis.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)


class JSONFormatter(logging.Formatter):
    """
    Custom formatter untuk output log dalam format JSON.
    
    Format JSON memudahkan parsing log secara programatik
    dan sangat berguna untuk analisis atau monitoring.
    
    Output format:
    {
        "timestamp": "2026-01-02T22:30:00",
        "level": "INFO",
        "logger": "rag_app",
        "message": "...",
        ...custom_fields
    }
    """
    
    def format(self, record: logging.LogRecord) -> str:
        """
        Format log record menjadi JSON string.
        
        Args:
            record: LogRecord dari Python logging
            
        Returns:
            str: JSON string yang sudah diformat
        """
        # Base log data
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage()
        }
        
        # Tambahkan extra fields jika ada
        # Extra fields bisa ditambahkan saat logging
        if hasattr(record, 'extra_data'):
            log_data.update(record.extra_data)
        
        return json.dumps(log_data, ensure_ascii=False, indent=2)


class RAGLogger:
    """
    Logger class khusus untuk RAG Application.
    
    Class ini menyediakan logging terstruktur dengan
    beberapa handler untuk jenis log yang berbeda:
    - retrieval.log: Log proses pengambilan dokumen
    - api_calls.log: Log panggilan ke OpenAI API
    - app.log: Log aplikasi umum
    
    Contoh penggunaan:
        logger = RAGLogger()
        logger.log_retrieval(
            query="Berapa inflasi AS?",
            documents=retrieved_docs,
            scores=[0.9, 0.85, 0.8]
        )
    """
    
    def __init__(self, log_dir: Path = LOG_DIR):
        """
        Inisialisasi RAGLogger.
        
        Args:
            log_dir: Direktori untuk menyimpan file log.
                    Default: folder logs/ di root project.
        """
        self.log_dir = log_dir
        ensure_log_directory()
        
        # Setup different loggers untuk different purposes
        self.app_logger = self._setup_logger("app", "app.log")
        self.retrieval_logger = self._setup_logger("retrieval", "retrieval.log")
        self.api_logger = self._setup_logger("api_calls", "api_calls.log")
    
    def _setup_logger(self, name: str, filename: str) -> logging.Logger:
        """
        Setup individual logger dengan file handler.
        
        Args:
            name: Nama logger (untuk identifikasi)
            filename: Nama file log
            
        Returns:
            logging.Logger: Logger yang sudah dikonfigurasi
        """
        logger = logging.getLogger(f"rag_{name}")
        logger.setLevel(logging.DEBUG)
        
        # Hindari duplicate handlers
        if logger.handlers:
            return logger
        
        # File handler dengan JSON format
        file_handler = logging.FileHandler(
            self.log_dir / filename,
            encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(JSONFormatter())
        
        # Console handler untuk debugging (format readable)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_format = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        console_handler.setFormatter(console_format)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def log_retrieval(
        self,
        query: str,
        documents: List[Any],
        scores: Optional[List[float]] = None,
        namespace: str = "",
        top_k: int = 5
    ):
        """
        Log proses retrieval dokumen dari vector database.
        
        Method ini mencatat:
        - Query yang dikirim ke Pinecone
        - Dokumen yang dikembalikan
        - Similarity scores
        - Konfigurasi retrieval
        
        Args:
            query: Query search dari user
            documents: List dokumen yang diambil
            scores: Similarity scores (optional)
            namespace: Namespace Pinecone yang digunakan
            top_k: Jumlah dokumen yang diminta
        """
        # Prepare documents summary (jangan log full content, terlalu panjang)
        doc_summaries = []
        for i, doc in enumerate(documents):
            content = doc.page_content if hasattr(doc, 'page_content') else str(doc)
            summary = {
                "index": i + 1,
                "content_preview": content[:200] + "..." if len(content) > 200 else content,
                "content_length": len(content),
                "metadata": doc.metadata if hasattr(doc, 'metadata') else {}
            }
            if scores and i < len(scores):
                summary["score"] = scores[i]
            doc_summaries.append(summary)
        
        # Log dengan extra data
        log_record = self.retrieval_logger.makeRecord(
            "rag_retrieval",
            logging.INFO,
            "",
            0,
            f"Retrieval completed for query: {query[:100]}...",
            (),
            None
        )
        log_record.extra_data = {
            "type": "retrieval",
            "query": query,
            "namespace": namespace,
            "top_k": top_k,
            "documents_returned": len(documents),
            "documents": doc_summaries
        }
        self.retrieval_logger.handle(log_record)
    
    def log_api_call(
        self,
        model: str,
        messages: List[Dict],
        response: Optional[str] = None,
        tokens_used: Optional[Dict] = None,
        duration_ms: Optional[float] = None,
        error: Optional[str] = None
    ):
        """
        Log panggilan ke OpenAI API.
        
        Method ini mencatat:
        - Model yang digunakan
        - Messages yang dikirim
        - Response yang diterima
        - Token usage dan cost estimation
        - Waktu eksekusi
        
        Args:
            model: Nama model (e.g., "gpt-5.1")
            messages: List messages yang dikirim
            response: Response dari API (optional)
            tokens_used: Token usage info (optional)
            duration_ms: Waktu eksekusi dalam milliseconds
            error: Error message jika ada
        """
        # Prepare messages (hanya preview, bukan full content)
        messages_preview = []
        for msg in messages:
            content = msg.get("content", "")
            preview = {
                "role": msg.get("role", "unknown"),
                "content_preview": content[:200] + "..." if len(content) > 200 else content,
                "content_length": len(content)
            }
            messages_preview.append(preview)
        
        level = logging.ERROR if error else logging.INFO
        
        log_record = self.api_logger.makeRecord(
            "rag_api_calls",
            level,
            "",
            0,
            f"API call to {model}" + (f" - Error: {error}" if error else " - Success"),
            (),
            None
        )
        log_record.extra_data = {
            "type": "api_call",
            "model": model,
            "messages_count": len(messages),
            "messages": messages_preview,
            "response_preview": (response[:500] + "...") if response and len(response) > 500 else response,
            "tokens": tokens_used,
            "duration_ms": duration_ms,
            "error": error
        }
        self.api_logger.handle(log_record)
    
    def log_app(self, level: str, message: str, **kwargs):
        """
        Log aplikasi umum.
        
        Args:
            level: Level log (info, debug, warning, error)
            message: Pesan log
            **kwargs: Additional data untuk di-log
        """
        log_level = getattr(logging, level.upper(), logging.INFO)
        
        log_record = self.app_logger.makeRecord(
            "rag_app",
            log_level,
            "",
            0,
            message,
            (),
            None
        )
        log_record.extra_data = {
            "type": "app",
            **kwargs
        }
        self.app_logger.handle(log_record)
    
    def log_error(self, error: Exception, context: str = ""):
        """
        Log error dengan traceback.
        
        Args:
            error: Exception yang terjadi
            context: Konteks dimana error terjadi
        """
        import traceback
        
        log_record = self.app_logger.makeRecord(
            "rag_app",
            logging.ERROR,
            "",
            0,
            f"Error in {context}: {str(error)}",
            (),
            None
        )
        log_record.extra_data = {
            "type": "error",
            "context": context,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc()
        }
        self.app_logger.handle(log_record)


# Singleton instance untuk digunakan di seluruh aplikasi
_logger_instance: Optional[RAGLogger] = None


def get_logger() -> RAGLogger:
    """
    Get atau create singleton RAGLogger instance.
    
    Returns:
        RAGLogger: Singleton logger instance
    """
    global _logger_instance
    if _logger_instance is None:
        _logger_instance = RAGLogger()
    return _logger_instance


# Convenience functions untuk akses cepat
def log_retrieval(*args, **kwargs):
    """Shortcut untuk RAGLogger.log_retrieval()"""
    get_logger().log_retrieval(*args, **kwargs)


def log_api_call(*args, **kwargs):
    """Shortcut untuk RAGLogger.log_api_call()"""
    get_logger().log_api_call(*args, **kwargs)


def log_error(*args, **kwargs):
    """Shortcut untuk RAGLogger.log_error()"""
    get_logger().log_error(*args, **kwargs)


def log_app(*args, **kwargs):
    """Shortcut untuk RAGLogger.log_app()"""
    get_logger().log_app(*args, **kwargs)
