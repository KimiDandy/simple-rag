"""
============================================
Settings Configuration
============================================
File ini berisi class Settings yang menggunakan Pydantic
untuk memuat dan memvalidasi environment variables.

Pydantic akan otomatis membaca nilai dari file .env
dan memvalidasi tipe datanya.

Contoh penggunaan:
    from config import settings
    print(settings.openai_api_key)
============================================
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache


class Settings(BaseSettings):
    """
    Settings class menggunakan Pydantic untuk type-safe configuration.
    
    Setiap field akan otomatis diisi dari environment variable
    dengan nama yang sesuai (case-insensitive).
    
    Attributes:
        openai_api_key: API key untuk OpenAI
        openai_chat_model: Model untuk chat (default: gpt-5.1)
        openai_embedding_model: Model untuk embedding
        pinecone_api_key: API key untuk Pinecone
        pinecone_index_name: Nama index Pinecone
        pinecone_namespace: Namespace untuk vectors
        flask_debug: Mode debug Flask
        flask_port: Port server Flask
        rag_top_k: Jumlah dokumen yang diambil
        chunk_size: Ukuran chunk dokumen
        chunk_overlap: Overlap antar chunks
    """
    
    # OpenAI Configuration
    openai_api_key: str = Field(
        ...,  # ... berarti field ini required (wajib diisi)
        description="OpenAI API Key untuk autentikasi"
    )
    openai_chat_model: str = Field(
        default="gpt-5.1",
        description="Model OpenAI untuk chat completion"
    )
    openai_embedding_model: str = Field(
        default="text-embedding-3-small",
        description="Model OpenAI untuk text embedding"
    )
    
    # Pinecone Configuration
    pinecone_api_key: str = Field(
        ...,
        description="Pinecone API Key untuk autentikasi"
    )
    pinecone_index_name: str = Field(
        default="inspigo-pinecone",
        description="Nama index di Pinecone"
    )
    pinecone_namespace: str = Field(
        default="simple-rag-kimi",
        description="Namespace untuk menyimpan vectors"
    )
    
    # Flask Configuration
    flask_debug: bool = Field(
        default=True,
        description="Mode debug untuk Flask (True = development)"
    )
    flask_port: int = Field(
        default=5000,
        description="Port untuk Flask server"
    )
    
    # RAG Configuration
    rag_top_k: int = Field(
        default=5,
        description="Jumlah dokumen yang diambil dari vector search"
    )
    chunk_size: int = Field(
        default=1000,
        description="Ukuran chunk saat splitting dokumen (karakter)"
    )
    chunk_overlap: int = Field(
        default=200,
        description="Overlap antar chunks (karakter)"
    )
    
    class Config:
        """
        Pydantic Config untuk Settings.
        
        env_file: Path ke file .env
        env_file_encoding: Encoding file .env
        case_sensitive: Apakah nama variable case-sensitive
        """
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False  # OPENAI_API_KEY sama dengan openai_api_key


@lru_cache()
def get_settings() -> Settings:
    """
    Factory function untuk mendapatkan instance Settings.
    
    Menggunakan @lru_cache() agar Settings hanya dibuat sekali
    dan di-cache untuk penggunaan selanjutnya (Singleton pattern).
    
    Returns:
        Settings: Instance dari class Settings
    """
    return Settings()


# Singleton instance untuk digunakan di seluruh aplikasi
# Import dengan: from config import settings
settings = get_settings()
