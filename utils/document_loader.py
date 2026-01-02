"""
============================================
Document Loader - Untuk Memuat Dokumen Markdown
============================================
File ini berisi class dan fungsi untuk memuat
dokumen markdown dan mengkonversinya menjadi
LangChain Document objects.

PENJELASAN UNTUK PEMBELAJARAN:
Document dalam konteks RAG adalah unit informasi
yang akan di-embed dan disimpan di vector database.

Setiap Document memiliki:
- page_content: Teks konten dokumen
- metadata: Informasi tambahan (judul, sumber, dll)

Proses loading dokumen adalah langkah pertama
dalam pipeline RAG:
1. Load dokumen (file ini)
2. Split menjadi chunks
3. Embed menjadi vectors
4. Simpan di vector database
============================================
"""

import os
import re
from pathlib import Path
from typing import List, Optional, Dict, Any
from langchain_core.documents import Document


class MarkdownLoader:
    """
    Class untuk memuat file Markdown dan mengkonversinya
    menjadi LangChain Document object.
    
    Mendukung:
    - YAML frontmatter (metadata di bagian atas file)
    - Ekstraksi heading sebagai metadata
    - Multiple encoding support
    
    Contoh penggunaan:
        loader = MarkdownLoader("path/to/file.md")
        documents = loader.load()
        
        for doc in documents:
            print(doc.page_content)
            print(doc.metadata)
    """
    
    def __init__(
        self,
        file_path: str,
        encoding: str = "utf-8",
        extract_metadata: bool = True
    ):
        """
        Inisialisasi MarkdownLoader.
        
        Args:
            file_path: Path ke file markdown
            encoding: Encoding file (default: utf-8)
            extract_metadata: Apakah ekstrak metadata dari frontmatter
        """
        self.file_path = Path(file_path)
        self.encoding = encoding
        self.extract_metadata = extract_metadata
        
        # Validasi file exists
        if not self.file_path.exists():
            raise FileNotFoundError(f"File tidak ditemukan: {file_path}")
        
        if not self.file_path.suffix.lower() in [".md", ".markdown"]:
            raise ValueError(f"File bukan markdown: {file_path}")
    
    def _parse_frontmatter(self, content: str) -> tuple[Dict[str, Any], str]:
        """
        Parse YAML frontmatter dari konten markdown.
        
        Frontmatter adalah metadata dalam format YAML
        di bagian atas file, diawali dan diakhiri dengan ---
        
        Contoh:
            ---
            title: My Document
            author: John Doe
            ---
            
            # Konten dimulai di sini...
        
        Args:
            content: Konten markdown lengkap
            
        Returns:
            tuple: (metadata dict, konten tanpa frontmatter)
        """
        metadata = {}
        main_content = content
        
        # Pattern untuk frontmatter: dimulai dengan --- di awal file
        frontmatter_pattern = r'^---\s*\n(.*?)\n---\s*\n'
        match = re.match(frontmatter_pattern, content, re.DOTALL)
        
        if match:
            frontmatter_text = match.group(1)
            main_content = content[match.end():]
            
            # Parse YAML-like frontmatter (simple key: value)
            for line in frontmatter_text.split('\n'):
                line = line.strip()
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip().lower().replace(' ', '_')
                    value = value.strip()
                    
                    # Convert boolean-like values
                    if value.lower() in ['true', 'yes']:
                        value = True
                    elif value.lower() in ['false', 'no']:
                        value = False
                    
                    metadata[key] = value
        
        return metadata, main_content
    
    def _extract_title(self, content: str) -> Optional[str]:
        """
        Ekstrak judul dari heading pertama (#).
        
        Args:
            content: Konten markdown
            
        Returns:
            str atau None: Judul dokumen
        """
        # Cari heading level 1 atau 2
        for pattern in [r'^#\s+(.+)$', r'^##\s+(.+)$']:
            match = re.search(pattern, content, re.MULTILINE)
            if match:
                return match.group(1).strip()
        
        return None
    
    def load(self) -> List[Document]:
        """
        Load file markdown dan return sebagai list Document.
        
        Returns:
            List[Document]: List berisi satu Document object
        
        Contoh:
            loader = MarkdownLoader("daily_insight.md")
            docs = loader.load()
            print(docs[0].page_content)
        """
        # Baca file content
        with open(self.file_path, 'r', encoding=self.encoding) as f:
            content = f.read()
        
        # Parse frontmatter jika diminta
        metadata = {
            "source": str(self.file_path),
            "filename": self.file_path.name
        }
        
        if self.extract_metadata:
            frontmatter_metadata, content = self._parse_frontmatter(content)
            metadata.update(frontmatter_metadata)
            
            # Ekstrak title jika tidak ada di frontmatter
            if 'title' not in metadata:
                title = self._extract_title(content)
                if title:
                    metadata['title'] = title
        
        # Buat Document object
        document = Document(
            page_content=content.strip(),
            metadata=metadata
        )
        
        return [document]


def load_markdown_document(
    file_path: str,
    encoding: str = "utf-8"
) -> List[Document]:
    """
    Convenience function untuk load markdown file.
    
    Fungsi ini adalah wrapper sederhana untuk MarkdownLoader
    yang bisa langsung digunakan tanpa membuat instance class.
    
    Args:
        file_path: Path ke file markdown
        encoding: Encoding file (default: utf-8)
    
    Returns:
        List[Document]: List berisi Document object
    
    Contoh:
        from utils import load_markdown_document
        
        docs = load_markdown_document("path/to/file.md")
        for doc in docs:
            print(doc.page_content[:100])
    """
    loader = MarkdownLoader(file_path, encoding)
    return loader.load()


def load_multiple_documents(
    directory_path: str,
    pattern: str = "*.md",
    recursive: bool = False
) -> List[Document]:
    """
    Load multiple markdown files dari directory.
    
    Berguna jika kamu punya banyak file knowledge base
    yang perlu di-embed sekaligus.
    
    Args:
        directory_path: Path ke directory
        pattern: Glob pattern untuk filter files
        recursive: Apakah scan subdirectories
    
    Returns:
        List[Document]: List semua Document dari file yang ditemukan
    
    Contoh:
        docs = load_multiple_documents(
            "./knowledge_base",
            pattern="*.md",
            recursive=True
        )
        print(f"Loaded {len(docs)} documents")
    """
    directory = Path(directory_path)
    
    if not directory.exists():
        raise FileNotFoundError(f"Directory tidak ditemukan: {directory_path}")
    
    all_documents = []
    
    # Tentukan method berdasarkan recursive flag
    if recursive:
        files = directory.rglob(pattern)
    else:
        files = directory.glob(pattern)
    
    for file_path in files:
        try:
            docs = load_markdown_document(str(file_path))
            all_documents.extend(docs)
        except Exception as e:
            print(f"Warning: Gagal load {file_path}: {e}")
    
    return all_documents
