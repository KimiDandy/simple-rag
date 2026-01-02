"""
============================================
Text Splitter - Untuk Memecah Dokumen Menjadi Chunks
============================================
File ini berisi fungsi untuk memecah dokumen panjang
menjadi chunks yang lebih kecil untuk embedding.

PENJELASAN UNTUK PEMBELAJARAN:
==========================================

Mengapa perlu splitting?
1. Model embedding punya batas token (~8000 tokens)
2. Chunks kecil = retrieval lebih presisi
3. Chunks overlapping = konteks tidak terputus

Konsep penting:
- chunk_size: Ukuran maksimal setiap chunk (karakter)
- chunk_overlap: Berapa karakter yang overlap antar chunk

Contoh dengan chunk_size=100, overlap=20:

Dokumen asli:
"Lorem ipsum dolor sit amet, consectetur adipiscing elit..."

Chunk 1: "Lorem ipsum dolor sit amet, consectetur..."
                                    [overlap]
Chunk 2: "...adipiscing elit, sed do eiusmod tempor..."
                                    [overlap]
Chunk 3: "...eiusmod tempor incididunt ut labore..."

Overlap memastikan konteks tidak terputus di tengah kalimat.
============================================
"""

from typing import List, Optional
from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter
)


def create_text_splitter(
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    separators: Optional[List[str]] = None
) -> RecursiveCharacterTextSplitter:
    """
    Buat instance RecursiveCharacterTextSplitter.
    
    RecursiveCharacterTextSplitter adalah splitter paling umum
    yang mencoba memecah teks berdasarkan separator secara rekursif:
    1. Coba split berdasarkan separator pertama (\\n\\n)
    2. Jika chunk masih terlalu besar, coba separator kedua (\\n)
    3. Dan seterusnya...
    
    Args:
        chunk_size: Ukuran maksimal setiap chunk dalam karakter.
                   Nilai yang bagus: 500-2000 karakter.
                   Lebih kecil = lebih presisi tapi lebih banyak chunks.
                   
        chunk_overlap: Jumlah karakter overlap antar chunks.
                      Biasanya 10-20% dari chunk_size.
                      Contoh: chunk_size=1000, overlap=200
                      
        separators: Custom separators untuk splitting.
                   Default: ["\\n\\n", "\\n", " ", ""]
    
    Returns:
        RecursiveCharacterTextSplitter: Instance splitter yang siap digunakan
    
    Contoh:
        splitter = create_text_splitter(
            chunk_size=800,
            chunk_overlap=100
        )
        chunks = splitter.split_documents(documents)
    """
    # Default separators yang bagus untuk sebagian besar dokumen
    if separators is None:
        separators = [
            "\n\n",     # Paragraf (prioritas tertinggi)
            "\n",       # Baris baru
            ". ",       # Kalimat
            ", ",       # Klausa
            " ",        # Kata
            ""          # Karakter (fallback terakhir)
        ]
    
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=len,  # Gunakan len() untuk hitung panjang
        is_separator_regex=False
    )


def create_markdown_splitter(
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> RecursiveCharacterTextSplitter:
    """
    Buat splitter yang dioptimasi untuk dokumen Markdown.
    
    Splitter ini memperhatikan struktur markdown seperti
    headers, code blocks, dan lists.
    
    Args:
        chunk_size: Ukuran maksimal chunk
        chunk_overlap: Overlap antar chunks
    
    Returns:
        RecursiveCharacterTextSplitter: Splitter untuk markdown
    """
    # Separators khusus untuk markdown
    markdown_separators = [
        "\n## ",      # Header level 2
        "\n### ",     # Header level 3
        "\n#### ",    # Header level 4
        "\n\n",       # Paragraf
        "\n",         # Baris baru
        ". ",         # Kalimat
        " ",          # Kata
        ""            # Karakter
    ]
    
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=markdown_separators,
        length_function=len
    )


def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    use_markdown_splitter: bool = True
) -> List[Document]:
    """
    Split list dokumen menjadi chunks yang lebih kecil.
    
    Fungsi ini adalah main entry point untuk splitting dokumen.
    Setiap Document akan dipecah dan metadata-nya dipertahankan.
    
    Args:
        documents: List Document objects untuk di-split
        chunk_size: Ukuran maksimal setiap chunk (karakter)
        chunk_overlap: Overlap antar chunks (karakter)
        use_markdown_splitter: Gunakan markdown-aware splitter
    
    Returns:
        List[Document]: List Document chunks yang sudah dipecah
    
    Contoh:
        from utils import load_markdown_document, split_documents
        
        # Load dokumen
        docs = load_markdown_document("knowledge_base.md")
        
        # Split menjadi chunks
        chunks = split_documents(
            docs, 
            chunk_size=800, 
            chunk_overlap=100
        )
        
        print(f"Dokumen asli: {len(docs)}")
        print(f"Setelah split: {len(chunks)} chunks")
        
        # Lihat chunk pertama
        print(chunks[0].page_content)
    """
    if not documents:
        return []
    
    # Pilih splitter
    if use_markdown_splitter:
        splitter = create_markdown_splitter(chunk_size, chunk_overlap)
    else:
        splitter = create_text_splitter(chunk_size, chunk_overlap)
    
    # Split documents
    chunks = splitter.split_documents(documents)
    
    # Tambah chunk index ke metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["total_chunks"] = len(chunks)
    
    return chunks


def split_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[str]:
    """
    Split teks biasa (string) menjadi list of strings.
    
    Berguna jika kamu hanya punya string dan tidak perlu
    Document object dengan metadata.
    
    Args:
        text: Teks yang akan di-split
        chunk_size: Ukuran maksimal chunk
        chunk_overlap: Overlap antar chunks
    
    Returns:
        List[str]: List string chunks
    
    Contoh:
        text = open("file.txt").read()
        chunks = split_text(text, chunk_size=500)
        print(f"Split menjadi {len(chunks)} chunks")
    """
    splitter = create_text_splitter(chunk_size, chunk_overlap)
    return splitter.split_text(text)


def estimate_chunks(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> dict:
    """
    Estimasi berapa chunks yang akan dihasilkan.
    
    Berguna untuk preview sebelum actual splitting,
    terutama untuk estimasi biaya embedding.
    
    Args:
        text: Teks yang akan di-split
        chunk_size: Ukuran maksimal chunk
        chunk_overlap: Overlap antar chunks
    
    Returns:
        dict: Informasi estimasi chunks
    
    Contoh:
        info = estimate_chunks(long_text)
        print(f"Estimasi: {info['estimated_chunks']} chunks")
        print(f"Panjang teks: {info['text_length']} karakter")
    """
    text_length = len(text)
    
    # Rumus estimasi kasar
    effective_chunk_size = chunk_size - chunk_overlap
    estimated_chunks = max(1, text_length // effective_chunk_size)
    
    # Actual split untuk hitungan tepat
    actual_chunks = split_text(text, chunk_size, chunk_overlap)
    
    return {
        "text_length": text_length,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "estimated_chunks": estimated_chunks,
        "actual_chunks": len(actual_chunks),
        "avg_chunk_length": sum(len(c) for c in actual_chunks) / len(actual_chunks) if actual_chunks else 0
    }
