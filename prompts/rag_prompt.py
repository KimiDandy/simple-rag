"""
============================================
RAG Prompt Template
============================================
File ini berisi template untuk menggabungkan
konteks dokumen dengan pertanyaan user.

RAG (Retrieval-Augmented Generation) bekerja dengan:
1. Mengambil dokumen relevan dari vector database
2. Menggabungkan dokumen tersebut dengan pertanyaan user
3. Mengirim ke LLM untuk menghasilkan jawaban

Template ini mengatur bagaimana konteks dan pertanyaan
digabungkan sebelum dikirim ke model.
============================================
"""

# Template untuk RAG prompt
# {context} akan diganti dengan dokumen yang diambil dari Pinecone
# {question} akan diganti dengan pertanyaan user
RAG_PROMPT_TEMPLATE = """Gunakan konteks berikut untuk menjawab pertanyaan di akhir.

## Konteks Dokumen
{context}

---

## Pertanyaan
{question}

## Instruksi
- Jawab berdasarkan konteks di atas
- Jika konteks tidak cukup untuk menjawab, katakan bahwa informasi tidak tersedia
- Gunakan bahasa Indonesia yang baik
- Berikan jawaban yang informatif dan mudah dipahami
"""

# Template alternatif dengan format yang lebih ringkas
RAG_PROMPT_TEMPLATE_SHORT = """Konteks: {context}

Pertanyaan: {question}

Jawab berdasarkan konteks di atas dalam bahasa Indonesia."""


def format_rag_prompt(context: str, question: str, use_short: bool = False) -> str:
    """
    Fungsi untuk memformat RAG prompt dengan konteks dan pertanyaan.
    
    Fungsi ini menggabungkan dokumen yang diambil dari vector database
    (context) dengan pertanyaan user (question) menggunakan template
    yang sudah didefinisikan.
    
    Args:
        context (str): Teks konteks dari dokumen yang diambil.
                      Biasanya gabungan dari beberapa chunks dokumen.
        question (str): Pertanyaan dari user.
        use_short (bool): Gunakan template pendek jika True.
                         Default False (gunakan template lengkap).
    
    Returns:
        str: Prompt yang sudah diformat, siap dikirim ke LLM.
    
    Contoh penggunaan:
        >>> context = "Inflasi AS tercatat 3.00% YoY..."
        >>> question = "Berapa inflasi AS?"
        >>> prompt = format_rag_prompt(context, question)
        >>> print(prompt)
    """
    template = RAG_PROMPT_TEMPLATE_SHORT if use_short else RAG_PROMPT_TEMPLATE
    return template.format(context=context, question=question)


def format_context_from_documents(documents: list) -> str:
    """
    Fungsi untuk memformat list dokumen menjadi satu string konteks.
    
    Setiap dokumen akan dipisahkan dengan separator dan diberi nomor
    agar mudah dibaca oleh LLM.
    
    Args:
        documents (list): List of Document objects dari LangChain.
                         Setiap Document memiliki atribut:
                         - page_content: teks konten
                         - metadata: informasi tambahan
    
    Returns:
        str: String konteks yang sudah diformat.
    
    Contoh penggunaan:
        >>> from langchain_core.documents import Document
        >>> docs = [
        ...     Document(page_content="Dokumen 1..."),
        ...     Document(page_content="Dokumen 2...")
        ... ]
        >>> context = format_context_from_documents(docs)
    """
    if not documents:
        return "Tidak ada dokumen relevan yang ditemukan."
    
    formatted_docs = []
    for i, doc in enumerate(documents, 1):
        # Ambil metadata jika ada
        source = doc.metadata.get("source", "Unknown")
        
        # Format setiap dokumen dengan nomor
        formatted_doc = f"[Dokumen {i}]\n{doc.page_content}"
        formatted_docs.append(formatted_doc)
    
    # Gabungkan semua dokumen dengan separator
    return "\n\n---\n\n".join(formatted_docs)
