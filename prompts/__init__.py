# ============================================
# Prompts Package
# ============================================
# Package ini berisi semua prompt templates
# untuk RAG chatbot
# ============================================

from .system_prompt import SYSTEM_PROMPT
from .rag_prompt import RAG_PROMPT_TEMPLATE, format_rag_prompt

__all__ = [
    "SYSTEM_PROMPT",
    "RAG_PROMPT_TEMPLATE",
    "format_rag_prompt"
]
