"""
============================================
Chat Service - RAG Chat Completion Service
============================================
File ini berisi service untuk chat completion
yang terintegrasi dengan RAG.

PENJELASAN UNTUK PEMBELAJARAN:
==========================================

Alur RAG Chat:
1. User kirim pertanyaan
2. Retrieve dokumen relevan dari Pinecone
3. Gabungkan dokumen (context) dengan pertanyaan
4. Kirim ke GPT-5.1 untuk generate jawaban
5. Return jawaban ke user

Komponen Penting:
- System Prompt: Mendefinisikan persona AI
- RAG Prompt: Template untuk context + question
- Conversation History: Untuk multi-turn chat
- Token Tracking: Untuk monitoring usage
============================================
"""

import time
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any, Generator

from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)
from langchain_core.documents import Document

from config import settings
from logger import get_logger, log_api_call, log_app
from prompts import SYSTEM_PROMPT, format_rag_prompt
from prompts.rag_prompt import format_context_from_documents


# Direktori untuk menyimpan conversation history
CONVERSATIONS_DIR = Path(__file__).parent.parent / "data" / "conversations"


class ChatService:
    """
    Service class untuk RAG-enabled chat completion.
    
    Class ini menangani:
    - Integr retrieval dengan chat
    - Conversation history management
    - Token usage tracking
    
    PENTING: Menggunakan lazy initialization untuk services.
    RetrievalService hanya dibuat saat chat pertama kali dipanggil.
    
    Contoh penggunaan:
        service = ChatService()
        
        # Chat dengan RAG
        response = service.chat(
            message="Berapa inflasi AS?",
            conversation_id="user-123-conv-1"
        )
        
        print(response["answer"])
    """
    
    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.7
    ):
        """
        Inisialisasi ChatService.
        
        Args:
            openai_api_key: OpenAI API key
            model_name: Nama model chat (default: gpt-5.1)
            temperature: Kreativitas response (0-1)
        """
        self.logger = get_logger()
        
        self.openai_api_key = openai_api_key or settings.openai_api_key
        self.model_name = model_name or settings.openai_chat_model
        self.temperature = temperature
        
        # Inisialisasi ChatOpenAI
        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            openai_api_key=self.openai_api_key
        )
        
        # Lazy initialization untuk RetrievalService
        # Hanya dibuat saat pertama kali dibutuhkan
        self._retrieval_service = None
        
        # Pastikan direktori conversations ada
        CONVERSATIONS_DIR.mkdir(parents=True, exist_ok=True)
        
        log_app(
            "info",
            "ChatService initialized (lazy mode)",
            model=self.model_name,
            temperature=self.temperature
        )
    
    @property
    def retrieval_service(self):
        """Lazy initialization untuk RetrievalService."""
        if self._retrieval_service is None:
            # Import here to avoid circular import issues
            from services.retrieval_service import RetrievalService
            log_app("info", "Creating RetrievalService...")
            self._retrieval_service = RetrievalService()
        return self._retrieval_service
    
    def _get_conversation_path(self, conversation_id: str) -> Path:
        """Get path file untuk conversation tertentu."""
        return CONVERSATIONS_DIR / f"{conversation_id}.json"
    
    def create_conversation(self) -> str:
        """
        Buat conversation baru.
        
        Returns:
            str: ID conversation yang baru dibuat
        """
        conversation_id = str(uuid.uuid4())
        
        conversation_data = {
            "id": conversation_id,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "messages": []
        }
        
        self._save_conversation(conversation_id, conversation_data)
        
        log_app("info", "Created new conversation", conversation_id=conversation_id)
        
        return conversation_id
    
    def _load_conversation(self, conversation_id: str) -> Dict[str, Any]:
        """Load conversation dari file."""
        path = self._get_conversation_path(conversation_id)
        
        if path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        
        # Buat conversation baru jika tidak ada
        return {
            "id": conversation_id,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "messages": []
        }
    
    def _save_conversation(self, conversation_id: str, data: Dict[str, Any]):
        """Save conversation ke file."""
        data["updated_at"] = datetime.now().isoformat()
        
        path = self._get_conversation_path(conversation_id)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def get_conversation_history(self, conversation_id: str) -> List[Dict[str, str]]:
        """
        Get history messages dari conversation.
        
        Args:
            conversation_id: ID conversation
        
        Returns:
            List[Dict]: List messages dengan role dan content
        """
        data = self._load_conversation(conversation_id)
        return data.get("messages", [])
    
    def list_conversations(self) -> List[Dict[str, Any]]:
        """
        List semua conversations yang ada.
        
        Returns:
            List[Dict]: List metadata conversation
        """
        conversations = []
        
        for path in CONVERSATIONS_DIR.glob("*.json"):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Ambil preview dari message pertama
                messages = data.get("messages", [])
                preview = ""
                if messages:
                    first_user_msg = next(
                        (m for m in messages if m.get("role") == "user"),
                        None
                    )
                    if first_user_msg:
                        preview = first_user_msg.get("content", "")[:50]
                
                conversations.append({
                    "id": data.get("id"),
                    "created_at": data.get("created_at"),
                    "updated_at": data.get("updated_at"),
                    "message_count": len(messages),
                    "preview": preview
                })
            except Exception:
                continue
        
        # Sort by updated_at descending
        conversations.sort(
            key=lambda x: x.get("updated_at", ""),
            reverse=True
        )
        
        return conversations
    
    def chat(
        self,
        message: str,
        conversation_id: Optional[str] = None,
        use_rag: bool = True,
        include_history: bool = True,
        history_limit: int = 10
    ) -> Dict[str, Any]:
        """
        Proses chat message dan generate response.
        
        Method ini adalah main entry point untuk chat.
        Melakukan:
        1. Retrieve dokumen relevan (jika use_rag=True)
        2. Build context dengan history
        3. Generate response dengan GPT-5.1
        4. Save ke conversation history
        
        Args:
            message: Pesan dari user
            conversation_id: ID conversation (akan dibuat jika None)
            use_rag: Gunakan RAG retrieval
            include_history: Include conversation history
            history_limit: Batas jumlah history messages
        
        Returns:
            dict: Response data
                - answer: Jawaban dari AI
                - conversation_id: ID conversation
                - retrieved_documents: Dokumen yang di-retrieve
                - tokens_used: Token usage info
        
        Contoh:
            service = ChatService()
            
            response = service.chat(
                message="Bagaimana kondisi pasar hari ini?",
                conversation_id="my-conversation"
            )
            
            print(response["answer"])
            print(f"Tokens used: {response['tokens_used']}")
        """
        start_time = time.time()
        
        # Create atau get conversation
        if conversation_id is None:
            conversation_id = self.create_conversation()
        
        conversation_data = self._load_conversation(conversation_id)
        history = conversation_data.get("messages", [])
        
        # Step 1: Retrieve relevant documents
        retrieved_docs = []
        context = ""
        
        if use_rag:
            log_app("info", "Retrieving relevant documents", query=message[:100])
            
            try:
                retrieved_docs = self.retrieval_service.search(message)
                context = format_context_from_documents(retrieved_docs)
                
                log_app(
                    "info",
                    f"Retrieved {len(retrieved_docs)} documents",
                    document_count=len(retrieved_docs)
                )
            except Exception as e:
                log_app("warning", f"Retrieval failed: {e}, continuing without RAG")
                context = ""
                retrieved_docs = []
        
        # Step 2: Build messages
        messages = []
        
        # System message dengan RAG context
        if use_rag and context:
            # Gabungkan system prompt dengan context
            system_content = SYSTEM_PROMPT + "\n\n## Konteks Dokumen\n" + context
        else:
            system_content = SYSTEM_PROMPT
        
        messages.append(SystemMessage(content=system_content))
        
        # Add conversation history
        if include_history and history:
            # Limit history
            recent_history = history[-history_limit:]
            
            for msg in recent_history:
                role = msg.get("role", "")
                content = msg.get("content", "")
                
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))
        
        # Add current message
        messages.append(HumanMessage(content=message))
        
        # Step 3: Generate response
        log_app("info", "Calling LLM for response", model=self.model_name)
        
        try:
            response = self.llm.invoke(messages)
            answer = response.content
            
            # Extract token usage
            tokens_used = None
            if hasattr(response, 'response_metadata'):
                token_usage = response.response_metadata.get('token_usage', {})
                tokens_used = {
                    "prompt_tokens": token_usage.get('prompt_tokens', 0),
                    "completion_tokens": token_usage.get('completion_tokens', 0),
                    "total_tokens": token_usage.get('total_tokens', 0)
                }
            
            duration_ms = (time.time() - start_time) * 1000
            
            # Log API call
            log_api_call(
                model=self.model_name,
                messages=[{"role": "user", "content": message}],
                response=answer,
                tokens_used=tokens_used,
                duration_ms=duration_ms
            )
            
        except Exception as e:
            self.logger.log_error(e, context="LLM invoke")
            
            log_api_call(
                model=self.model_name,
                messages=[{"role": "user", "content": message}],
                error=str(e)
            )
            
            raise
        
        # Step 4: Save to history
        history.append({
            "role": "user",
            "content": message,
            "timestamp": datetime.now().isoformat()
        })
        
        history.append({
            "role": "assistant",
            "content": answer,
            "timestamp": datetime.now().isoformat(),
            "tokens_used": tokens_used
        })
        
        conversation_data["messages"] = history
        self._save_conversation(conversation_id, conversation_data)
        
        # Prepare response
        result = {
            "answer": answer,
            "conversation_id": conversation_id,
            "retrieved_documents": [
                {
                    "content": doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content,
                    "metadata": doc.metadata
                }
                for doc in retrieved_docs
            ],
            "tokens_used": tokens_used,
            "duration_ms": round(duration_ms, 2)
        }
        
        log_app(
            "info",
            "Chat completed",
            conversation_id=conversation_id,
            duration_ms=round(duration_ms, 2)
        )
        
        return result
    
    def delete_conversation(self, conversation_id: str) -> bool:
        """
        Hapus conversation.
        
        Args:
            conversation_id: ID conversation
        
        Returns:
            bool: True jika berhasil
        """
        path = self._get_conversation_path(conversation_id)
        
        if path.exists():
            path.unlink()
            log_app("info", "Deleted conversation", conversation_id=conversation_id)
            return True
        
        return False
