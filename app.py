"""
============================================
Simple RAG Application - Flask Server
============================================
File ini adalah entry point untuk aplikasi Flask
yang menyediakan API endpoints dan serve frontend.

CARA MENJALANKAN:
=================
1. Pastikan dependencies terinstall:
   pip install -r requirements.txt

2. Pastikan dokumen sudah di-embed:
   python scripts/embed_documents.py

3. Jalankan server:
   python app.py

4. Buka browser: http://127.0.0.1:5000

API ENDPOINTS:
==============
- GET /                      : Serve frontend chat interface
- POST /api/chat             : Kirim pesan dan dapat response
- GET /api/conversations     : List semua conversations
- POST /api/conversations/new: Buat conversation baru
- GET /api/conversations/<id>: Get conversation history
- DELETE /api/conversations/<id>: Hapus conversation
============================================
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from config import settings
from logger import log_app, get_logger


# Inisialisasi Flask app
app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)

# Enable CORS untuk development
CORS(app)

# Lazy initialization untuk services
# ChatService hanya dibuat saat pertama kali dibutuhkan
_chat_service = None
logger = get_logger()


def get_chat_service():
    """Get atau create ChatService (lazy initialization)."""
    global _chat_service
    if _chat_service is None:
        from services import ChatService
        log_app("info", "Creating ChatService...")
        _chat_service = ChatService()
    return _chat_service


# ============================================
# ROUTES - Frontend
# ============================================

@app.route("/")
def index():
    """
    Serve halaman chat interface.
    
    Render template HTML yang berisi UI chat.
    """
    log_app("info", "Serving chat interface")
    return render_template("index.html")


# ============================================
# ROUTES - API Endpoints
# ============================================

@app.route("/api/chat", methods=["POST"])
def chat():
    """
    API endpoint untuk chat dengan RAG.
    
    Request body:
    {
        "message": "Pertanyaan user",
        "conversation_id": "optional-conversation-id"
    }
    
    Response:
    {
        "success": true,
        "data": {
            "answer": "Jawaban AI",
            "conversation_id": "...",
            "retrieved_documents": [...],
            "tokens_used": {...}
        }
    }
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                "success": False,
                "error": "Request body is required"
            }), 400
        
        message = data.get("message", "").strip()
        conversation_id = data.get("conversation_id")
        
        if not message:
            return jsonify({
                "success": False,
                "error": "Message is required"
            }), 400
        
        log_app(
            "info",
            "Chat request received",
            message_preview=message[:50],
            conversation_id=conversation_id
        )
        
        # Get chat service (lazy initialization)
        chat_service = get_chat_service()
        
        # Process chat
        result = chat_service.chat(
            message=message,
            conversation_id=conversation_id,
            use_rag=True,
            include_history=True
        )
        
        return jsonify({
            "success": True,
            "data": result
        })
        
    except Exception as e:
        logger.log_error(e, context="Chat API")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/api/conversations", methods=["GET"])
def list_conversations():
    """
    API endpoint untuk list semua conversations.
    
    Response:
    {
        "success": true,
        "data": [
            {
                "id": "...",
                "created_at": "...",
                "updated_at": "...",
                "message_count": 5,
                "preview": "..."
            }
        ]
    }
    """
    try:
        chat_service = get_chat_service()
        conversations = chat_service.list_conversations()
        
        return jsonify({
            "success": True,
            "data": conversations
        })
        
    except Exception as e:
        logger.log_error(e, context="List conversations API")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/api/conversations/new", methods=["POST"])
def create_conversation():
    """
    API endpoint untuk membuat conversation baru.
    
    Response:
    {
        "success": true,
        "data": {
            "conversation_id": "new-uuid"
        }
    }
    """
    try:
        chat_service = get_chat_service()
        conversation_id = chat_service.create_conversation()
        
        log_app("info", "New conversation created", conversation_id=conversation_id)
        
        return jsonify({
            "success": True,
            "data": {
                "conversation_id": conversation_id
            }
        })
        
    except Exception as e:
        logger.log_error(e, context="Create conversation API")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/api/conversations/<conversation_id>", methods=["GET"])
def get_conversation(conversation_id: str):
    """
    API endpoint untuk get conversation history.
    
    Response:
    {
        "success": true,
        "data": {
            "conversation_id": "...",
            "messages": [...]
        }
    }
    """
    try:
        chat_service = get_chat_service()
        messages = chat_service.get_conversation_history(conversation_id)
        
        return jsonify({
            "success": True,
            "data": {
                "conversation_id": conversation_id,
                "messages": messages
            }
        })
        
    except Exception as e:
        logger.log_error(e, context="Get conversation API")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/api/conversations/<conversation_id>", methods=["DELETE"])
def delete_conversation(conversation_id: str):
    """
    API endpoint untuk hapus conversation.
    
    Response:
    {
        "success": true
    }
    """
    try:
        chat_service = get_chat_service()
        success = chat_service.delete_conversation(conversation_id)
        
        if success:
            log_app("info", "Conversation deleted", conversation_id=conversation_id)
            return jsonify({"success": True})
        else:
            return jsonify({
                "success": False,
                "error": "Conversation not found"
            }), 404
        
    except Exception as e:
        logger.log_error(e, context="Delete conversation API")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "model": settings.openai_chat_model,
        "namespace": settings.pinecone_namespace
    })


# ============================================
# MAIN - Run Server
# ============================================

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 SIMPLE RAG CHATBOT - Starting Server")
    print("=" * 60)
    print(f"\n📊 Configuration:")
    print(f"   Chat Model: {settings.openai_chat_model}")
    print(f"   Embedding Model: {settings.openai_embedding_model}")
    print(f"   Pinecone Index: {settings.pinecone_index_name}")
    print(f"   Namespace: {settings.pinecone_namespace}")
    print(f"\n🌐 Server URL: http://127.0.0.1:{settings.flask_port}")
    print(f"📝 Debug Mode: {settings.flask_debug}")
    print("\n" + "=" * 60)
    print("💬 Buka browser dan mulai chat!")
    print("   (Pinecone akan terhubung saat pertama kali chat)")
    print("=" * 60 + "\n")
    
    log_app("info", "Flask server starting", port=settings.flask_port)
    
    app.run(
        host="0.0.0.0",
        port=settings.flask_port,
        debug=settings.flask_debug
    )
