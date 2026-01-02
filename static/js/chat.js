/**
 * ============================================
 * Simple RAG Chatbot - Frontend JavaScript
 * ============================================
 *
 * File ini menangani:
 * - API communication dengan backend
 * - Render messages ke UI
 * - Conversation management
 * - Event handling
 *
 * PENJELASAN UNTUK PEMBELAJARAN:
 * ==============================
 * JavaScript ini mengatur semua interaksi user:
 * 1. Kirim pesan ke backend API
 * 2. Terima response dan tampilkan
 * 3. Kelola conversation history
 * 4. Handle UI states (loading, error, dll)
 *
 * ============================================
 */

// ============================================
// API Base URL
// ============================================
const API_BASE = ""; // Kosong karena relative path

// ============================================
// State Management
// ============================================
let currentConversationId = null;
let isLoading = false;

// ============================================
// DOM Elements
// ============================================
const elements = {
  messageInput: document.getElementById("message-input"),
  sendButton: document.getElementById("btn-send"),
  chatMessages: document.getElementById("chat-messages"),
  welcomeMessage: document.getElementById("welcome-message"),
  typingIndicator: document.getElementById("typing-indicator"),
  conversationList: document.getElementById("conversation-list"),
  newChatButton: document.getElementById("btn-new-chat"),
  sidebar: document.getElementById("sidebar"),
  sidebarToggle: document.getElementById("sidebar-toggle"),
  toastContainer: document.getElementById("toast-container"),
};

// ============================================
// API Functions
// ============================================

/**
 * Kirim pesan ke API dan dapat response.
 *
 * @param {string} message - Pesan dari user
 * @param {string|null} conversationId - ID conversation (optional)
 * @returns {Promise<object>} Response data
 */
async function sendMessage(message, conversationId = null) {
  const response = await fetch(`${API_BASE}/api/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      message: message,
      conversation_id: conversationId,
    }),
  });

  const data = await response.json();

  if (!data.success) {
    throw new Error(data.error || "Failed to send message");
  }

  return data.data;
}

/**
 * Ambil list semua conversations.
 */
async function fetchConversations() {
  try {
    const response = await fetch(`${API_BASE}/api/conversations`);
    const data = await response.json();

    if (data.success) {
      return data.data;
    }
    return [];
  } catch (error) {
    console.error("Failed to fetch conversations:", error);
    return [];
  }
}

/**
 * Buat conversation baru.
 */
async function createNewConversation() {
  try {
    const response = await fetch(`${API_BASE}/api/conversations/new`, {
      method: "POST",
    });
    const data = await response.json();

    if (data.success) {
      return data.data.conversation_id;
    }
    return null;
  } catch (error) {
    console.error("Failed to create conversation:", error);
    return null;
  }
}

/**
 * Ambil history messages dari conversation.
 */
async function fetchConversationHistory(conversationId) {
  try {
    const response = await fetch(
      `${API_BASE}/api/conversations/${conversationId}`
    );
    const data = await response.json();

    if (data.success) {
      return data.data.messages;
    }
    return [];
  } catch (error) {
    console.error("Failed to fetch history:", error);
    return [];
  }
}

/**
 * Hapus conversation.
 */
async function deleteConversation(conversationId) {
  try {
    const response = await fetch(
      `${API_BASE}/api/conversations/${conversationId}`,
      {
        method: "DELETE",
      }
    );
    const data = await response.json();
    return data.success;
  } catch (error) {
    console.error("Failed to delete conversation:", error);
    return false;
  }
}

// ============================================
// UI Functions
// ============================================

/**
 * Render satu message ke chat area.
 *
 * @param {string} content - Isi pesan
 * @param {string} role - 'user' atau 'assistant'
 */
function renderMessage(content, role) {
  // Hide welcome message jika ada message
  if (elements.welcomeMessage) {
    elements.welcomeMessage.style.display = "none";
  }

  const messageDiv = document.createElement("div");
  messageDiv.className = `message ${role === "user" ? "user" : "ai"}`;

  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.textContent = role === "user" ? "👤" : "🤖";

  const contentDiv = document.createElement("div");
  contentDiv.className = "message-content";

  // Simple markdown-like formatting untuk AI response
  if (role === "assistant") {
    contentDiv.innerHTML = formatAIResponse(content);
  } else {
    contentDiv.textContent = content;
  }

  messageDiv.appendChild(avatar);
  messageDiv.appendChild(contentDiv);

  elements.chatMessages.appendChild(messageDiv);

  // Scroll to bottom
  scrollToBottom();
}

/**
 * Format AI response dengan simple markdown.
 */
function formatAIResponse(text) {
  // Escape HTML
  let formatted = text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

  // Bold: **text** or __text__
  formatted = formatted.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
  formatted = formatted.replace(/__(.*?)__/g, "<strong>$1</strong>");

  // Italic: *text* or _text_
  formatted = formatted.replace(/\*(.*?)\*/g, "<em>$1</em>");
  formatted = formatted.replace(/_(.*?)_/g, "<em>$1</em>");

  // Code: `code`
  formatted = formatted.replace(/`(.*?)`/g, "<code>$1</code>");

  // Line breaks
  formatted = formatted.replace(/\n/g, "<br>");

  // Lists: - item or * item
  formatted = formatted.replace(/<br>[-*]\s(.+?)(?=<br>|$)/g, "<br>• $1");

  // Wrap in paragraph if no formatting
  if (!formatted.includes("<br>")) {
    formatted = `<p>${formatted}</p>`;
  }

  return formatted;
}

/**
 * Scroll chat ke bawah.
 */
function scrollToBottom() {
  elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
}

/**
 * Show/hide typing indicator.
 */
function setTypingIndicator(show) {
  elements.typingIndicator.style.display = show ? "flex" : "none";
  if (show) {
    scrollToBottom();
  }
}

/**
 * Set loading state.
 */
function setLoading(loading) {
  isLoading = loading;
  elements.sendButton.disabled = loading;
  elements.messageInput.disabled = loading;
  setTypingIndicator(loading);
}

/**
 * Show toast notification.
 */
function showToast(message, type = "info") {
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = message;

  elements.toastContainer.appendChild(toast);

  // Auto remove after 5 seconds
  setTimeout(() => {
    toast.style.animation = "slideIn 0.3s ease reverse";
    setTimeout(() => toast.remove(), 300);
  }, 5000);
}

/**
 * Render conversation list di sidebar.
 */
function renderConversationList(conversations) {
  if (!conversations || conversations.length === 0) {
    elements.conversationList.innerHTML = `
            <div class="loading-text">
                Belum ada conversation.<br>
                Klik "New Chat" untuk mulai.
            </div>
        `;
    return;
  }

  elements.conversationList.innerHTML = "";

  conversations.forEach((conv) => {
    const item = document.createElement("div");
    item.className = "conversation-item";
    if (conv.id === currentConversationId) {
      item.classList.add("active");
    }

    const preview = document.createElement("span");
    preview.className = "conversation-preview";
    preview.textContent = conv.preview || "New conversation";

    const deleteBtn = document.createElement("button");
    deleteBtn.className = "conversation-delete";
    deleteBtn.textContent = "×";
    deleteBtn.onclick = async (e) => {
      e.stopPropagation();
      if (confirm("Hapus conversation ini?")) {
        const success = await deleteConversation(conv.id);
        if (success) {
          if (conv.id === currentConversationId) {
            startNewChat();
          }
          loadConversations();
        }
      }
    };

    item.appendChild(preview);
    item.appendChild(deleteBtn);

    item.onclick = () => loadConversation(conv.id);

    elements.conversationList.appendChild(item);
  });
}

/**
 * Clear chat messages.
 */
function clearChat() {
  // Remove all messages except welcome
  const messages = elements.chatMessages.querySelectorAll(".message");
  messages.forEach((msg) => msg.remove());

  // Show welcome message
  if (elements.welcomeMessage) {
    elements.welcomeMessage.style.display = "block";
  }
}

// ============================================
// Main Functions
// ============================================

/**
 * Handle send message.
 */
async function handleSendMessage() {
  const message = elements.messageInput.value.trim();

  if (!message || isLoading) return;

  // Clear input
  elements.messageInput.value = "";
  elements.messageInput.style.height = "auto";

  // Render user message
  renderMessage(message, "user");

  // Set loading
  setLoading(true);

  try {
    // Send to API
    const response = await sendMessage(message, currentConversationId);

    // Update conversation ID if new
    if (!currentConversationId) {
      currentConversationId = response.conversation_id;
      loadConversations();
    }

    // Render AI response
    renderMessage(response.answer, "assistant");

    // Refresh conversation list untuk update preview
    loadConversations();
  } catch (error) {
    console.error("Error:", error);
    showToast(error.message || "Failed to send message", "error");

    // Render error message
    renderMessage("Maaf, terjadi kesalahan. Silakan coba lagi.", "assistant");
  } finally {
    setLoading(false);
  }
}

/**
 * Load conversation list.
 */
async function loadConversations() {
  const conversations = await fetchConversations();
  renderConversationList(conversations);
}

/**
 * Load specific conversation.
 */
async function loadConversation(conversationId) {
  currentConversationId = conversationId;

  // Clear current chat
  clearChat();

  // Fetch history
  const messages = await fetchConversationHistory(conversationId);

  // Render messages
  messages.forEach((msg) => {
    renderMessage(msg.content, msg.role === "user" ? "user" : "assistant");
  });

  // Update sidebar
  loadConversations();
}

/**
 * Start new chat.
 */
function startNewChat() {
  currentConversationId = null;
  clearChat();
  loadConversations();
}

/**
 * Handle example question click.
 */
function askExample(button) {
  const question = button.textContent;
  elements.messageInput.value = question;
  handleSendMessage();
}

// Make askExample available globally
window.askExample = askExample;

// ============================================
// Event Listeners
// ============================================

// Send button click
elements.sendButton.addEventListener("click", handleSendMessage);

// Enter key to send (Shift+Enter for new line)
elements.messageInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    handleSendMessage();
  }
});

// Auto-resize textarea
elements.messageInput.addEventListener("input", () => {
  elements.messageInput.style.height = "auto";
  elements.messageInput.style.height = `${elements.messageInput.scrollHeight}px`;
});

// New chat button
elements.newChatButton.addEventListener("click", startNewChat);

// Sidebar toggle (mobile)
elements.sidebarToggle.addEventListener("click", () => {
  elements.sidebar.classList.toggle("open");
});

// Close sidebar when clicking outside (mobile)
document.addEventListener("click", (e) => {
  if (window.innerWidth <= 768) {
    if (
      !elements.sidebar.contains(e.target) &&
      !elements.sidebarToggle.contains(e.target)
    ) {
      elements.sidebar.classList.remove("open");
    }
  }
});

// ============================================
// Initialize
// ============================================
document.addEventListener("DOMContentLoaded", () => {
  console.log("🚀 Simple RAG Chatbot initialized");
  loadConversations();
});
