/**
 * Conversations Module
 * Manages conversation list loading, creation, selection, and sidebar state.
 */

import { api } from "./api.js";
import { ui } from "./ui.js";

class ConversationsService {
  constructor() {
    this.conversations = [];
    this.activeId = null;
    this.onSelectCallback = null;
  }

  /**
   * Register a callback triggered when an active conversation is selected.
   */
  onSelect(callback) {
    this.onSelectCallback = callback;
  }

  /**
   * Fetch all conversations for the authenticated caller.
   */
  async loadConversations() {
    try {
      const list = await api.get("/conversations");
      this.conversations = Array.isArray(list) ? list : [];
      return this.conversations;
    } catch (err) {
      ui.showToast(`Failed to load conversations: ${err.message}`, "error");
      this.conversations = [];
      return [];
    }
  }

  /**
   * Create a new conversation thread via POST /conversations.
   */
  async createConversation(title = "New Chat") {
    const payload = { title: title.trim() || "New Chat" };
    try {
      const conv = await api.post("/conversations", payload);
      this.conversations.unshift(conv);
      await this.selectConversation(conv.id);
      return conv;
    } catch (err) {
      ui.showToast(`Failed to create conversation: ${err.message}`, "error");
      throw err;
    }
  }

  /**
   * Delete a conversation thread via DELETE /conversations/{id}.
   */
  async deleteConversation(conversationId) {
    try {
      await api.delete(`/conversations/${conversationId}`);
      const wasActive = this.activeId === conversationId;
      this.conversations = this.conversations.filter((c) => c.id !== conversationId);

      if (wasActive) {
        if (this.conversations.length > 0) {
          await this.selectConversation(this.conversations[0].id);
        } else {
          this.activeId = null;
          this.render();
          if (this.onSelectCallback) {
            await this.onSelectCallback(null);
          }
        }
      } else {
        this.render();
      }

      ui.showToast("Chat deleted.", "success", 2000);
    } catch (err) {
      ui.showToast(`Failed to delete chat: ${err.message}`, "error");
      throw err;
    }
  }

  /**
   * Update a conversation's title locally and refresh sidebar/header.
   */
  updateTitle(conversationId, newTitle) {
    const cleanTitle = (newTitle || "").trim();
    if (!cleanTitle) return;

    const conv = this.conversations.find((c) => c.id === conversationId);
    if (conv) {
      conv.title = cleanTitle;
      this.render();
    }

    if (this.activeId === conversationId) {
      const titleEl = document.getElementById("chat-conversation-title");
      if (titleEl) {
        titleEl.textContent = cleanTitle;
      }
    }
  }

  /**
   * Select a conversation by ID, update state, and trigger listener.
   */
  async selectConversation(conversationId) {
    this.activeId = conversationId;
    this.render();

    // Close mobile sidebar on selection
    ui.toggleSidebar(false);

    if (this.onSelectCallback) {
      const activeConv = this.getActiveConversation();
      await this.onSelectCallback(activeConv);
    }
  }

  /**
   * Get active conversation model.
   */
  getActiveConversation() {
    return this.conversations.find((c) => c.id === this.activeId) || null;
  }

  /**
   * Render conversation list in DOM container.
   */
  render(containerId = "conversation-list") {
    const container = document.getElementById(containerId);
    if (!container) return;

    container.innerHTML = "";

    if (this.conversations.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.style.padding = "var(--space-6) var(--space-2)";

      const heading = document.createElement("h3");
      heading.textContent = "No conversations";
      heading.style.fontSize = "0.95rem";

      const desc = document.createElement("p");
      desc.textContent = "Start a new conversation to begin.";
      desc.style.fontSize = "0.8rem";

      empty.appendChild(heading);
      empty.appendChild(desc);
      container.appendChild(empty);
      return;
    }

    this.conversations.forEach((conv) => {
      const item = document.createElement("div");
      item.className = `conversation-item ${conv.id === this.activeId ? "active" : ""}`;
      item.setAttribute("data-id", conv.id);

      const selectBtn = document.createElement("button");
      selectBtn.type = "button";
      selectBtn.className = "conversation-select-btn";

      const displayTitle = conv.title || "Untitled Chat";
      const titleSpan = document.createElement("span");
      titleSpan.className = "conversation-title-text";
      titleSpan.textContent = displayTitle;
      titleSpan.title = displayTitle;

      const dateSpan = document.createElement("span");
      dateSpan.className = "conversation-meta-date";
      dateSpan.textContent = ui.formatDate(conv.created_at);

      selectBtn.appendChild(titleSpan);
      selectBtn.appendChild(dateSpan);

      selectBtn.addEventListener("click", () => {
        if (this.activeId !== conv.id) {
          this.selectConversation(conv.id);
        }
      });

      const deleteBtn = document.createElement("button");
      deleteBtn.type = "button";
      deleteBtn.className = "conversation-delete-btn";
      deleteBtn.title = "Delete chat";
      deleteBtn.setAttribute("aria-label", `Delete chat: ${displayTitle}`);
      deleteBtn.innerHTML = `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg>`;

      deleteBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        if (!confirm(`Delete "${displayTitle}"?`)) return;
        deleteBtn.disabled = true;
        try {
          await this.deleteConversation(conv.id);
        } catch {
          deleteBtn.disabled = false;
        }
      });

      item.appendChild(selectBtn);
      item.appendChild(deleteBtn);

      container.appendChild(item);
    });
  }
}

export const conversations = new ConversationsService();
