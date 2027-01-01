document.addEventListener("DOMContentLoaded", () => {
  const chatBox = document.getElementById("chat-box");
  const chatForm = document.getElementById("chat-form");
  const userInput = document.getElementById("user-input");
  const sendButton = document.getElementById("send-btn");
  const clearButton = document.getElementById("clear-chat");
  const typingIndicator = document.getElementById("typing-indicator");
  let isProcessing = false;

  function updateComposer() {
    userInput.style.height = "auto";
    userInput.style.height = `${Math.min(userInput.scrollHeight, 140)}px`;
    sendButton.disabled = isProcessing || !userInput.value.trim();
  }

  function scrollToLatest() {
    chatBox.scrollTo({ top: chatBox.scrollHeight, behavior: "smooth" });
  }

  function createCopyButton(messageText) {
    const actions = document.createElement("div");
    actions.className = "message-actions";

    const button = document.createElement("button");
    button.type = "button";
    button.className = "copy-button";
    button.setAttribute("aria-label", "Copy message");
    button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="8" y="8" width="12" height="13" rx="2"></rect><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h3"></path></svg><span>Copy</span>`;
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(messageText);
        button.querySelector("span").textContent = "Copied";
        window.setTimeout(() => {
          button.querySelector("span").textContent = "Copy";
        }, 1300);
      } catch (error) {
        console.error("Could not copy message:", error);
      }
    });

    actions.appendChild(button);
    return actions;
  }

  function addMessage(sender, text, sources = []) {
    if (!text) return;

    const message = document.createElement("article");
    message.className = `message ${sender}-message`;

    if (sender === "bot") {
      const heading = document.createElement("div");
      heading.className = "message-heading";
      heading.innerHTML = '<span class="assistant-mark" aria-hidden="true">G</span><span>GLITCH</span>';
      message.appendChild(heading);
    }

    const content = document.createElement("div");
    content.className = "message-content";
    content.textContent = text;
    message.appendChild(content);

    if (sender === "bot" && Array.isArray(sources) && sources.length) {
      const citationList = document.createElement("div");
      citationList.className = "citations";
      const citationTitle = document.createElement("span");
      citationTitle.className = "citations-title";
      citationTitle.textContent = "Sources";
      citationList.appendChild(citationTitle);

      for (const source of sources) {
        if (!source || typeof source.source !== "string") continue;
        const citation = document.createElement("span");
        citation.className = "citation-chip";
        citation.textContent = `[${source.id}] ${source.source}`;
        if (source.page !== undefined) citation.textContent += ` · page ${source.page}`;
        citationList.appendChild(citation);
      }
      if (citationList.children.length > 1) message.appendChild(citationList);
    }

    message.appendChild(createCopyButton(text));

    chatBox.appendChild(message);
    scrollToLatest();
  }

  function removeWelcomeMessage() {
    chatBox.querySelector(".welcome-message")?.remove();
  }

  function showTypingIndicator() {
    chatBox.appendChild(typingIndicator);
    typingIndicator.style.display = "flex";
    typingIndicator.setAttribute("aria-hidden", "false");
    scrollToLatest();
  }

  function hideTypingIndicator() {
    typingIndicator.style.display = "none";
    typingIndicator.setAttribute("aria-hidden", "true");
  }

  function setProcessing(processing) {
    isProcessing = processing;
    userInput.disabled = processing;
    updateComposer();
    if (!processing) userInput.focus();
  }

  async function sendMessage() {
    const message = userInput.value.trim();
    if (!message || isProcessing) return;

    removeWelcomeMessage();
    addMessage("user", message);
    userInput.value = "";
    userInput.style.height = "auto";
    setProcessing(true);
    showTypingIndicator();

    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 30000);

    try {
      const response = await fetch("/get_response", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify({ message }),
        signal: controller.signal,
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.response || "The request could not be completed.");
      }
      if (typeof data.response !== "string" || !data.response.trim()) {
        throw new Error("The assistant returned an empty response.");
      }
      hideTypingIndicator();
      addMessage("bot", data.response, data.sources);
    } catch (error) {
      hideTypingIndicator();
      const messageText =
        error.name === "AbortError"
          ? "Request timed out. Please try again."
          : error.message || "Sorry, I encountered an error processing your request.";
      addMessage("bot", messageText);
    } finally {
      window.clearTimeout(timeoutId);
      setProcessing(false);
    }
  }

  function clearChat() {
    if (isProcessing) return;
    if (chatBox.querySelector(".message") && !window.confirm("Clear the conversation?")) {
      return;
    }

    chatBox.innerHTML = `
      <div class="welcome-message">
        <span class="welcome-mark" aria-hidden="true">G</span>
        <h1>How can I help?</h1>
        <p>Ask a question and I’ll find an answer from the documents.</p>
      </div>
    `;
    chatBox.appendChild(typingIndicator);
    hideTypingIndicator();
    userInput.value = "";
    userInput.style.height = "auto";
    updateComposer();
    userInput.focus();
  }

  chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage();
  });

  userInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage();
    }
  });

  userInput.addEventListener("input", updateComposer);
  clearButton.addEventListener("click", clearChat);
  updateComposer();
});
