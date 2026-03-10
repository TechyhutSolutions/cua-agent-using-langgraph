const messagesEl = document.getElementById("messages");
const chatForm = document.getElementById("chatForm");
const promptEl = document.getElementById("prompt");
const sendBtn = document.getElementById("sendBtn");
const clearBtn = document.getElementById("clearBtn");
const threadIdEl = document.getElementById("threadId");

function addMessage(role, text) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function setSending(isSending) {
  sendBtn.disabled = isSending;
  promptEl.disabled = isSending;
  threadIdEl.disabled = isSending;
  sendBtn.textContent = isSending ? "Thinking..." : "Send";
}

function getThreadId() {
  const raw = threadIdEl.value.trim();
  if (!raw) return "web-thread";
  return raw;
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const message = promptEl.value.trim();
  if (!message) return;

  addMessage("user", message);
  promptEl.value = "";
  setSending(true);

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        thread_id: getThreadId(),
      }),
    });

    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const errorText = data.error || `Request failed (${response.status})`;
      addMessage("system", errorText);
      return;
    }

    addMessage("agent", String(data.reply || ""));
  } catch (error) {
    addMessage("system", `Network error: ${error}`);
  } finally {
    setSending(false);
    promptEl.focus();
  }
});

clearBtn.addEventListener("click", () => {
  messagesEl.innerHTML = "";
  addMessage(
    "system",
    "Chat cleared in the browser. Keep the same thread id if you want agent memory, or change it to start fresh."
  );
});

addMessage(
  "system",
  "CUA web chatbot is ready. Enter a prompt and press Send."
);
