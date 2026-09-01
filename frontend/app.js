/* ════════════════════════════════════════════════════════════════════════════
   DocuMind — App Logic
   ════════════════════════════════════════════════════════════════════════════ */

function getApiBase() {
  const { protocol, hostname, port } = window.location;
  if (protocol !== 'file:' && (port === '8000' || (port === '' && (hostname === '127.0.0.1' || hostname === 'localhost')))) {
    return '';
  }
  return 'http://127.0.0.1:8000';
}

const API_BASE = getApiBase();

function getSessionId() {
  let id = localStorage.getItem('documind_session_id');
  if (!id) {
    try {
      id = (typeof crypto !== 'undefined' && crypto.randomUUID)
        ? crypto.randomUUID()
        : '10000000-1000-4000-8000-100000000000'.replace(/[018]/g, c =>
            (c ^ crypto.getRandomValues(new Uint8Array(1))[0] & 15 >> c / 4).toString(16)
          );
    } catch {
      id = 'session-' + Math.random().toString(36).substring(2, 15);
    }
    localStorage.setItem('documind_session_id', id);
  }
  return id;
}

// ── DOM Refs ──────────────────────────────────────────────────────────────────
const uploadZone     = document.getElementById('uploadZone');
const fileInput      = document.getElementById('fileInput');
const uploadProgress = document.getElementById('uploadProgress');
const progressFill   = document.getElementById('progressFill');
const progressLabel  = document.getElementById('progressLabel');
const docList        = document.getElementById('docList');
const noDocsMsg      = document.getElementById('noDocsMsg');
const clearBtn       = document.getElementById('clearBtn');
const chatWindow     = document.getElementById('chatWindow');
const welcomeScreen  = document.getElementById('welcomeScreen');
const chatInput      = document.getElementById('chatInput');
const sendBtn        = document.getElementById('sendBtn');
const statusDot      = document.getElementById('statusDot');
const statusText     = document.getElementById('statusText');
const chatTitle      = document.getElementById('chatTitle');
const sidebarToggle  = document.getElementById('sidebarToggle');
const sidebar        = document.getElementById('sidebar');
const toast          = document.getElementById('toast');

// ── State ─────────────────────────────────────────────────────────────────────
let isLoading = false;
let uploadedDocs = [];

// ════════════════════════════════════════════════════════════════════════════
// TOAST
// ════════════════════════════════════════════════════════════════════════════
let toastTimeout;
function showToast(msg, type = 'info', duration = 3500) {
  toast.textContent = msg;
  toast.className = `toast show toast--${type}`;
  clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => { toast.className = 'toast'; }, duration);
}

// ════════════════════════════════════════════════════════════════════════════
// STATUS BAR
// ════════════════════════════════════════════════════════════════════════════
function setStatus(state, text) {
  statusDot.className = `status-dot status-dot--${state}`;
  statusText.textContent = text;
}

// ════════════════════════════════════════════════════════════════════════════
// DOCUMENT LIST
// ════════════════════════════════════════════════════════════════════════════
function renderDocList(docs) {
  uploadedDocs = docs;

  if (docs.length === 0) {
    docList.innerHTML = '<li class="doc-list__empty" id="noDocsMsg">No documents yet</li>';
    chatTitle.textContent = 'New Conversation';
    return;
  }

  chatTitle.textContent = docs.length === 1 ? docs[0] : `${docs.length} Documents`;

  docList.innerHTML = docs.map((name, i) => `
    <li class="doc-item" style="animation-delay:${i * 60}ms">
      <div class="doc-item__icon">PDF</div>
      <span class="doc-item__name" title="${escapeHtml(name)}">${escapeHtml(name)}</span>
      <button class="doc-item__delete" onclick="deleteSingleDoc(event, '${escapeHtml(name)}')" title="Delete document" style="background:none;border:none;color:var(--text-muted, #8e8ea0);cursor:pointer;padding:4px;display:flex;align-items:center;border-radius:4px;">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="3 6 5 6 21 6"></polyline>
          <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
        </svg>
      </button>
    </li>
  `).join('');
}

async function fetchDocuments() {
  try {
    const res = await fetch(`${API_BASE}/documents`);
    const data = await res.json();
    renderDocList(data.documents || []);
  } catch {
    // Backend not ready yet
  }
}

async function deleteSingleDoc(e, filename) {
  e.stopPropagation();
  if (!confirm(`Delete '${filename}' and its indexed vectors?`)) return;
  try {
    const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(filename)}`, { method: 'DELETE' });
    if (res.ok) {
      showToast(`🗑️ ${filename} deleted.`, 'info');
      await fetchDocuments();
    } else {
      const data = await res.json();
      showToast(`❌ ${data.detail || 'Delete failed.'}`, 'error');
    }
  } catch {
    showToast('❌ Could not reach backend.', 'error');
  }
}

// ════════════════════════════════════════════════════════════════════════════
// FILE UPLOAD
// ════════════════════════════════════════════════════════════════════════════
async function uploadFile(file) {
  if (!file.name.toLowerCase().endsWith('.pdf')) {
    showToast('⚠️ Only PDF files are supported.', 'error');
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    showToast('⚠️ File exceeds the 20MB size limit.', 'error');
    return;
  }

  uploadProgress.hidden = false;
  progressFill.style.width = '30%';
  progressLabel.textContent = `Processing ${file.name}…`;
  setStatus('loading', 'Uploading…');

  const formData = new FormData();
  formData.append('file', file);

  try {
    progressFill.style.width = '60%';
    const res = await fetch(`${API_BASE}/upload`, { method: 'POST', body: formData });
    const data = await res.json();

    progressFill.style.width = '100%';

    if (res.ok) {
      progressLabel.textContent = `✅ ${data.message}`;
      showToast(`✅ ${file.name} uploaded — ${data.pages} pages indexed!`, 'success');
      await fetchDocuments();
      setStatus('ready', 'Ready');
    } else {
      progressLabel.textContent = `❌ ${data.detail}`;
      showToast(`❌ ${data.detail}`, 'error');
      setStatus('error', 'Error');
    }
  } catch (err) {
    progressLabel.textContent = '❌ Could not reach the backend. Is the server running?';
    showToast('❌ Cannot connect to backend.', 'error', 6000);
    setStatus('error', 'Offline');
  } finally {
    setTimeout(() => { uploadProgress.hidden = true; progressFill.style.width = '0%'; }, 2500);
  }
}

// Drag & Drop
uploadZone.addEventListener('dragover', (e) => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
uploadZone.addEventListener('drop', (e) => {
  e.preventDefault();
  uploadZone.classList.remove('drag-over');
  const files = Array.from(e.dataTransfer.files).filter(f => f.name.toLowerCase().endsWith('.pdf'));
  files.forEach(uploadFile);
});

// Click to upload
fileInput.addEventListener('change', () => {
  Array.from(fileInput.files).forEach(uploadFile);
  fileInput.value = '';
});
uploadZone.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') fileInput.click(); });

// ════════════════════════════════════════════════════════════════════════════
// CLEAR ALL
// ════════════════════════════════════════════════════════════════════════════
clearBtn.addEventListener('click', async () => {
  if (!confirm('Clear all documents and chat history?')) return;
  try {
    await fetch(`${API_BASE}/reset`, {
      method: 'DELETE',
      headers: { 'X-Session-ID': getSessionId() }
    });
    renderDocList([]);
    clearChat();
    showToast('🗑️ All documents and history cleared.', 'info');
    setStatus('ready', 'Ready');
  } catch {
    showToast('❌ Could not reach backend.', 'error');
  }
});

// ════════════════════════════════════════════════════════════════════════════
// CHAT
// ════════════════════════════════════════════════════════════════════════════
function clearChat() {
  chatWindow.innerHTML = '';
  chatWindow.appendChild(welcomeScreen);
  welcomeScreen.style.display = 'flex';
}

function hideWelcome() {
  if (welcomeScreen.style.display !== 'none') {
    welcomeScreen.style.display = 'none';
  }
}

function appendMessage(role, text, sources = []) {
  hideWelcome();

  const isUser = role === 'user';
  const msgEl = document.createElement('div');
  msgEl.className = `message message--${isUser ? 'user' : 'ai'}`;

  const initials = isUser ? 'You' : 'AI';
  const bubbleContent = escapeHtml(text).replace(/\n/g, '<br>');

  let sourcesHtml = '';
  if (sources.length > 0) {
    sourcesHtml = renderSourcesHtml(sources);
  }

  const copyBtn = !isUser ? `
    <div class="message__actions">
      <button class="btn-copy" onclick="copyText(this, ${JSON.stringify(text)})">
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
        </svg> Copy
      </button>
    </div>` : '';

  msgEl.innerHTML = `
    <div class="message__avatar">${initials}</div>
    <div class="message__content">
      <div class="message__bubble">${bubbleContent}</div>
      <div class="sources-container">${sourcesHtml}</div>
      ${copyBtn}
    </div>`;

  chatWindow.appendChild(msgEl);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return msgEl;
}

function renderSourcesHtml(sources) {
  if (!sources || sources.length === 0) return '';
  return `
    <div class="sources">
      <p class="sources__label">📎 Sources</p>
      ${sources.map(s => `
        <div class="source-card" title="${escapeHtml(s.snippet)}">
          <div class="source-card__header">
            <span class="source-card__badge">Page ${s.page}</span>
            <span class="source-card__name">${escapeHtml(s.file)}</span>
          </div>
          <p class="source-card__snippet">${escapeHtml(s.snippet)}</p>
        </div>
      `).join('')}
    </div>`;
}

function appendTypingIndicator() {
  hideWelcome();
  const el = document.createElement('div');
  el.className = 'message message--ai';
  el.id = 'typingIndicator';
  el.innerHTML = `
    <div class="message__avatar">AI</div>
    <div class="message__content">
      <div class="typing-indicator">
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
      </div>
    </div>`;
  chatWindow.appendChild(el);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

function removeTypingIndicator() {
  document.getElementById('typingIndicator')?.remove();
}

async function sendMessage(question) {
  if (!question.trim() || isLoading) return;

  isLoading = true;
  sendBtn.disabled = true;
  chatInput.value = '';
  autoResize();
  setStatus('loading', 'Thinking…');

  appendMessage('user', question);
  appendTypingIndicator();

  const sessionId = getSessionId();

  try {
    const res = await fetch(`${API_BASE}/chat/stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Session-ID': sessionId
      },
      body: JSON.stringify({ question }),
    });

    if (!res.ok || !res.body) {
      // Fallback to standard /chat JSON endpoint if stream fails
      return await sendMessageJsonFallback(question, sessionId);
    }

    removeTypingIndicator();

    // Setup streaming message bubble
    const msgEl = document.createElement('div');
    msgEl.className = 'message message--ai';
    msgEl.innerHTML = `
      <div class="message__avatar">AI</div>
      <div class="message__content">
        <div class="message__bubble"></div>
        <div class="sources-container"></div>
      </div>`;
    chatWindow.appendChild(msgEl);

    const bubbleEl = msgEl.querySelector('.message__bubble');
    const sourcesContainerEl = msgEl.querySelector('.sources-container');

    let fullText = '';
    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('data: ')) continue;
        const jsonStr = trimmed.replace(/^data:\s*/, '');
        try {
          const payload = JSON.parse(jsonStr);
          if (payload.type === 'token') {
            fullText += payload.text;
            bubbleEl.innerHTML = escapeHtml(fullText).replace(/\n/g, '<br>');
            chatWindow.scrollTop = chatWindow.scrollHeight;
          } else if (payload.type === 'sources') {
            sourcesContainerEl.innerHTML = renderSourcesHtml(payload.sources || []);
          } else if (payload.type === 'done') {
            break;
          }
        } catch {
          // Ignore malformed JSON chunks
        }
      }
    }

    setStatus('ready', 'Ready');
  } catch (err) {
    removeTypingIndicator();
    appendMessage('ai', '❌ Cannot reach the backend. Open http://127.0.0.1:8000 after starting the Python server.');
    setStatus('error', 'Offline');
  } finally {
    isLoading = false;
    sendBtn.disabled = false;
    chatInput.focus();
  }
}

async function sendMessageJsonFallback(question, sessionId) {
  try {
    const res = await fetch(`${API_BASE}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Session-ID': sessionId
      },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    removeTypingIndicator();
    if (res.ok) {
      appendMessage('ai', data.answer, data.sources || []);
      setStatus('ready', 'Ready');
    } else {
      appendMessage('ai', `⚠️ ${data.detail || 'Error'}`);
      setStatus('error', 'Error');
    }
  } catch {
    removeTypingIndicator();
    appendMessage('ai', '❌ Cannot reach the backend.');
    setStatus('error', 'Offline');
  }
}

// ── Input Handling ────────────────────────────────────────────────────────────
function autoResize() {
  chatInput.style.height = 'auto';
  chatInput.style.height = Math.min(chatInput.scrollHeight, 140) + 'px';
}

chatInput.addEventListener('input', () => {
  autoResize();
  sendBtn.disabled = !chatInput.value.trim() || isLoading;
});

chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage(chatInput.value.trim());
  }
});

sendBtn.addEventListener('click', () => sendMessage(chatInput.value.trim()));

// ── Quick Chips ───────────────────────────────────────────────────────────────
document.querySelectorAll('.chip').forEach(chip => {
  chip.addEventListener('click', () => {
    const q = chip.dataset.question;
    chatInput.value = q;
    autoResize();
    sendBtn.disabled = false;
    sendMessage(q);
  });
});

// ── Sidebar Toggle ────────────────────────────────────────────────────────────
sidebarToggle.addEventListener('click', () => sidebar.classList.toggle('open'));
chatWindow.addEventListener('click', () => { if (window.innerWidth <= 680) sidebar.classList.remove('open'); });

// ════════════════════════════════════════════════════════════════════════════
// UTILS
// ════════════════════════════════════════════════════════════════════════════
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function copyText(btn, text) {
  navigator.clipboard.writeText(text).then(() => {
    btn.textContent = '✓ Copied!';
    setTimeout(() => { btn.innerHTML = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg> Copy`; }, 2000);
  });
}

// ════════════════════════════════════════════════════════════════════════════
// INIT
// ════════════════════════════════════════════════════════════════════════════
async function checkBackend() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error('unhealthy');
    setStatus('ready', 'Ready');
    return true;
  } catch {
    setStatus('error', 'Offline');
    showToast('❌ Backend offline. Run start.ps1 or: python backend/main.py', 'error', 7000);
    return false;
  }
}

(async () => {
  const online = await checkBackend();
  if (online) await fetchDocuments();
  chatInput.focus();
})();
