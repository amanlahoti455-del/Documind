/* ════════════════════════════════════════════════════════════════════════════
   DocuMind — Client Application Logic
   ════════════════════════════════════════════════════════════════════════════ */

function getApiBase() {
  const { protocol, port } = window.location;
  // Fall back to local backend only when opened via file:// or a standalone frontend dev server
  if (protocol === 'file:' || port === '5500' || port === '3000' || port === '5173') {
    return 'http://127.0.0.1:8000';
  }
  return '';
}

const API_BASE = getApiBase();

function getSessionId() {
  let id = localStorage.getItem('documind_session_id');
  if (!id) {
    try {
      id =
        typeof crypto !== 'undefined' && crypto.randomUUID
          ? crypto.randomUUID()
          : '10000000-1000-4000-8000-100000000000'.replace(/[018]/g, (c) =>
              (c ^ (crypto.getRandomValues(new Uint8Array(1))[0] & (15 >> (c / 4)))).toString(16)
            );
    } catch {
      id = 'session-' + Math.random().toString(36).substring(2, 15);
    }
    localStorage.setItem('documind_session_id', id);
  }
  return id;
}

// ── DOM References ────────────────────────────────────────────────────────────
const uploadZone      = document.getElementById('uploadZone');
const fileInput       = document.getElementById('fileInput');
const uploadProgress  = document.getElementById('uploadProgress');
const progressFill    = document.getElementById('progressFill');
const progressLabel   = document.getElementById('progressLabel');
const docList         = document.getElementById('docList');
const docCount        = document.getElementById('docCount');
const clearBtn        = document.getElementById('clearBtn');
const newChatBtn      = document.getElementById('newChatBtn');
const themeToggle     = document.getElementById('themeToggle');
const chatWindow      = document.getElementById('chatWindow');
const welcomeScreen   = document.getElementById('welcomeScreen');
const chatInput       = document.getElementById('chatInput');
const sendBtn         = document.getElementById('sendBtn');
const statusDot       = document.getElementById('statusDot');
const statusText      = document.getElementById('statusText');
const chatTitle       = document.getElementById('chatTitle');
const sidebarToggle   = document.getElementById('sidebarToggle');
const sidebar         = document.getElementById('sidebar');
const sidebarBackdrop = document.getElementById('sidebarBackdrop');
const toast           = document.getElementById('toast');

// ── State ─────────────────────────────────────────────────────────────────────
let isLoading = false;
let uploadedDocs = [];
const messageRawText = new WeakMap();

// ════════════════════════════════════════════════════════════════════════════
// THEME
// ════════════════════════════════════════════════════════════════════════════
function initTheme() {
  const saved = localStorage.getItem('documind_theme');
  const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  const theme = saved || (prefersDark ? 'dark' : 'light');
  document.documentElement.setAttribute('data-theme', theme);
}

themeToggle.addEventListener('click', () => {
  const current = document.documentElement.getAttribute('data-theme') || 'light';
  const next = current === 'light' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', next);
  localStorage.setItem('documind_theme', next);
});

initTheme();

// ════════════════════════════════════════════════════════════════════════════
// TOAST & STATUS
// ════════════════════════════════════════════════════════════════════════════
let toastTimeout;
function showToast(msg, type = 'info', duration = 3500) {
  toast.textContent = msg;
  toast.className = `toast show toast--${type}`;
  clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => {
    toast.className = 'toast';
  }, duration);
}

function setStatus(state, text) {
  statusDot.className = `status-dot status-dot--${state}`;
  statusText.textContent = text;
}

// ════════════════════════════════════════════════════════════════════════════
// SAFE MARKDOWN RENDERER
// ════════════════════════════════════════════════════════════════════════════
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatInlineMarkdown(escapedLine) {
  return escapedLine
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
}

function renderMarkdown(rawText) {
  if (!rawText) return '';

  const codeBlocks = [];
  const withPlaceholders = String(rawText).replace(/```[\w-]*\n?([\s\S]*?)```/g, (_, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code>${escapeHtml(code.replace(/\n$/, ''))}</code></pre>`);
    return `\n@@CODEBLOCK_${idx}@@\n`;
  });

  const lines = withPlaceholders.split(/\r?\n/);
  const html = [];
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) {
      html.push('</ul>');
      inUl = false;
    }
    if (inOl) {
      html.push('</ol>');
      inOl = false;
    }
  };

  for (const line of lines) {
    const trimmed = line.trim();

    if (/^@@CODEBLOCK_\d+@@$/.test(trimmed)) {
      closeLists();
      html.push(trimmed);
      continue;
    }

    if (!trimmed) {
      closeLists();
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      closeLists();
      const level = headingMatch[1].length;
      html.push(`<h${level}>${formatInlineMarkdown(escapeHtml(headingMatch[2]))}</h${level}>`);
      continue;
    }

    const quoteMatch = trimmed.match(/^>\s?(.*)$/);
    if (quoteMatch) {
      closeLists();
      html.push(`<blockquote>${formatInlineMarkdown(escapeHtml(quoteMatch[1]))}</blockquote>`);
      continue;
    }

    const ulMatch = trimmed.match(/^[-*]\s+(.+)$/);
    if (ulMatch) {
      if (inOl) {
        html.push('</ol>');
        inOl = false;
      }
      if (!inUl) {
        html.push('<ul>');
        inUl = true;
      }
      html.push(`<li>${formatInlineMarkdown(escapeHtml(ulMatch[1]))}</li>`);
      continue;
    }

    const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
    if (olMatch) {
      if (inUl) {
        html.push('</ul>');
        inUl = false;
      }
      if (!inOl) {
        html.push('<ol>');
        inOl = true;
      }
      html.push(`<li>${formatInlineMarkdown(escapeHtml(olMatch[1]))}</li>`);
      continue;
    }

    closeLists();
    html.push(`<p>${formatInlineMarkdown(escapeHtml(trimmed))}</p>`);
  }

  closeLists();

  return html.join('\n').replace(/@@CODEBLOCK_(\d+)@@/g, (_, idx) => codeBlocks[Number(idx)] || '');
}

// ════════════════════════════════════════════════════════════════════════════
// DOCUMENT LIBRARY
// ════════════════════════════════════════════════════════════════════════════
function renderDocList(docs) {
  uploadedDocs = docs;
  docCount.textContent = String(docs.length);

  if (docs.length === 0) {
    docList.innerHTML = '<li class="doc-list__empty" id="noDocsMsg">No documents indexed yet.</li>';
    chatTitle.textContent = 'No documents indexed';
    return;
  }

  chatTitle.textContent =
    docs.length === 1 ? docs[0] : `${docs.length} indexed documents`;

  docList.innerHTML = docs
    .map(
      (name) => `
      <li class="doc-item">
        <span class="doc-item__badge">PDF</span>
        <span class="doc-item__name" title="${escapeHtml(name)}">${escapeHtml(name)}</span>
        <button
          class="doc-item__delete"
          type="button"
          data-filename="${escapeHtml(name)}"
          title="Delete ${escapeHtml(name)}"
          aria-label="Delete ${escapeHtml(name)}"
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <line x1="18" y1="6" x2="6" y2="18" />
            <line x1="6" y1="6" x2="18" y2="18" />
          </svg>
        </button>
      </li>`
    )
    .join('');
}

async function fetchDocuments() {
  try {
    const res = await fetch(`${API_BASE}/documents`);
    if (!res.ok) return;
    const data = await res.json();
    renderDocList(data.documents || []);
  } catch {
    // Backend unavailable
  }
}

async function deleteSingleDoc(filename) {
  if (!confirm(`Remove "${filename}" and its indexed vectors?`)) return;
  try {
    const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(filename)}`, {
      method: 'DELETE',
    });
    if (res.ok) {
      showToast(`Removed ${filename}`, 'info');
      await fetchDocuments();
    } else {
      const data = await res.json().catch(() => ({}));
      showToast(data.detail || 'Delete failed.', 'error');
    }
  } catch {
    showToast('Could not reach backend.', 'error');
  }
}

docList.addEventListener('click', (e) => {
  const btn = e.target.closest('.doc-item__delete');
  if (!btn) return;
  e.stopPropagation();
  const filename = btn.dataset.filename;
  if (filename) deleteSingleDoc(filename);
});

// ════════════════════════════════════════════════════════════════════════════
// FILE UPLOAD
// ════════════════════════════════════════════════════════════════════════════
async function uploadFile(file) {
  if (!file.name.toLowerCase().endsWith('.pdf')) {
    showToast(`Unsupported file "${file.name}". Only PDFs are supported.`, 'error');
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    showToast(`"${file.name}" exceeds the 20 MB limit.`, 'error');
    return;
  }

  uploadProgress.hidden = false;
  progressFill.style.width = '30%';
  progressLabel.textContent = `Indexing ${file.name}…`;
  setStatus('loading', 'Indexing…');

  const formData = new FormData();
  formData.append('file', file);

  try {
    progressFill.style.width = '65%';
    const res = await fetch(`${API_BASE}/upload`, { method: 'POST', body: formData });
    const data = await res.json().catch(() => ({}));
    progressFill.style.width = '100%';

    if (res.ok) {
      progressLabel.textContent = `Indexed ${data.pages} pages (${data.chunks} chunks)`;
      showToast(`${file.name} indexed (${data.pages} pages)`, 'success');
      await fetchDocuments();
      setStatus('ready', 'Ready');
    } else {
      progressLabel.textContent = data.detail || 'Upload failed.';
      showToast(data.detail || 'Upload failed.', 'error');
      setStatus('error', 'Error');
    }
  } catch {
    progressLabel.textContent = 'Backend unreachable. Is the server running?';
    showToast('Cannot connect to backend.', 'error', 5000);
    setStatus('error', 'Offline');
  } finally {
    setTimeout(() => {
      uploadProgress.hidden = true;
      progressFill.style.width = '0%';
    }, 2400);
  }
}

uploadZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  uploadZone.classList.add('drag-over');
});
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
uploadZone.addEventListener('drop', (e) => {
  e.preventDefault();
  uploadZone.classList.remove('drag-over');
  const files = Array.from(e.dataTransfer.files);
  files.forEach(uploadFile);
});

fileInput.addEventListener('change', () => {
  Array.from(fileInput.files).forEach(uploadFile);
  fileInput.value = '';
});
uploadZone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    fileInput.click();
  }
});

// ════════════════════════════════════════════════════════════════════════════
// LIBRARY RESET & NEW CHAT
// ════════════════════════════════════════════════════════════════════════════
clearBtn.addEventListener('click', async () => {
  if (!confirm('Clear all indexed PDFs and reset chat history?')) return;
  try {
    const res = await fetch(`${API_BASE}/reset`, {
      method: 'DELETE',
      headers: { 'X-Session-ID': getSessionId() },
    });
    if (!res.ok) throw new Error('Reset failed');
    renderDocList([]);
    clearChat();
    showToast('Library and conversation cleared.', 'info');
    setStatus('ready', 'Ready');
  } catch {
    showToast('Could not reach backend.', 'error');
  }
});

newChatBtn.addEventListener('click', async () => {
  try {
    await fetch(`${API_BASE}/chat`, {
      method: 'DELETE',
      headers: { 'X-Session-ID': getSessionId() },
    });
    clearChat();
    showToast('Started a fresh conversation.', 'info');
  } catch {
    clearChat();
  }
});

// ════════════════════════════════════════════════════════════════════════════
// CHAT UI & STREAMING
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

function renderSourcesHtml(sources) {
  if (!sources || sources.length === 0) return '';
  return `
    <div class="sources">
      <p class="sources__label">Retrieved Sources (${sources.length})</p>
      <div class="sources__grid">
        ${sources
          .map(
            (s) => `
          <button class="source-card" type="button" title="Click to expand snippet">
            <div class="source-card__header">
              <span class="source-card__badge">p. ${escapeHtml(s.page)}</span>
              <span class="source-card__name">${escapeHtml(s.file)}</span>
            </div>
            <p class="source-card__snippet">${escapeHtml(s.snippet)}</p>
          </button>`
          )
          .join('')}
      </div>
    </div>`;
}

function copyBtnHtml() {
  return `
    <button class="btn-copy" type="button">
      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
        <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
      </svg>
      <span>Copy</span>
    </button>`;
}

function createMessageElement(role, { isError = false } = {}) {
  hideWelcome();
  const isUser = role === 'user';
  const msgEl = document.createElement('div');
  msgEl.className = `message message--${isUser ? 'user' : 'ai'}${isError ? ' is-error' : ''}`;

  if (isUser) {
    msgEl.innerHTML = `
      <div class="message__content">
        <div class="message__bubble"></div>
      </div>`;
  } else {
    msgEl.innerHTML = `
      <div class="message__avatar" aria-hidden="true">D</div>
      <div class="message__content">
        <div class="message__bubble md-body"></div>
        <div class="sources-container"></div>
        <div class="message__actions" hidden>${copyBtnHtml()}</div>
      </div>`;
  }

  chatWindow.appendChild(msgEl);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return msgEl;
}

function appendMessage(role, text, sources = [], opts = {}) {
  const msgEl = createMessageElement(role, opts);
  const bubbleEl = msgEl.querySelector('.message__bubble');

  if (role === 'user') {
    bubbleEl.textContent = text;
  } else {
    bubbleEl.innerHTML = opts.isError ? escapeHtml(text) : renderMarkdown(text);
    const sourcesEl = msgEl.querySelector('.sources-container');
    sourcesEl.innerHTML = renderSourcesHtml(sources);
    const actionsEl = msgEl.querySelector('.message__actions');
    if (text && !opts.isError) {
      messageRawText.set(msgEl, text);
      actionsEl.hidden = false;
    }
  }

  chatWindow.scrollTop = chatWindow.scrollHeight;
  return msgEl;
}

function appendTypingIndicator() {
  hideWelcome();
  const el = document.createElement('div');
  el.className = 'message message--ai';
  el.id = 'typingIndicator';
  el.innerHTML = `
    <div class="message__avatar" aria-hidden="true">D</div>
    <div class="message__content">
      <div class="typing-indicator" aria-label="Generating response">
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
        'X-Session-ID': sessionId,
      },
      body: JSON.stringify({ question }),
    });

    if (res.status === 400) {
      const errData = await res.json().catch(() => ({}));
      removeTypingIndicator();
      appendMessage('ai', errData.detail || 'Please upload a PDF document first.', [], { isError: true });
      setStatus('ready', 'Ready');
      return;
    }

    if (!res.ok || !res.body) {
      await sendMessageJsonFallback(question, sessionId);
      return;
    }

    removeTypingIndicator();

    const msgEl = createMessageElement('ai');
    const bubbleEl = msgEl.querySelector('.message__bubble');
    const sourcesContainerEl = msgEl.querySelector('.sources-container');
    const actionsEl = msgEl.querySelector('.message__actions');

    let fullText = '';
    let hadError = false;
    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';

    const processBlock = (block) => {
      const trimmed = block.trim();
      if (!trimmed.startsWith('data:')) return;
      const jsonStr = trimmed.replace(/^data:\s*/, '');
      try {
        const payload = JSON.parse(jsonStr);
        if (payload.type === 'token') {
          fullText += payload.text;
          bubbleEl.innerHTML = renderMarkdown(fullText);
          chatWindow.scrollTop = chatWindow.scrollHeight;
        } else if (payload.type === 'sources') {
          sourcesContainerEl.innerHTML = renderSourcesHtml(payload.sources || []);
        } else if (payload.type === 'error') {
          hadError = true;
          msgEl.classList.add('is-error');
          bubbleEl.textContent = payload.detail || 'Failed to generate response.';
        }
      } catch {
        // Ignore partial or malformed SSE JSON
      }
    };

    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        if (buffer.trim()) processBlock(buffer);
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split('\n\n');
      buffer = blocks.pop() || '';
      for (const block of blocks) {
        processBlock(block);
      }
    }

    if (!hadError && fullText) {
      messageRawText.set(msgEl, fullText);
      actionsEl.hidden = false;
      chatWindow.scrollTop = chatWindow.scrollHeight;
      setStatus('ready', 'Ready');
    } else if (hadError) {
      setStatus('error', 'Error');
    } else {
      setStatus('ready', 'Ready');
    }
  } catch {
    removeTypingIndicator();
    appendMessage(
      'ai',
      'Cannot reach the backend server. Ensure it is running at http://127.0.0.1:8000.',
      [],
      { isError: true }
    );
    setStatus('error', 'Offline');
  } finally {
    isLoading = false;
    sendBtn.disabled = !chatInput.value.trim();
    chatInput.focus();
  }
}

async function sendMessageJsonFallback(question, sessionId) {
  try {
    const res = await fetch(`${API_BASE}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Session-ID': sessionId,
      },
      body: JSON.stringify({ question }),
    });
    const data = await res.json().catch(() => ({}));
    removeTypingIndicator();
    if (res.ok) {
      appendMessage('ai', data.answer, data.sources || []);
      setStatus('ready', 'Ready');
    } else {
      appendMessage('ai', data.detail || 'Request failed.', [], { isError: true });
      setStatus('error', 'Error');
    }
  } catch {
    removeTypingIndicator();
    appendMessage('ai', 'Cannot reach the backend server.', [], { isError: true });
    setStatus('error', 'Offline');
  }
}

// Delegated interactions inside chat window (Copy + Source expand)
chatWindow.addEventListener('click', (e) => {
  const copyBtn = e.target.closest('.btn-copy');
  if (copyBtn) {
    const msgEl = copyBtn.closest('.message');
    const raw = msgEl ? messageRawText.get(msgEl) : '';
    if (!raw) return;
    navigator.clipboard.writeText(raw).then(() => {
      const span = copyBtn.querySelector('span');
      if (span) span.textContent = 'Copied';
      setTimeout(() => {
        if (span) span.textContent = 'Copy';
      }, 1800);
    });
    return;
  }

  const sourceCard = e.target.closest('.source-card');
  if (sourceCard) {
    sourceCard.classList.toggle('is-expanded');
  }
});

// ── Composer Handling ─────────────────────────────────────────────────────────
function autoResize() {
  chatInput.style.height = 'auto';
  chatInput.style.height = Math.min(chatInput.scrollHeight, 150) + 'px';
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

// ── Starter Cards ─────────────────────────────────────────────────────────────
document.querySelectorAll('.starter-card').forEach((card) => {
  card.addEventListener('click', () => {
    const q = card.dataset.question;
    if (!q) return;
    chatInput.value = q;
    autoResize();
    sendMessage(q);
  });
});

// ── Mobile Sidebar ────────────────────────────────────────────────────────────
function closeSidebar() {
  sidebar.classList.remove('open');
  sidebarBackdrop.classList.remove('open');
}

sidebarToggle.addEventListener('click', () => {
  sidebar.classList.toggle('open');
  sidebarBackdrop.classList.toggle('open');
});

sidebarBackdrop.addEventListener('click', closeSidebar);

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
    showToast('Backend offline. Run start.ps1 or: python backend/main.py', 'error', 6000);
    return false;
  }
}

(async () => {
  const online = await checkBackend();
  if (online) await fetchDocuments();
  chatInput.focus();
})();
