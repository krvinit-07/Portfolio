// Portfolio navigation, contact modal, and XSS-safe Hybrid RAG chat widget.
// Kept in an external script so Content-Security-Policy can enforce script-src 'self' (no 'unsafe-inline').

(function initNavigation() {
  const sections = document.querySelectorAll('main section');
  const navLinks = document.querySelectorAll('.side-nav a');
  const setActive = () => {
    let current = '';
    sections.forEach((sec) => {
      const rect = sec.getBoundingClientRect();
      if (rect.top <= 120) current = sec.id;
    });
    navLinks.forEach((link) => {
      link.classList.toggle('active', link.getAttribute('href') === '#' + current);
    });
  };
  document.addEventListener('scroll', setActive, { passive: true });
  setActive();
})();

(function initContactModal() {
  const overlay = document.getElementById('contactOverlay');
  const openBtn = document.getElementById('openContactModal');
  const closeBtn = document.getElementById('closeContactModal');
  if (!overlay || !openBtn || !closeBtn) return;

  function openModal(e) {
    if (e) e.preventDefault();
    overlay.hidden = false;
    const nameInput = document.getElementById('cf-name');
    if (nameInput) nameInput.focus();
  }
  function closeModal() {
    overlay.hidden = true;
    openBtn.focus();
  }

  openBtn.addEventListener('click', openModal);
  closeBtn.addEventListener('click', closeModal);
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) closeModal();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !overlay.hidden) closeModal();
  });
})();

(function initPortfolioChat() {
  const CHAT_API_URL =
    location.hostname === 'krvinit-07.github.io'
      ? 'https://kr-vinit.vercel.app/api/chat'
      : '/api/chat';
  const MAX_CHARS = 500;
  const MAX_HISTORY = 6;
  const STARTERS = [
    'Tell me about UltrasoundAI',
    'Explain the UAV charging scheduler',
    'How did you build the 2-bit ALU?',
    'Full-stack & Flutter projects',
    'How does this chatbot work?'
  ];

  const fab = document.getElementById('chatFab');
  const sidebarLink = document.getElementById('openChatFromSidebar');
  const panel = document.getElementById('chatPanel');
  const closeBtn = document.getElementById('chatCloseBtn');
  const clearBtn = document.getElementById('chatClearBtn');
  const messagesEl = document.getElementById('chatMessages');
  const form = document.getElementById('chatForm');
  const input = document.getElementById('chatInput');
  const sendBtn = document.getElementById('chatSendBtn');
  const charCount = document.getElementById('chatCharCount');

  if (!fab || !panel || !closeBtn || !clearBtn || !messagesEl || !form || !input || !sendBtn || !charCount) {
    return;
  }

  let history = [];
  let busy = false;
  let lastTrigger = fab;

  function isSafeUrl(raw) {
    try {
      const u = new URL(raw, location.origin);
      return u.protocol === 'https:' || u.protocol === 'http:' || u.protocol === 'mailto:';
    } catch {
      return false;
    }
  }

  // Safely render inline **bold**, *italic*, `code`, and [label](url) without innerHTML.
  function appendInlineNodes(parent, text) {
    const pattern = /(\[[^\]]+\]\([^)]+\)|\*\*[^*]+\*\*|\*(?!\s)(?:[^*\s]|[^*]*[^\s*])\*|`[^`]+`)/g;
    let lastIndex = 0;
    let match;
    while ((match = pattern.exec(text)) !== null) {
      if (match.index > lastIndex) {
        parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
      }
      const token = match[0];
      if (token.startsWith('**') && token.endsWith('**')) {
        const strong = document.createElement('strong');
        strong.textContent = token.slice(2, -2);
        parent.appendChild(strong);
      } else if (token.startsWith('*') && token.endsWith('*') && token.length > 2) {
        const em = document.createElement('em');
        em.textContent = token.slice(1, -1);
        parent.appendChild(em);
      } else if (token.startsWith('`') && token.endsWith('`')) {
        const code = document.createElement('code');
        code.textContent = token.slice(1, -1);
        parent.appendChild(code);
      } else if (token.startsWith('[')) {
        const sep = token.indexOf('](');
        const label = token.slice(1, sep);
        const url = token.slice(sep + 2, -1);
        if (isSafeUrl(url)) {
          const a = document.createElement('a');
          a.href = url;
          a.textContent = label;
          a.target = '_blank';
          a.rel = 'noopener noreferrer';
          parent.appendChild(a);
        } else {
          parent.appendChild(document.createTextNode(label));
        }
      }
      lastIndex = pattern.lastIndex;
    }
    if (lastIndex < text.length) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex)));
    }
  }

  function appendFormattedText(container, text) {
    const lines = String(text || '').replace(/\r\n/g, '\n').split('\n');
    let listEl = null;
    lines.forEach((rawLine) => {
      const line = rawLine.trim();
      if (!line) {
        listEl = null;
        return;
      }
      if (/^[-*•]\s+/.test(line)) {
        if (!listEl) {
          listEl = document.createElement('ul');
          container.appendChild(listEl);
        }
        const li = document.createElement('li');
        appendInlineNodes(li, line.replace(/^[-*•]\s+/, ''));
        listEl.appendChild(li);
      } else {
        listEl = null;
        const p = document.createElement('p');
        appendInlineNodes(p, line);
        container.appendChild(p);
      }
    });
  }

  function addMessage(role, text, options = {}) {
    const bubble = document.createElement('div');
    bubble.className = 'chat-msg ' + (role === 'user' ? 'user' : 'bot') + (options.error ? ' error' : '');
    if (role === 'user') {
      bubble.textContent = text;
    } else {
      appendFormattedText(bubble, text);
    }

    if (Array.isArray(options.sources) && options.sources.length > 0) {
      const sourcesWrap = document.createElement('div');
      sourcesWrap.className = 'chat-sources';
      options.sources.forEach((src) => {
        if (!src || !src.title || !isSafeUrl(src.url)) return;
        const pill = document.createElement('a');
        pill.className = 'chat-source-pill';
        pill.href = src.url;
        pill.target = '_blank';
        pill.rel = 'noopener noreferrer';
        pill.textContent = src.title;
        sourcesWrap.appendChild(pill);
      });
      if (sourcesWrap.children.length > 0) {
        bubble.appendChild(sourcesWrap);
      }
    }

    messagesEl.appendChild(bubble);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return bubble;
  }

  function renderWelcome() {
    messagesEl.textContent = '';
    addMessage(
      'bot',
      "Hi! Ask me anything about Vinit's education, internship, hardware/VLSI projects, ML work, or full-stack GitHub repos."
    );
    const startersWrap = document.createElement('div');
    startersWrap.className = 'chat-starters';
    STARTERS.forEach((prompt) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'chat-starter';
      btn.textContent = prompt;
      btn.addEventListener('click', () => {
        if (busy) return;
        startersWrap.remove();
        sendQuestion(prompt);
      });
      startersWrap.appendChild(btn);
    });
    messagesEl.appendChild(startersWrap);
  }

  function openChat(e, trigger) {
    if (e) e.preventDefault();
    lastTrigger = trigger || fab;
    panel.hidden = false;
    fab.hidden = true;
    fab.setAttribute('aria-expanded', 'true');
    input.focus();
  }

  function closeChat() {
    panel.hidden = true;
    fab.hidden = false;
    fab.setAttribute('aria-expanded', 'false');
    if (lastTrigger && typeof lastTrigger.focus === 'function') lastTrigger.focus();
  }

  function updateCounter() {
    charCount.textContent = `${input.value.length}/${MAX_CHARS}`;
  }

  async function sendQuestion(rawText) {
    const text = rawText.trim().slice(0, MAX_CHARS);
    if (!text || busy) return;

    const existingStarters = messagesEl.querySelector('.chat-starters');
    if (existingStarters) existingStarters.remove();

    busy = true;
    sendBtn.disabled = true;
    input.value = '';
    updateCounter();

    addMessage('user', text);

    const loadingBubble = document.createElement('div');
    loadingBubble.className = 'chat-msg bot';
    const dots = document.createElement('span');
    dots.className = 'typing-dots';
    dots.textContent = 'Searching portfolio & thinking';
    loadingBubble.appendChild(dots);
    messagesEl.appendChild(loadingBubble);
    messagesEl.scrollTop = messagesEl.scrollHeight;

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 23000);

    try {
      const res = await fetch(CHAT_API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: text,
          history: history.slice(-MAX_HISTORY)
        }),
        signal: controller.signal
      });

      let data = {};
      try {
        data = await res.json();
      } catch {}
      loadingBubble.remove();

      if (!res.ok) {
        addMessage('bot', data.error || 'Something went wrong. Please try again.', { error: true });
        return;
      }

      const answer =
        typeof data.answer === 'string' && data.answer.trim()
          ? data.answer.trim()
          : 'No response received.';
      addMessage('bot', answer, { sources: data.sources });

      history.push({ role: 'user', content: text });
      history.push({ role: 'assistant', content: answer.slice(0, 400) });
      if (history.length > MAX_HISTORY) history = history.slice(-MAX_HISTORY);
    } catch (err) {
      loadingBubble.remove();
      const msg =
        err && err.name === 'AbortError'
          ? 'The request timed out. Please try again.'
          : 'Could not reach the chat backend right now. Email krvinit000@gmail.com to get in touch directly.';
      addMessage('bot', msg, { error: true });
    } finally {
      clearTimeout(timeout);
      busy = false;
      sendBtn.disabled = false;
      input.focus();
    }
  }

  fab.addEventListener('click', (e) => openChat(e, fab));
  if (sidebarLink) sidebarLink.addEventListener('click', (e) => openChat(e, sidebarLink));
  closeBtn.addEventListener('click', closeChat);
  clearBtn.addEventListener('click', () => {
    if (busy) return;
    history = [];
    renderWelcome();
    input.focus();
  });

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    sendQuestion(input.value);
  });
  input.addEventListener('input', updateCounter);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendQuestion(input.value);
    }
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !panel.hidden) closeChat();
  });

  renderWelcome();
  updateCounter();
})();
