import React, { useState, useEffect, useRef, useCallback } from "react";
import "./App.css";

// ── Constants ──────────────────────────────────────────────────────────────
const WS_URL   = process.env.REACT_APP_WS_URL   || "ws://localhost:8000/ws";
const API_BASE = process.env.REACT_APP_API_BASE  || "http://localhost:8000";

const STATUS_META = {
  idle:              { label: "Ready",               color: "#4ade80", pulse: false },
  clarifying:        { label: "Waiting for you…",    color: "#38bdf8", pulse: true  },
  listening:         { label: "Listening…",          color: "#38bdf8", pulse: true  },
  processing:        { label: "Processing…",         color: "#facc15", pulse: true  },
  browser_running:   { label: "Browser Running",     color: "#a78bfa", pulse: true  },
  waiting_for_input: { label: "Awaiting Your Input", color: "#fb923c", pulse: true  },
  paused:            { label: "Paused",              color: "#94a3b8", pulse: false },
  done:              { label: "Done",                color: "#4ade80", pulse: false },
  error:             { label: "Error",               color: "#f87171", pulse: false },
};


// ── useWebSocket hook ──────────────────────────────────────────────────────
function useWebSocket(url, onMessage) {
  const wsRef       = useRef(null);
  const retryRef    = useRef(null);
  const [connected, setConnected] = useState(false);

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    const ws = new WebSocket(url);
    wsRef.current = ws;

    ws.onopen  = () => { setConnected(true);  clearTimeout(retryRef.current); };
    ws.onclose = () => { setConnected(false); retryRef.current = setTimeout(connect, 2000); };
    ws.onerror = () => { ws.close(); };
    ws.onmessage = (e) => {
      try { onMessage(JSON.parse(e.data)); } catch {}
    };
  }, [url, onMessage]);

  useEffect(() => {
    connect();
    return () => {
      clearTimeout(retryRef.current);
      wsRef.current?.close();
    };
  }, [connect]);

  const send = useCallback((obj) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(obj));
    }
  }, []);

  return { connected, send };
}


// ── api helpers ────────────────────────────────────────────────────────────
async function api(path, method = "GET", body = null) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body) opts.body = JSON.stringify(body);
  const res = await fetch(`${API_BASE}${path}`, opts);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}


// ── VoiceOrb — pulsing mic button ─────────────────────────────────────────
function VoiceOrb({ status, onMicClick, listening }) {
  const meta = STATUS_META[status] || STATUS_META.idle;
  return (
    <div className="orb-wrapper">
      {meta.pulse && <div className="orb-ring" style={{ borderColor: meta.color }} />}
      <button
        className={`orb ${listening ? "orb--active" : ""}`}
        style={{ "--orb-color": meta.color }}
        onClick={onMicClick}
        title="Click to speak / send"
        aria-label="Voice input"
      >
        <MicIcon />
        <span className="orb-label">{meta.label}</span>
      </button>
    </div>
  );
}

function MicIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8}>
      <rect x="9" y="2" width="6" height="12" rx="3" />
      <path d="M5 10a7 7 0 0 0 14 0" />
      <line x1="12" y1="19" x2="12" y2="22" />
      <line x1="8"  y1="22" x2="16" y2="22" />
    </svg>
  );
}


// ── MessageBubble ──────────────────────────────────────────────────────────
function MessageBubble({ msg }) {
  const isUser = msg.role === "user";
  const isSystem = msg.role === "system";

  if (isSystem) {
    return (
      <div className="msg msg--system">
        <span className="msg__system-text">{msg.text}</span>
      </div>
    );
  }

  return (
    <div className={`msg ${isUser ? "msg--user" : "msg--assistant"}`}>
      <div className="msg__avatar">{isUser ? "U" : "AI"}</div>
      <div className="msg__bubble">
        <p>{msg.text}</p>
        <time>{msg.time}</time>
      </div>
    </div>
  );
}


// ── AnswerModal — shown when browser needs user input ─────────────────────
function AnswerModal({ question, onSubmit, onCancel }) {
  const [val, setVal] = useState("");
  const ref = useRef(null);

  useEffect(() => { ref.current?.focus(); }, []);

  const submit = () => {
    if (val.trim()) { onSubmit(val.trim()); setVal(""); }
  };

  return (
    <div className="modal-backdrop">
      <div className="modal">
        <div className="modal__icon">❓</div>
        <h3>Browser needs your input</h3>
        <p className="modal__question">{question}</p>
        <input
          ref={ref}
          className="modal__input"
          value={val}
          onChange={e => setVal(e.target.value)}
          onKeyDown={e => e.key === "Enter" && submit()}
          placeholder="Type your answer…"
        />
        <div className="modal__actions">
          <button className="btn btn--ghost" onClick={onCancel}>Cancel</button>
          <button className="btn btn--primary" onClick={submit}>Submit</button>
        </div>
      </div>
    </div>
  );
}


// ── FactsPanel ─────────────────────────────────────────────────────────────
function FactsPanel({ facts }) {
  if (!facts) return null;
  const lines = facts.split("\n").filter(Boolean);
  return (
    <div className="facts-panel">
      <h4 className="facts-panel__title">🗂 Collected Info</h4>
      <ul>
        {lines.map((l, i) => (
          <li key={i}>{l.replace(/^- /, "")}</li>
        ))}
      </ul>
    </div>
  );
}


// ── ControlBar ─────────────────────────────────────────────────────────────
function ControlBar({ status, onPause, onResume, onStop }) {
  const active = ["browser_running", "paused", "waiting_for_input"].includes(status);
  if (!active) return null;

  return (
    <div className="control-bar">
      {status === "paused" ? (
        <button className="btn btn--green" onClick={onResume}>▶ Resume</button>
      ) : (
        <button className="btn btn--yellow" onClick={onPause}>⏸ Pause</button>
      )}
      <button className="btn btn--red" onClick={onStop}>⏹ Stop</button>
    </div>
  );
}


// ── TypeInput ──────────────────────────────────────────────────────────────
function TypeInput({ onSend, disabled }) {
  const [val, setVal] = useState("");

  const send = () => {
    const t = val.trim();
    if (t && !disabled) { onSend(t); setVal(""); }
  };

  return (
    <div className="type-input">
      <input
        className="type-input__field"
        value={val}
        onChange={e => setVal(e.target.value)}
        onKeyDown={e => e.key === "Enter" && send()}
        placeholder="Type a message or command…"
        disabled={disabled}
      />
      <button
        className="btn btn--primary type-input__btn"
        onClick={send}
        disabled={disabled || !val.trim()}
      >
        Send
      </button>
    </div>
  );
}


// ── StatusBar ──────────────────────────────────────────────────────────────
function StatusBar({ status, connected }) {
  const meta = STATUS_META[status] || STATUS_META.idle;
  return (
    <div className="status-bar">
      <span className="status-bar__dot" style={{ background: connected ? "#4ade80" : "#f87171" }} />
      <span className="status-bar__conn">{connected ? "Connected" : "Reconnecting…"}</span>
      <span className="status-bar__sep">·</span>
      <span className="status-bar__label" style={{ color: meta.color }}>{meta.label}</span>
    </div>
  );
}


// ── Main App ───────────────────────────────────────────────────────────────
export default function App() {
  const [status,        setStatus]       = useState("idle");
  const [messages,      setMessages]     = useState([]);
  const [facts,         setFacts]        = useState(null);
  const [pendingQ,      setPendingQ]     = useState(null);
  const [isRecording,   setIsRecording]  = useState(false);

  const bottomRef   = useRef(null);
  const mediaRef    = useRef(null);
  const chunksRef   = useRef([]);

  // scroll to bottom on new message
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const addMsg = useCallback((role, text) => {
    const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    setMessages(prev => [...prev, { role, text, time, id: Date.now() + Math.random() }]);
  }, []);

  const addSystem = useCallback((text) => {
    setMessages(prev => [...prev, { role: "system", text, id: Date.now() + Math.random() }]);
  }, []);

  // WebSocket message handler
  const handleWsMessage = useCallback((event) => {
    switch (event.type) {
      case "status":
        setStatus(event.value);
        break;

      case "assistant_speak":
        addMsg("assistant", event.text);
        break;

      case "user_utterance":
      case "user_answer":
        addMsg("user", event.text);
        break;

      case "browser_question":
        setPendingQ(event.question);
        addSystem(`🌐 Browser needs: "${event.question}"`);
        break;

      case "facts_updated":
        setFacts(event.facts);
        break;

      case "thinking_start":
        addSystem("⏳ Processing…");
        break;

      case "thinking_stop":
        // remove last "Processing…" system msg
        setMessages(prev => {
          const last = [...prev].reverse().findIndex(m => m.text === "⏳ Processing…");
          if (last === -1) return prev;
          const idx = prev.length - 1 - last;
          return prev.filter((_, i) => i !== idx);
        });
        break;

      default:
        break;
    }
  }, [addMsg, addSystem]);

  const { connected } = useWebSocket(WS_URL, handleWsMessage);

  // Send typed/spoken utterance
  // NOTE: do NOT call addMsg here — the backend emits "user_utterance"
  // over WebSocket which adds the bubble, preventing duplicates.
  const handleSend = async (text) => {
    try {
      await api("/utterance", "POST", { text });
    } catch (e) {
      addSystem(`Error: ${e.message}`);
    }
  };

  // Modal answer submission
  const handleAnswer = async (answer) => {
    setPendingQ(null);
    try {
      await api("/answer", "POST", { answer });
    } catch (e) {
      addSystem(`Error: ${e.message}`);
    }
  };

  // Mic recording (browser MediaRecorder → send as utterance text via STT)
  const handleMicClick = async () => {
    if (isRecording) {
      mediaRef.current?.stop();
      setIsRecording(false);
      return;
    }
    if (!navigator.mediaDevices) {
      addSystem("Microphone not available in this browser.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      mediaRef.current = mr;
      chunksRef.current = [];

      mr.ondataavailable = e => chunksRef.current.push(e.data);
      mr.onstop = async () => {
        stream.getTracks().forEach(t => t.stop());
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });

        // Send to backend for transcription
        const fd = new FormData();
        fd.append("file", blob, "recording.webm");
        try {
          const res = await fetch(`${API_BASE}/transcribe`, { method: "POST", body: fd });
          const { text } = await res.json();
          if (text?.trim()) handleSend(text.trim());
        } catch {
          addSystem("Transcription failed. Try typing instead.");
        }
      };

      mr.start();
      setIsRecording(true);
      addSystem("🎤 Recording… click mic to stop.");
    } catch {
      addSystem("Microphone permission denied.");
    }
  };

  // Control bar
  const handlePause  = () => api("/pause",  "POST").catch(() => {});
  const handleResume = () => api("/resume", "POST").catch(() => {});
  const handleStop   = () => api("/stop",   "POST").catch(() => {});

  return (
    <div className="app">
      {/* Header */}
      <header className="header">
        <div className="header__logo">
          <span className="header__flag">🇷🇼</span>
          <div>
            <span className="header__name">Irembo</span>
            <span className="header__tagline">Voice Assistant</span>
          </div>
        </div>
        <StatusBar status={status} connected={connected} />
      </header>

      <div className="layout">
        {/* Sidebar */}
        <aside className="sidebar">
          <VoiceOrb
            status={isRecording ? "listening" : status}
            onMicClick={handleMicClick}
            listening={isRecording}
          />
          <ControlBar
            status={status}
            onPause={handlePause}
            onResume={handleResume}
            onStop={handleStop}
          />
          <div className="sidebar__commands">
            <h4>Voice Commands</h4>
            <ul>
              <li><kbd>pause</kbd> — pause task</li>
              <li><kbd>resume</kbd> — continue</li>
              <li><kbd>stop</kbd> — cancel task</li>
              <li><kbd>exit</kbd> — close session</li>
            </ul>
          </div>
          <FactsPanel facts={facts} />
        </aside>

        {/* Chat area */}
        <main className="chat">
          <div className="chat__messages">
            {messages.length === 0 && (
              <div className="chat__empty">
                <p>Say or type a request to get started.</p>
                <p className="chat__example">e.g. "Apply for a birth certificate"</p>
              </div>
            )}
            {messages.map(m => <MessageBubble key={m.id} msg={m} />)}
            <div ref={bottomRef} />
          </div>

          <TypeInput
            onSend={handleSend}
            disabled={status === "waiting_for_input"}
          />
        </main>
      </div>

      {/* Answer modal */}
      {pendingQ && (
        <AnswerModal
          question={pendingQ}
          onSubmit={handleAnswer}
          onCancel={() => setPendingQ(null)}
        />
      )}
    </div>
  );
}