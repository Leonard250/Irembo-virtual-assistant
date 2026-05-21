import { useState, useEffect, useRef, useCallback } from "react";

const WS_URL = "http://localhost:5000";

const STATUS_META = {
  idle:       { label: "Idle",        color: "#888780", bg: "#F1EFE8", dot: "#888780" },
  listening:  { label: "Listening",   color: "#0F6E56", bg: "#E1F5EE", dot: "#1D9E75" },
  processing: { label: "Processing",  color: "#185FA5", bg: "#E6F1FB", dot: "#378ADD" },
  browser:    { label: "Automating",  color: "#854F0B", bg: "#FAEEDA", dot: "#EF9F27" },
  paused:     { label: "Paused",      color: "#993C1D", bg: "#FAECE7", dot: "#D85A30" },
  done:       { label: "Done",        color: "#3B6D11", bg: "#EAF3DE", dot: "#639922" },
  error:      { label: "Error",       color: "#A32D2D", bg: "#FCEBEB", dot: "#E24B4A" },
};

function PulsingDot({ color, animate }) {
  return (
    <span style={{ position: "relative", display: "inline-flex", width: 10, height: 10 }}>
      {animate && (
        <span style={{
          position: "absolute", inset: 0, borderRadius: "50%", background: color,
          opacity: 0.4, animation: "pulse-ring 1.4s cubic-bezier(0.4,0,0.6,1) infinite",
        }} />
      )}
      <span style={{
        width: 10, height: 10, borderRadius: "50%", background: color,
        display: "block", position: "relative", zIndex: 1,
      }} />
    </span>
  );
}

function StatusBadge({ status }) {
  const meta = STATUS_META[status] || STATUS_META.idle;
  const pulse = ["listening", "processing", "browser"].includes(status);
  return (
    <span style={{
      display: "inline-flex", alignItems: "center", gap: 6,
      padding: "4px 12px", borderRadius: 20,
      background: meta.bg, color: meta.color,
      fontSize: 12, fontWeight: 500, fontFamily: "'DM Mono', monospace",
      letterSpacing: "0.02em",
    }}>
      <PulsingDot color={meta.dot} animate={pulse} />
      {meta.label.toUpperCase()}
    </span>
  );
}

function Message({ role, text, ts }) {
  const isUser = role === "user";
  const isSystem = role === "system";
  if (isSystem) {
    return (
      <div style={{ textAlign: "center", margin: "6px 0" }}>
        <span style={{
          fontSize: 11, color: "#B4B2A9", fontFamily: "'DM Mono', monospace",
          background: "#F1EFE8", padding: "2px 10px", borderRadius: 10,
        }}>{text}</span>
      </div>
    );
  }
  return (
    <div style={{
      display: "flex", flexDirection: isUser ? "row-reverse" : "row",
      gap: 10, marginBottom: 16, alignItems: "flex-end",
    }}>
      <div style={{
        width: 30, height: 30, borderRadius: "50%", flexShrink: 0,
        display: "flex", alignItems: "center", justifyContent: "center",
        fontSize: 12, fontWeight: 600,
        background: isUser ? "#CED2E8" : "#9FE1CB",
        color: isUser ? "#3C3489" : "#085041",
      }}>
        {isUser ? "U" : "A"}
      </div>
      <div style={{ maxWidth: "72%" }}>
        <div style={{
          background: isUser ? "#EEEDFE" : "white",
          border: `0.5px solid ${isUser ? "#AFA9EC" : "#D3D1C7"}`,
          borderRadius: isUser ? "18px 4px 18px 18px" : "4px 18px 18px 18px",
          padding: "10px 14px",
          fontSize: 14, lineHeight: 1.6,
          color: isUser ? "#26215C" : "#2C2C2A",
        }}>
          {text}
        </div>
        <div style={{ fontSize: 10, color: "#B4B2A9", marginTop: 4, textAlign: isUser ? "right" : "left", fontFamily: "monospace" }}>
          {ts}
        </div>
      </div>
    </div>
  );
}

function WaveVisualizer({ active }) {
  const bars = 20;
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 3, height: 36 }}>
      {Array.from({ length: bars }, (_, i) => (
        <div key={i} style={{
          width: 3, borderRadius: 2,
          background: active ? "#1D9E75" : "#D3D1C7",
          height: active ? undefined : "30%",
          animation: active ? `wave ${0.6 + Math.random() * 0.8}s ease-in-out ${i * 0.04}s infinite alternate` : "none",
          minHeight: 4, maxHeight: 36,
        }} />
      ))}
    </div>
  );
}

function KnownFacts({ facts }) {
  const entries = Object.entries(facts || {});
  if (!entries.length) return null;
  return (
    <div style={{
      background: "#F1EFE8", borderRadius: 10, padding: "10px 14px",
      border: "0.5px solid #D3D1C7", fontSize: 12,
    }}>
      <div style={{ fontSize: 11, color: "#888780", marginBottom: 8, fontFamily: "'DM Mono', monospace", letterSpacing: "0.05em" }}>
        COLLECTED INFO
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "4px 12px" }}>
        {entries.map(([k, v]) => (
          <div key={k}>
            <span style={{ color: "#5F5E5A", textTransform: "capitalize" }}>{k.replace(/_/g, " ")}: </span>
            <span style={{ color: "#2C2C2A", fontWeight: 500 }}>{String(v)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function IremboAgent() {
  const [state, setState] = useState({ status: "idle", transcript: [], known_facts: {}, is_paused: false, browser_status: "" });
  const [input, setInput] = useState("");
  const [connected, setConnected] = useState(false);
  const transcriptRef = useRef(null);
  const socketRef = useRef(null);
  const inputRef = useRef(null);

  const scrollBottom = useCallback(() => {
    if (transcriptRef.current) {
      transcriptRef.current.scrollTop = transcriptRef.current.scrollHeight;
    }
  }, []);

  useEffect(() => {
    // Poll state + SSE-like websocket via socket.io CDN
    // Since socket.io is loaded via CDN in standalone, here we poll
    let alive = true;
    const poll = async () => {
      try {
        const r = await fetch(`${WS_URL}/api/state`);
        if (r.ok) { setState(await r.json()); setConnected(true); }
      } catch { setConnected(false); }
    };
    poll();
    const t = setInterval(() => { if (alive) poll(); }, 1200);

    // Socket.io connection
    if (window.io) {
      const socket = window.io(WS_URL);
      socketRef.current = socket;
      socket.on("connect", () => setConnected(true));
      socket.on("disconnect", () => setConnected(false));
      socket.on("state", (s) => setState(prev => ({ ...prev, ...s })));
      socket.on("transcript", (entry) => setState(prev => ({
        ...prev,
        transcript: [...(prev.transcript || []), entry],
      })));
      socket.on("clear", () => setState(prev => ({ ...prev, transcript: [] })));
    }

    return () => { alive = false; clearInterval(t); socketRef.current?.disconnect(); };
  }, []);

  useEffect(scrollBottom, [state.transcript, scrollBottom]);

  const post = async (path, body = {}) => {
    try {
      await fetch(`${WS_URL}${path}`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } catch (e) { console.error(e); }
  };

  const handleStart = () => post("/api/start");
  const handleStop = () => post("/api/stop");
  const handlePause = () => post(state.is_paused ? "/api/resume" : "/api/pause");
  const handleClear = () => post("/api/clear");
  const handleInject = () => {
    const text = input.trim();
    if (!text) return;
    post("/api/inject", { text });
    setInput("");
    inputRef.current?.focus();
  };

  const isRunning = state.status !== "idle" && state.status !== "done" && state.status !== "error";

  return (
    <>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { background: #F1EFE8; font-family: 'DM Sans', sans-serif; min-height: 100vh; }
        @keyframes pulse-ring { 0%,100%{transform:scale(1);opacity:.4} 50%{transform:scale(2.2);opacity:0} }
        @keyframes wave { from{height:20%} to{height:90%} }
        @keyframes spin { to{transform:rotate(360deg)} }
        @keyframes fadeIn { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:translateY(0)} }
        .btn {
          padding: 8px 18px; border-radius: 8px; border: 0.5px solid #D3D1C7;
          background: white; color: #2C2C2A; font-size: 13px; font-family: 'DM Sans', sans-serif;
          cursor: pointer; transition: all 0.15s; font-weight: 500;
          display: inline-flex; align-items: center; gap: 6px;
        }
        .btn:hover { background: #F1EFE8; border-color: #B4B2A9; }
        .btn:active { transform: scale(0.97); }
        .btn-primary { background: #085041; color: #E1F5EE; border-color: #0F6E56; }
        .btn-primary:hover { background: #0F6E56; }
        .btn-danger { background: #FCEBEB; color: #A32D2D; border-color: #F7C1C1; }
        .btn-danger:hover { background: #F7C1C1; }
        .btn-warn { background: #FAEEDA; color: #854F0B; border-color: #FAC775; }
        .btn-warn:hover { background: #FAC775; }
        .btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }
        .msg-row { animation: fadeIn 0.25s ease both; }
        textarea, input[type="text"] {
          font-family: 'DM Sans', sans-serif; font-size: 14px;
          border: 0.5px solid #D3D1C7; border-radius: 10px;
          background: white; color: #2C2C2A; outline: none;
          transition: border-color 0.15s;
        }
        textarea:focus, input[type="text"]:focus { border-color: #1D9E75; }
      `}</style>

      <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column", maxWidth: 820, margin: "0 auto", padding: "24px 20px" }}>
        {/* Header */}
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 24 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
            <div style={{
              width: 44, height: 44, borderRadius: 12,
              background: "linear-gradient(135deg, #085041, #1D9E75)",
              display: "flex", alignItems: "center", justifyContent: "center",
              fontSize: 20,
            }}>🇷🇼</div>
            <div>
              <h1 style={{ fontSize: 20, fontWeight: 600, color: "#2C2C2A", lineHeight: 1.1 }}>
                Irembo Voice Agent
              </h1>
              <p style={{ fontSize: 12, color: "#888780", fontFamily: "'DM Mono', monospace" }}>
                Rwanda Government Services Assistant
              </p>
            </div>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <div style={{
              width: 7, height: 7, borderRadius: "50%",
              background: connected ? "#1D9E75" : "#E24B4A",
            }} />
            <span style={{ fontSize: 11, color: "#888780", fontFamily: "'DM Mono', monospace" }}>
              {connected ? "CONNECTED" : "DISCONNECTED"}
            </span>
          </div>
        </div>

        {/* Status bar */}
        <div style={{
          background: "white", borderRadius: 12, border: "0.5px solid #D3D1C7",
          padding: "12px 16px", marginBottom: 16,
          display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10,
        }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <StatusBadge status={state.status} />
            {state.browser_status && (
              <span style={{ fontSize: 12, color: "#854F0B", fontFamily: "'DM Mono', monospace" }}>
                {state.browser_status}
              </span>
            )}
          </div>
          <WaveVisualizer active={state.status === "listening"} />
        </div>

        {/* Main layout */}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 240px", gap: 16, flex: 1, minHeight: 0 }}>
          {/* Transcript pane */}
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div
              ref={transcriptRef}
              style={{
                background: "white", borderRadius: 14, border: "0.5px solid #D3D1C7",
                padding: "16px", flex: 1, overflowY: "auto",
                minHeight: 360, maxHeight: 480,
                display: "flex", flexDirection: "column",
              }}
            >
              {(!state.transcript || state.transcript.length === 0) ? (
                <div style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 10 }}>
                  <div style={{ fontSize: 36 }}>🎙️</div>
                  <p style={{ color: "#B4B2A9", fontSize: 13 }}>Start a session to begin</p>
                </div>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  {state.transcript.map((m, i) => (
                    <div key={i} className="msg-row">
                      <Message {...m} />
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Input */}
            <div style={{ display: "flex", gap: 8 }}>
              <input
                ref={inputRef}
                type="text"
                value={input}
                onChange={e => setInput(e.target.value)}
                onKeyDown={e => e.key === "Enter" && handleInject()}
                placeholder="Type a message (simulates voice input)…"
                disabled={!isRunning}
                style={{
                  flex: 1, padding: "10px 14px",
                  opacity: isRunning ? 1 : 0.5,
                }}
              />
              <button className="btn btn-primary" onClick={handleInject} disabled={!isRunning || !input.trim()}>
                Send
              </button>
            </div>
          </div>

          {/* Right sidebar */}
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            {/* Controls */}
            <div style={{
              background: "white", borderRadius: 14, border: "0.5px solid #D3D1C7",
              padding: "16px", display: "flex", flexDirection: "column", gap: 10,
            }}>
              <div style={{ fontSize: 11, color: "#888780", fontFamily: "'DM Mono', monospace", letterSpacing: "0.05em", marginBottom: 2 }}>
                CONTROLS
              </div>
              <button className="btn btn-primary" onClick={handleStart} disabled={isRunning} style={{ width: "100%", justifyContent: "center" }}>
                ▶ Start Session
              </button>
              <button className={`btn ${state.is_paused ? "" : "btn-warn"}`} onClick={handlePause} disabled={!isRunning} style={{ width: "100%", justifyContent: "center" }}>
                {state.is_paused ? "⏵ Resume" : "⏸ Pause"}
              </button>
              <button className="btn btn-danger" onClick={handleStop} disabled={!isRunning} style={{ width: "100%", justifyContent: "center" }}>
                ⏹ Stop Session
              </button>
              <div style={{ height: 0.5, background: "#D3D1C7", margin: "4px 0" }} />
              <button className="btn" onClick={handleClear} style={{ width: "100%", justifyContent: "center" }}>
                🗑 Clear Log
              </button>
            </div>

            {/* Known facts */}
            <div style={{
              background: "white", borderRadius: 14, border: "0.5px solid #D3D1C7",
              padding: "16px",
            }}>
              <div style={{ fontSize: 11, color: "#888780", fontFamily: "'DM Mono', monospace", letterSpacing: "0.05em", marginBottom: 10 }}>
                SESSION DATA
              </div>
              <KnownFacts facts={state.known_facts} />
              {(!state.known_facts || !Object.keys(state.known_facts).length) && (
                <p style={{ fontSize: 12, color: "#B4B2A9", textAlign: "center", padding: "10px 0" }}>
                  No data collected yet
                </p>
              )}
            </div>

            {/* Message count */}
            <div style={{
              background: "#F1EFE8", borderRadius: 10, padding: "10px 14px",
              border: "0.5px solid #D3D1C7",
              display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8,
            }}>
              {[
                { label: "Total", val: state.transcript?.length ?? 0 },
                { label: "User", val: state.transcript?.filter(m => m.role === "user").length ?? 0 },
                { label: "Agent", val: state.transcript?.filter(m => m.role === "assistant").length ?? 0 },
                { label: "System", val: state.transcript?.filter(m => m.role === "system").length ?? 0 },
              ].map(({ label, val }) => (
                <div key={label} style={{ textAlign: "center" }}>
                  <div style={{ fontSize: 20, fontWeight: 600, color: "#085041" }}>{val}</div>
                  <div style={{ fontSize: 10, color: "#888780", fontFamily: "'DM Mono', monospace" }}>{label.toUpperCase()}</div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Footer */}
        <div style={{ textAlign: "center", marginTop: 16, fontSize: 11, color: "#B4B2A9", fontFamily: "'DM Mono', monospace" }}>
          IREMBO VOICE AGENT · {new Date().getFullYear()} · Connect to Flask server at {WS_URL}
        </div>
      </div>
    </>
  );
}