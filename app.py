import os
import asyncio
import threading
import queue
import collections
import time
import json

import streamlit as st
import pyttsx3
from faster_whisper import WhisperModel
import sounddevice as sd
import numpy as np
import webrtcvad
from anthropic import Anthropic
from dotenv import load_dotenv
from browser_use import Agent, Browser, ChatAnthropic as BrowserLLM

# ================================================================
# PAGE CONFIG — must be first Streamlit call
# ================================================================
st.set_page_config(
    page_title="Irembo AI Assistant",
    page_icon="🇷🇼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================================================================
# CUSTOM CSS
# ================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=Syne:wght@700;800&display=swap');

:root {
    --rw-blue:    #004F9F;
    --rw-yellow:  #FAD12B;
    --rw-green:   #20B254;
    --rw-dark:    #0A1628;
    --rw-surface: #F0F4FA;
    --rw-card:    #FFFFFF;
    --rw-border:  #D6E0F0;
    --rw-muted:   #6B7A9A;
    --rw-accent:  #E8F0FF;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    background: var(--rw-surface);
    color: var(--rw-dark);
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--rw-dark) !important;
    border-right: 3px solid var(--rw-yellow);
}
section[data-testid="stSidebar"] * { color: #E8EFF8 !important; }
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    font-family: 'Syne', sans-serif;
    color: var(--rw-yellow) !important;
}

/* ── Header ── */
.irembo-header {
    background: linear-gradient(135deg, var(--rw-blue) 0%, #003580 100%);
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 20px;
    box-shadow: 0 8px 32px rgba(0,79,159,0.18);
    position: relative;
    overflow: hidden;
}
.irembo-header::after {
    content: '';
    position: absolute;
    right: -40px; top: -40px;
    width: 200px; height: 200px;
    border-radius: 50%;
    background: rgba(250,209,43,0.08);
}
.irembo-header h1 {
    font-family: 'Syne', sans-serif;
    font-size: 2rem; font-weight: 800;
    color: white !important;
    margin: 0; letter-spacing: -0.5px;
}
.irembo-header p { color: rgba(255,255,255,0.75) !important; margin: 4px 0 0 0; }
.irembo-flag { font-size: 3rem; flex-shrink: 0; }

/* ── Status badge ── */
.status-badge {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 16px; border-radius: 999px;
    font-size: 0.8rem; font-weight: 600; letter-spacing: 0.3px;
}
.status-idle    { background:#E8F5E9; color:#2E7D32; }
.status-listen  { background:#E3F2FD; color:#1565C0; animation: pulse 1.5s infinite; }
.status-think   { background:#FFF8E1; color:#F57F17; }
.status-browse  { background:#F3E5F5; color:#6A1B9A; }
.status-paused  { background:#FBE9E7; color:#BF360C; }
.status-done    { background:#E8F5E9; color:#1B5E20; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.6} }

/* ── Chat bubbles ── */
.chat-wrap {
    display:flex; flex-direction:column; gap:12px;
    max-height:420px; overflow-y:auto; padding:4px 2px;
}
.bubble { max-width:78%; padding:12px 18px; border-radius:18px; font-size:0.93rem; line-height:1.55; }
.bubble-user   { background:var(--rw-blue); color:white; align-self:flex-end; border-bottom-right-radius:4px; }
.bubble-bot    { background:white; color:var(--rw-dark); align-self:flex-start;
                 border-bottom-left-radius:4px; border:1px solid var(--rw-border);
                 box-shadow:0 2px 8px rgba(0,0,0,0.05); }
.bubble-system { background:var(--rw-accent); color:var(--rw-blue); align-self:center;
                 font-size:0.8rem; font-style:italic; border-radius:8px;
                 padding:6px 14px; max-width:90%; }
.bubble-label  { font-size:0.7rem; font-weight:600; opacity:0.65; margin-bottom:4px;
                 text-transform:uppercase; letter-spacing:0.5px; }

/* ── Info card ── */
.info-card {
    background:white; border:1px solid var(--rw-border); border-radius:14px;
    padding:18px 20px; margin-bottom:14px; box-shadow:0 2px 10px rgba(0,0,0,0.04);
}
.info-card h4 {
    font-family:'Syne',sans-serif; font-size:0.85rem; color:var(--rw-muted);
    text-transform:uppercase; letter-spacing:1px; margin:0 0 12px 0;
}
.fact-row {
    display:flex; justify-content:space-between; align-items:center;
    padding:5px 0; border-bottom:1px solid #F0F4FA; font-size:0.88rem;
}
.fact-row:last-child { border-bottom:none; }
.fact-key   { color:var(--rw-muted); font-weight:500; }
.fact-value { color:var(--rw-dark);  font-weight:600; }

/* ── Step tracker ── */
.step-track { display:flex; gap:0; margin:16px 0; }
.step-item  {
    flex:1; text-align:center; font-size:0.75rem; font-weight:600;
    padding:8px 4px; color:var(--rw-muted); position:relative;
}
.step-item::after {
    content:''; position:absolute; bottom:0; left:0; right:0;
    height:3px; background:var(--rw-border); border-radius:2px;
}
.step-active { color:var(--rw-blue); }
.step-active::after { background:var(--rw-blue); }
.step-done  { color:var(--rw-green); }
.step-done::after  { background:var(--rw-green); }

/* ── Log panel ── */
.log-panel {
    background:#0D1B2A; border-radius:12px; padding:14px 18px;
    font-family:'Courier New',monospace; font-size:0.78rem; color:#7FFFB0;
    max-height:200px; overflow-y:auto; line-height:1.7;
}
.log-ts   { color:#4A9EFF; }
.log-warn { color:#FFD700; }
.log-err  { color:#FF6B6B; }

/* ── Buttons ── */
.stButton > button {
    font-family:'Plus Jakarta Sans',sans-serif !important;
    font-weight:600 !important; border-radius:10px !important;
    transition:all 0.2s !important;
}
.stButton > button:hover { transform:translateY(-1px); box-shadow:0 4px 14px rgba(0,0,0,0.12) !important; }

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility:hidden; }
::-webkit-scrollbar       { width:5px; }
::-webkit-scrollbar-track { background:transparent; }
::-webkit-scrollbar-thumb { background:var(--rw-border); border-radius:99px; }
</style>
""", unsafe_allow_html=True)

# ================================================================
# SESSION STATE INIT
# ================================================================
def _init():
    defaults = {
        "agent_status":    "idle",
        "chat_history":    [],
        "known_facts":     {},
        "logs":            [],
        "convo_history":   [],
        "confirmed_task":  None,
        "current_step":    0,
        "agent_running":   False,
        "controller":      None,
        "agent_thread":    None,
        "input_q_item":    None,
        "pending_answer":  False,
        "done_result":     None,
        "listening_active":False,
        "_last_text":      "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()

# ================================================================
# CACHED HEAVY RESOURCES
# ================================================================
@st.cache_resource
def get_whisper():
    return WhisperModel("medium", device="cpu", compute_type="int8")

@st.cache_resource
def get_vad():
    return webrtcvad.Vad(0)

@st.cache_resource
def get_client():
    load_dotenv()
    return Anthropic(
        api_key=os.getenv("LLM_API_KEY"),
        base_url="https://ai-gateway.andrew.cmu.edu",
    )

# ================================================================
# CONSTANTS
# ================================================================
load_dotenv()
LLM_API_KEY  = os.getenv("LLM_API_KEY")
LLM_BASE_URL = "https://ai-gateway.andrew.cmu.edu"
MODEL        = "claude-sonnet-4-20250514-v1:0"
GPT_MODEL    = "gpt-5.4-nano"

WHISPER_PROMPT = (
    "Irembo, national ID, NID, OTP, one-time password, Rwanda, Kigali, "
    "birth certificate, driving licence, marriage certificate, apply, "
    "resume, pause, stop, exit, reference number, phone number, citizen"
)
_HALLUCINATIONS = {
    "",".", "thank you.", "thanks for watching.", "you", "you.",
    "thank you","thanks","bye","bye.","okay.","okay",
    "subscribe.","please subscribe.","...","subtitles by",
}

CONVERSATION_SYSTEM = """
You are ConvoAgent — a warm, helpful voice assistant for Irembo, Rwanda's e-government portal.
You speak naturally and concisely (1-3 sentences max per turn).
You help users complete government services.

Always respond ONLY in JSON with one of these shapes:
1. {"action":"clarify",    "message":"<question to ask>"}
2. {"action":"start_task", "message":"<confirmation>", "task":"<browser instructions>"}
3. {"action":"ask_user",   "message":"<rephrased question>"}
4. {"action":"narrate",    "message":"<friendly summary>"}
5. {"action":"done",       "message":"<completion message>"}
6. {"action":"error",      "message":"<friendly error>"}
7. {"action":"status",     "message":"<status update>"}

RULES:
- Collect ALL required info BEFORE launching the browser.
- Ask one piece at a time. Keep messages short.
- Never output anything outside the JSON object.
"""

_EXTRACT_SYSTEM = """
Extract personal user data from the conversation history.
Respond ONLY with a JSON object using these exact keys (omit any not found):
  national_id, phone_number, date_of_birth, first_name, last_name,
  gender, province, district, sector, cell, village,
  father_name, mother_name, marital_status, email
If nothing found: {}
Never output anything outside the JSON object.
"""

_RESOLVE_SYSTEM = """
Given a browser form question and known user facts, decide if the answer is available.
Respond ONLY with JSON:
  If available:     {"found": true,  "value": "<answer>"}
  If not available: {"found": false}
OTPs are NEVER available. Never guess. Never output outside JSON.
"""

KNOWN_SLOTS = {
    "national_id":"National ID","phone_number":"Phone Number",
    "date_of_birth":"Date of Birth","first_name":"First Name",
    "last_name":"Last Name","gender":"Gender","province":"Province",
    "district":"District","sector":"Sector","cell":"Cell","village":"Village",
    "father_name":"Father's Name","mother_name":"Mother's Name",
    "marital_status":"Marital Status","email":"Email",
}

STEPS = ["Idle", "Clarifying", "Browsing", "Complete"]
STATUS_META = {
    "idle":     ("⚪","Idle",       "status-idle"),
    "listening":("🎙️","Listening…","status-listen"),
    "thinking": ("🧠","Thinking…", "status-think"),
    "browsing": ("🌐","Browsing…", "status-browse"),
    "paused":   ("⏸️","Paused",    "status-paused"),
    "done":     ("✅","Done",      "status-done"),
}

# ================================================================
# HELPERS
# ================================================================
def ui_log(msg, level="info"):
    ts = time.strftime("%H:%M:%S")
    st.session_state.logs.append({"ts":ts,"msg":msg,"level":level})
    if len(st.session_state.logs) > 100:
        st.session_state.logs = st.session_state.logs[-100:]

def add_chat(role, text):
    st.session_state.chat_history.append({"role":role,"text":text})

def set_status(s):
    st.session_state.agent_status = s

def set_step(n):
    st.session_state.current_step = n

# ================================================================
# RAG
# ================================================================
def load_doc(path="supporting_document.txt"):
    try:
        with open(path, encoding="utf-8") as f: return f.read()
    except FileNotFoundError:
        return ""

def chunk_text(text, size=500):
    return [text[i:i+size] for i in range(0,len(text),size)]

def rag_context(query):
    q = query.lower()
    chunks = chunk_text(load_doc())
    scored = sorted(
        [(sum(w in c.lower() for w in q.split()), c) for c in chunks],
        reverse=True
    )
    return "\n\n".join(c for _,c in scored[:3])

# ================================================================
# CONVO CALL
# ================================================================
def convo_call(messages: list) -> dict:
    client = get_client()
    latest = next((m["content"] for m in reversed(messages) if m["role"]=="user"), "")
    rag    = rag_context(latest)
    system = CONVERSATION_SYSTEM
    if rag:
        system += f"\n\nAdditional context (do not repeat verbatim):\n{rag}"

    resp = client.messages.create(
        model=GPT_MODEL, max_tokens=512,
        system=system, messages=messages,
    )
    raw = resp.content[0].text.strip()
    ui_log(f"ConvoAgent: {raw[:100]}")

    cleaned = raw
    if cleaned.startswith("```"):
        parts = cleaned.split("```")
        if len(parts) >= 2:
            cleaned = parts[1]
            if cleaned.lower().startswith("json"): cleaned = cleaned[4:]
            cleaned = cleaned.strip()
    try:
        result = json.loads(cleaned)
        return result if isinstance(result, dict) else {"action":"status","message":str(result)}
    except (json.JSONDecodeError, ValueError):
        return {"action":"clarify","message":raw}

# ================================================================
# FACT EXTRACTION & RESOLUTION
# ================================================================
def extract_facts(convo_history):
    client = get_client()
    try:
        resp = client.messages.create(
            model=MODEL, max_tokens=256,
            system=_EXTRACT_SYSTEM, messages=convo_history,
        )
        raw = resp.content[0].text.strip()
        s, e = raw.find("{"), raw.rfind("}")+1
        if s == -1: return
        for k, v in json.loads(raw[s:e]).items():
            if v and k not in st.session_state.known_facts:
                st.session_state.known_facts[k] = v
                ui_log(f"Learned: {k}={v}")
    except Exception as ex:
        ui_log(f"Fact extract: {ex}", "warn")

def resolve_question(q):
    facts = st.session_state.known_facts
    if not facts: return None
    client  = get_client()
    summary = "\n".join(f"  - {KNOWN_SLOTS.get(k,k)}: {v}" for k,v in facts.items())
    try:
        resp = client.messages.create(
            model=MODEL, max_tokens=128, system=_RESOLVE_SYSTEM,
            messages=[{"role":"user","content":f'Form question: "{q}"\n\nKnown:\n{summary}'}],
        )
        raw = resp.content[0].text.strip()
        s, e = raw.find("{"), raw.rfind("}")+1
        if s == -1: return None
        r = json.loads(raw[s:e])
        if r.get("found"):
            return r.get("value","").strip() or None
    except Exception as ex:
        ui_log(f"Resolve: {ex}", "warn")
    return None

# ================================================================
# TTS
# ================================================================
def speak(text):
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        voices = engine.getProperty("voices")
        if voices and len(voices) > 1:
            engine.setProperty("voice", voices[1].id)
        engine.say(text)
        engine.runAndWait()
        del engine
    except Exception as ex:
        ui_log(f"TTS: {ex}", "warn")

# ================================================================
# VOICE CAPTURE
# ================================================================
_voice_q: queue.Queue = queue.Queue()

def start_voice_capture():
    def _worker():
        st.session_state.listening_active = True
        vad     = get_vad()
        whisper = get_whisper()
        sr, fms = 16000, 30
        fs      = int(sr * fms / 1000)
        silence = int(1000 / fms)
        ring    = collections.deque(maxlen=silence)
        frames  = []
        active  = False
        try:
            with sd.InputStream(samplerate=sr, channels=1, dtype="int16", blocksize=fs) as stream:
                while True:
                    chunk, _ = stream.read(fs)
                    speech = vad.is_speech(chunk.tobytes(), sr)
                    if not active:
                        ring.append((chunk, speech))
                        if sum(s for _,s in ring) > 0.5 * ring.maxlen:
                            active = True
                            frames.extend(f for f,_ in ring)
                            ring.clear()
                    else:
                        frames.append(chunk)
                        ring.append((chunk, speech))
                        if all(not s for _,s in ring):
                            break
            if frames:
                audio = np.concatenate(frames).flatten().astype(np.float32) / 32768.0
                audio = np.nan_to_num(audio)
                peak  = np.max(np.abs(audio))
                if peak > 10: audio = audio / peak * 0.95
                if len(audio) >= 1600:
                    segs, _ = whisper.transcribe(
                        audio, language="en",
                        initial_prompt=WHISPER_PROMPT,
                        vad_filter=True, beam_size=7,
                    )
                    text = " ".join(s.text for s in segs).strip()
                    if text and text.lower().strip() not in _HALLUCINATIONS:
                        _voice_q.put(text)
        except Exception as ex:
            ui_log(f"Voice: {ex}", "warn")
        finally:
            st.session_state.listening_active = False

    threading.Thread(target=_worker, daemon=True).start()

# ================================================================
# BROWSER AGENT CONTROLLER
# ================================================================
class BrowserAgentController:
    SIGNAL = "WAITING_FOR_USER:"

    def __init__(self, task):
        self._llm   = BrowserLLM(model=MODEL, api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
        self._task  = task
        self._agent = None
        self._done_q  = queue.Queue()
        self._input_q = queue.Queue()
        self._last_signal = ""
        self._loop = None

    def pause(self):
        if self._agent: self._agent.pause()
    def resume(self):
        if self._agent: self._agent.resume()
    def stop(self):
        if self._agent: self._agent.stop()
    def result_queue(self): return self._done_q
    def input_queue(self):  return self._input_q

    def provide_answer(self, raw_q, answer):
        if not self._agent or not self._loop: return
        async def _inject():
            self._agent.add_new_task(
                f'User answered "{raw_q}" with: "{answer}". '
                f'You are mid-form. Enter this value and continue from this point. '
                f'Do NOT restart. Do NOT navigate back.'
            )
            self._agent.resume()
        asyncio.run_coroutine_threadsafe(_inject(), self._loop)

    async def _on_step(self, agent):
        try:
            h = agent.state.history
            if not h or not h.history: return
            last_txt = " ".join(str(r) for r in (getattr(h.history[-1],"result",[]) or []))
        except Exception: return
        if self.SIGNAL not in last_txt: return
        raw_q = last_txt.split(self.SIGNAL,1)[1].split("\n")[0].strip()
        if raw_q == self._last_signal: return
        self._last_signal = raw_q
        agent.pause()
        self._input_q.put(raw_q)

    def _run(self):
        async def _main():
            self._loop = asyncio.get_event_loop()
            self._agent = Agent(
                task=self._task, llm=self._llm,
                browser=Browser(), max_steps=60,
                on_step_start=self._on_step,
            )
            result = await self._agent.run()
            self._done_q.put(("done", str(result)))
        try:
            asyncio.run(_main())
        except Exception as ex:
            self._done_q.put(("error", str(ex)))

    def start(self):
        t = threading.Thread(target=self._run, daemon=True, name="browser")
        t.start()
        return t

# ================================================================
# BROWSER TASK BUILDER
# ================================================================
def build_browser_task(task):
    facts = st.session_state.known_facts
    known = ""
    if facts:
        lines = [f"  - {KNOWN_SLOTS.get(k,k)}: {v}" for k,v in facts.items()]
        known = "\nKNOWN USER DATA (use directly, do NOT ask again):\n" + "\n".join(lines) + "\n"
    return (
        "You are a browser automation agent on Irembo (Rwanda e-government portal).\n"
        f"Your job: {task}\n{known}\n"
        "HOW TO REQUEST USER INPUT:\n"
        "Output EXACTLY: WAITING_FOR_USER: <specific question>\n"
        "Then STOP and wait. Do NOT click. Do NOT navigate.\n"
        "STEPS:\n"
        "1. Go to https://irembo.gov.rw/home/citizen/all_services\n"
        "2. Change language to English.\n"
        "3. Find the service and click Apply.\n"
        "4. Login (guest or account).\n"
        "5. Fill the form using KNOWN USER DATA where possible.\n"
        "6. Submit and report the reference number.\n"
        "RULES: Never guess data. Never restart. Never open new tab."
    )

# ================================================================
# PROCESS USER INPUT
# ================================================================
def process_input(text: str):
    if not text.strip(): return

    add_chat("user", text)
    st.session_state.convo_history.append({"role":"user","content":text})
    set_status("thinking")

    # If waiting for a browser answer
    if st.session_state.pending_answer and st.session_state.controller:
        raw_q = st.session_state.input_q_item or ""
        extract_facts(st.session_state.convo_history + [{"role":"user","content":text}])
        st.session_state.controller.provide_answer(raw_q, text)
        add_chat("system", f"✅ Answer forwarded to browser for: {raw_q}")
        ui_log(f"Provided answer for '{raw_q}': {text}")
        st.session_state.pending_answer = False
        st.session_state.input_q_item   = None
        set_status("browsing")
        return

    # Normal conversation
    action      = convo_call(st.session_state.convo_history)
    if not isinstance(action, dict):
        action = {"action":"clarify","message":str(action)}
    action_type = action.get("action","clarify")
    message     = action.get("message","")

    if message:
        add_chat("bot", message)
        st.session_state.convo_history.append({"role":"assistant","content":message})
        threading.Thread(target=speak, args=(message,), daemon=True).start()

    if action_type == "start_task":
        confirmed = action.get("task", text)
        st.session_state.confirmed_task = confirmed
        extract_facts(st.session_state.convo_history)
        _launch_browser(confirmed)
    elif action_type in ("done","error"):
        set_status("done" if action_type=="done" else "idle")
        set_step(3)
    elif action_type == "clarify":
        set_status("idle")
        set_step(1)

def _launch_browser(task):
    ctrl = BrowserAgentController(build_browser_task(task))
    st.session_state.controller    = ctrl
    st.session_state.agent_running = True
    st.session_state.agent_thread  = ctrl.start()
    set_status("browsing")
    set_step(2)
    add_chat("system","🌐 Browser agent launched — working on your request…")
    ui_log("Browser agent started")

# ================================================================
# POLL BROWSER QUEUES
# ================================================================
def poll_browser():
    ctrl = st.session_state.controller
    if not ctrl: return

    # Done?
    try:
        _, payload = ctrl.result_queue().get_nowait()
        st.session_state.agent_running = False
        st.session_state.convo_history.append({
            "role":"user","content":f"Browser finished:\n{payload}"
        })
        action  = convo_call(st.session_state.convo_history)
        message = action.get("message", payload)
        add_chat("bot", message)
        st.session_state.convo_history.append({"role":"assistant","content":message})
        threading.Thread(target=speak, args=(message,), daemon=True).start()
        st.session_state.done_result = payload
        set_status("done")
        set_step(3)
        ui_log(f"Done: {payload[:80]}")
        return
    except queue.Empty:
        pass

    # Needs input?
    try:
        raw_q = ctrl.input_queue().get_nowait()
        if raw_q != st.session_state.input_q_item:
            st.session_state.input_q_item  = raw_q
            st.session_state.pending_answer = True

            # Try auto-resolve
            cached = resolve_question(raw_q)
            if cached:
                add_chat("system", f"🔄 Auto-filling from known data: {raw_q}")
                ctrl.provide_answer(raw_q, cached)
                st.session_state.pending_answer = False
                st.session_state.input_q_item   = None
                ui_log(f"Auto-answered '{raw_q}' → {cached}")
                return

            # Ask user
            st.session_state.convo_history.append({
                "role":"user",
                "content":f"The browser needs: '{raw_q}'. Rephrase as a warm natural question."
            })
            action    = convo_call(st.session_state.convo_history)
            rephrased = action.get("message", raw_q)
            add_chat("bot", rephrased)
            st.session_state.convo_history.append({"role":"assistant","content":rephrased})
            threading.Thread(target=speak, args=(rephrased,), daemon=True).start()
            set_status("listening")
    except queue.Empty:
        pass

# ================================================================
# RENDER HELPERS
# ================================================================
def render_header():
    st.markdown("""
    <div class="irembo-header">
        <div class="irembo-flag">🇷🇼</div>
        <div>
            <h1>Irembo AI Assistant</h1>
            <p>Rwanda e-Government Portal · Intelligent Service Agent</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

def render_status():
    s = st.session_state.agent_status
    ico, label, cls = STATUS_META.get(s,("⚪",s.title(),"status-idle"))
    st.markdown(
        f'<div class="status-badge {cls}"><span>{ico}</span><span>{label}</span></div>',
        unsafe_allow_html=True
    )

def render_steps():
    step  = st.session_state.current_step
    parts = []
    for i,name in enumerate(STEPS):
        cls = "step-done" if i<step else ("step-active" if i==step else "")
        parts.append(f'<div class="step-item {cls}">{name}</div>')
    st.markdown(f'<div class="step-track">{"".join(parts)}</div>', unsafe_allow_html=True)

def render_chat():
    history = st.session_state.chat_history
    if not history:
        st.markdown(
            '<div style="text-align:center;padding:40px;color:#6B7A9A;font-size:0.9rem;">'
            '👋 Say hello or type below to get started</div>',
            unsafe_allow_html=True
        )
        return
    bubbles = []
    for msg in history:
        text = msg["text"].replace("<","&lt;").replace(">","&gt;")
        if msg["role"] == "user":
            bubbles.append(
                f'<div style="display:flex;justify-content:flex-end;">'
                f'<div class="bubble bubble-user">'
                f'<div class="bubble-label">You</div>{text}</div></div>'
            )
        elif msg["role"] == "bot":
            bubbles.append(
                f'<div style="display:flex;justify-content:flex-start;">'
                f'<div class="bubble bubble-bot">'
                f'<div class="bubble-label">🤖 Irembo Assistant</div>{text}</div></div>'
            )
        else:
            bubbles.append(f'<div class="bubble bubble-system">{text}</div>')
    st.markdown(f'<div class="chat-wrap">{"".join(bubbles)}</div>', unsafe_allow_html=True)

def render_facts():
    facts = st.session_state.known_facts
    if not facts:
        st.markdown('<div style="color:#6B7A9A;font-size:0.85rem;padding:8px 0;">No data collected yet.</div>',unsafe_allow_html=True)
        return
    rows = "".join(
        f'<div class="fact-row">'
        f'<span class="fact-key">{KNOWN_SLOTS.get(k,k)}</span>'
        f'<span class="fact-value">{v}</span></div>'
        for k,v in facts.items()
    )
    st.markdown(rows, unsafe_allow_html=True)

def render_logs():
    logs = st.session_state.logs[-30:]
    if not logs:
        st.markdown('<div class="log-panel">No logs yet…</div>', unsafe_allow_html=True)
        return
    lines = []
    for e in reversed(logs):
        cls = "log-warn" if e["level"]=="warn" else ("log-err" if e["level"]=="error" else "")
        msg = e["msg"].replace("<","&lt;").replace(">","&gt;")
        lines.append(f'<span class="log-ts">[{e["ts"]}]</span> <span class="{cls}">{msg}</span>')
    st.markdown(f'<div class="log-panel">{"<br>".join(lines)}</div>', unsafe_allow_html=True)

# ================================================================
# LAYOUT
# ================================================================
render_header()

# ── SIDEBAR ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏛️ Irembo AI")
    st.markdown("---")
    render_status()
    st.markdown("<br>", unsafe_allow_html=True)
    render_steps()
    st.markdown("---")

    st.markdown("### ⚡ Quick Services")
    services = [
        ("📄","Birth Certificate"),
        ("💍","Marriage Certificate"),
        ("🚗","Driving Licence"),
        ("🏠","Land Title"),
        ("🪪","National ID Replacement"),
    ]
    for ico, svc in services:
        if st.button(f"{ico} {svc}", key=f"svc_{svc}", use_container_width=True):
            process_input(f"I want to apply for a {svc}")
            st.rerun()

    st.markdown("---")
    st.markdown("### 🗂️ Collected Info")
    render_facts()

    st.markdown("---")
    if st.session_state.agent_running:
        st.markdown("### ⚙️ Browser Controls")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("⏸ Pause", use_container_width=True):
                if st.session_state.controller:
                    st.session_state.controller.pause()
                set_status("paused")
                add_chat("system","⏸️ Task paused.")
                st.rerun()
        with c2:
            if st.button("▶ Resume", use_container_width=True):
                if st.session_state.controller:
                    st.session_state.controller.resume()
                set_status("browsing")
                add_chat("system","▶️ Task resumed.")
                st.rerun()
        if st.button("⏹ Stop Task", use_container_width=True):
            if st.session_state.controller:
                st.session_state.controller.stop()
            st.session_state.agent_running = False
            set_status("idle")
            add_chat("system","⏹️ Task stopped.")
            st.rerun()

    st.markdown("---")
    if st.button("🔄 New Session", use_container_width=True):
        for k in list(st.session_state.keys()): del st.session_state[k]
        st.rerun()

# ── MAIN ─────────────────────────────────────────────────────────
col_chat, col_info = st.columns([3, 1], gap="large")

with col_chat:
    st.markdown('<div class="info-card" style="min-height:460px;"><h4>💬 Conversation</h4>', unsafe_allow_html=True)
    render_chat()
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    hint = "Type your answer…" if st.session_state.pending_answer else "Type a message or press 🎙 to speak…"

    tc, mc, sc = st.columns([7,1,1])
    with tc:
        user_text = st.text_input("Message", label_visibility="collapsed",
                                   placeholder=hint, key="text_box")
    with mc:
        mic_btn  = st.button("🎙", help="Voice input", use_container_width=True)
    with sc:
        send_btn = st.button("Send ➤", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if (send_btn or user_text) and user_text and user_text != st.session_state["_last_text"]:
        st.session_state["_last_text"] = user_text
        process_input(user_text)
        st.rerun()

    if mic_btn and not st.session_state.listening_active:
        set_status("listening")
        start_voice_capture()
        add_chat("system","🎙️ Listening… speak now")
        st.rerun()

with col_info:
    if st.session_state.confirmed_task:
        st.markdown(
            '<div class="info-card"><h4>🌐 Active Task</h4>'
            f'<p style="font-size:0.83rem;line-height:1.5;color:#0A1628;">'
            f'{st.session_state.confirmed_task[:200]}'
            f'{"…" if len(st.session_state.confirmed_task)>200 else ""}'
            f'</p></div>',
            unsafe_allow_html=True
        )

    if st.session_state.done_result:
        st.markdown(
            '<div class="info-card" style="border-left:4px solid #20B254;"><h4>✅ Result</h4>'
            f'<p style="font-size:0.82rem;line-height:1.5;color:#0A1628;">'
            f'{st.session_state.done_result[:300]}</p></div>',
            unsafe_allow_html=True
        )

    if st.session_state.listening_active:
        st.markdown(
            '<div class="info-card" style="border-left:4px solid #1565C0;text-align:center;">'
            '<div style="font-size:2.5rem;margin:8px 0;">🎙️</div>'
            '<div style="color:#1565C0;font-weight:600;">Listening…</div>'
            '<div style="color:#6B7A9A;font-size:0.78rem;margin-top:4px;">Speak now, pause to finish</div>'
            '</div>',
            unsafe_allow_html=True
        )

    if st.session_state.pending_answer and st.session_state.input_q_item:
        st.markdown(
            '<div class="info-card" style="border-left:4px solid #FAD12B;"><h4>⏳ Browser Waiting</h4>'
            f'<p style="font-size:0.83rem;color:#0A1628;">{st.session_state.input_q_item}</p></div>',
            unsafe_allow_html=True
        )

    with st.expander("🔧 Debug Logs", expanded=False):
        render_logs()

# ================================================================
# POLLING — runs on every rerun
# ================================================================
poll_browser()

# Drain voice queue
try:
    vtext = _voice_q.get_nowait()
    if vtext:
        process_input(vtext)
        st.rerun()
except queue.Empty:
    pass

# Auto-rerun while active
if st.session_state.agent_running or st.session_state.listening_active:
    time.sleep(0.5)
    st.rerun()