"""
Irembo Voice Assistant — FastAPI Backend
Wraps main.py pipeline with a UI-aware conversation loop.

Key fixes vs v1:
- speak() is monkey-patched so ALL assistant text goes to the UI via WebSocket
- conversation_loop() is replaced with ui_conversation_loop() that uses a
  thread-safe answer queue instead of voice_q (microphone)
- Frontend no longer double-echoes user messages
- convo_call() responses always reach the UI before TTS
"""

import asyncio
import json
import queue
import threading
import time
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Pipeline import ──────────────────────────────────────────────────────────
try:
    import main as _main_module
    from main import (
        classify_command,
        convo_call,
        convo_acknowledge,
        build_browser_task,
        BrowserAgentController,
        KnownFacts,
        extract_facts_from_history,
        resolve_question,
        rephrase_question,
        narrate_result,
    )
    PIPELINE_AVAILABLE = True
    print("[server] Pipeline imported OK")
except ImportError as e:
    print(f"[server] WARNING — could not import pipeline: {e}")
    PIPELINE_AVAILABLE = False


# ════════════════════════════════════════════════════════════════════════════
# EVENT BUS
# ════════════════════════════════════════════════════════════════════════════
class EventBus:
    def __init__(self):
        self._clients: list[asyncio.Queue] = []
        self._lock = threading.Lock()

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        with self._lock:
            self._clients.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue):
        with self._lock:
            try: self._clients.remove(q)
            except ValueError: pass

    def emit(self, event: dict):
        with self._lock:
            clients = list(self._clients)
        for q in clients:
            try: q.put_nowait(event)
            except asyncio.QueueFull: pass


bus = EventBus()

def emit(event_type: str, **payload):
    bus.emit({"type": event_type, **payload})


# ════════════════════════════════════════════════════════════════════════════
# MONKEY-PATCH speak() — all assistant speech → WebSocket + optional TTS
# ════════════════════════════════════════════════════════════════════════════
def _ui_speak(text: str):
    print(f"\n🤖 {text}")
    emit("assistant_speak", text=text)
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        voices = engine.getProperty("voices")
        if voices and len(voices) > 1:
            engine.setProperty("voice", voices[1].id)
        engine.say(text)
        engine.runAndWait()
        del engine
    except Exception as e:
        print(f"[TTS] {e}")

if PIPELINE_AVAILABLE:
    _main_module.speak = _ui_speak


# ════════════════════════════════════════════════════════════════════════════
# UI ANSWER QUEUE — typed/spoken answers from the frontend
# ════════════════════════════════════════════════════════════════════════════
_ui_answer_q: queue.Queue = queue.Queue()


def ui_listen_for_answer() -> str:
    """Block until the user sends an answer via POST /utterance."""
    while not _ui_answer_q.empty():
        try: _ui_answer_q.get_nowait()
        except: pass
    print("   [Waiting for UI answer...]")
    return _ui_answer_q.get()


# ════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ════════════════════════════════════════════════════════════════════════════
class SessionState:
    IDLE       = "idle"
    CLARIFYING = "clarifying"   # asking user for task details
    PROCESSING = "processing"   # calling LLM
    BROWSER    = "browser_running"
    WAITING    = "waiting_for_input"  # browser needs a form field value
    PAUSED     = "paused"
    DONE       = "done"
    ERROR      = "error"

    def __init__(self):
        self.status               = self.IDLE
        self.controller: Optional[BrowserAgentController] = None
        self.convo_history: list  = []
        self.facts: Optional[KnownFacts] = None
        self._task_thread: Optional[threading.Thread] = None
        self.is_paused            = False
        self._pending_question    = ""

    def reset(self):
        self.status            = self.IDLE
        self.controller        = None
        self.convo_history     = []
        self.facts             = None
        self.is_paused         = False
        self._pending_question = ""
        while not _ui_answer_q.empty():
            try: _ui_answer_q.get_nowait()
            except: pass


session = SessionState()


# ════════════════════════════════════════════════════════════════════════════
# UI-AWARE CONVERSATION LOOP
# Replaces main.conversation_loop() — answers come from the UI, not the mic
# ════════════════════════════════════════════════════════════════════════════
def ui_conversation_loop(convo_history: list) -> Optional[str]:
    """
    Clarifies intent through the UI chat.
    Returns the confirmed task string, or None if flow ended early.
    """
    while True:
        session.status = SessionState.PROCESSING
        emit("status", value=session.status)

        action = convo_call(convo_history)

        if not isinstance(action, dict):
            action = {"action": "clarify", "message": str(action)}

        action_type = action.get("action", "clarify")
        message     = action.get("message", "")

        if message:
            _ui_speak(message)
            convo_history.append({"role": "assistant", "content": message})

        if action_type in ("clarify", "ask_user"):
            # Need more info — wait for user reply
            session.status = SessionState.CLARIFYING
            emit("status", value=session.status)
            answer = ui_listen_for_answer()
            if answer == "__stop__":
                return None
            emit("user_utterance", text=answer)
            convo_history.append({"role": "user", "content": answer})

        elif action_type == "start_task":
            return action.get("task", convo_history[0]["content"])

        elif action_type in ("error", "done"):
            return None

        # narrate / status — loop again so LLM can decide next step


# ════════════════════════════════════════════════════════════════════════════
# FASTAPI APP
# ════════════════════════════════════════════════════════════════════════════
@asynccontextmanager
async def lifespan(app: FastAPI):
    if PIPELINE_AVAILABLE:
        def _greet():
            time.sleep(0.6)
            startup_h: list = []
            convo_acknowledge(
                "Greet the user warmly. Two sentences max: introduce yourself as the Irembo voice assistant and mention they can type or speak their request.",
                startup_h,
            )
        threading.Thread(target=_greet, daemon=True).start()
    yield


app = FastAPI(title="Irembo Voice Assistant", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── WebSocket ────────────────────────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    q = bus.subscribe()
    emit("status", value=session.status)
    try:
        while True:
            try:
                event = q.get_nowait()
                await ws.send_json(event)
                continue
            except asyncio.QueueEmpty:
                pass
            await asyncio.sleep(0.02)
    except WebSocketDisconnect:
        bus.unsubscribe(q)


# ── Models ───────────────────────────────────────────────────────────────────
class UserInput(BaseModel):
    text: str

class AnswerInput(BaseModel):
    answer: str


# ── GET /status ───────────────────────────────────────────────────────────────
@app.get("/status")
def get_status():
    return {
        "status": session.status,
        "facts":  session.facts.summary() if session.facts else None,
    }


# ── POST /utterance ───────────────────────────────────────────────────────────
@app.post("/utterance")
def post_utterance(body: UserInput):
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "Empty utterance")

    # Always echo to UI first
    emit("user_utterance", text=text)

    cmd = classify_command(text) if PIPELINE_AVAILABLE else None

    if cmd == "exit":
        _handle_exit()
        return {"ok": True}

    # Mid-browser commands
    if session.status in (SessionState.BROWSER, SessionState.PAUSED):
        _handle_mid_task_utterance(text, cmd)
        return {"ok": True}

    # During clarification — feed into the answer queue
    if session.status == SessionState.CLARIFYING:
        _ui_answer_q.put(text)
        return {"ok": True}

    # New request
    if session.status in (SessionState.IDLE, SessionState.DONE, SessionState.ERROR):
        session.reset()
        session.status = SessionState.PROCESSING
        emit("status", value=session.status)
        t = threading.Thread(target=_run_handle_request, args=(text,), daemon=True)
        t.start()
        session._task_thread = t
        return {"ok": True}

    # Fallback
    _ui_answer_q.put(text)
    return {"ok": True}


# ── POST /answer  (browser form field answer) ─────────────────────────────────
@app.post("/answer")
def post_answer(body: AnswerInput):
    if session.status != SessionState.WAITING:
        raise HTTPException(400, "Not currently waiting for an answer")
    if not session.controller:
        raise HTTPException(400, "No active browser controller")

    answer = body.answer.strip()
    emit("user_utterance", text=answer)

    def _provide():
        raw_q = session._pending_question
        if PIPELINE_AVAILABLE:
            convo_acknowledge(
                f"User answered '{raw_q}' with '{answer}'. One short sentence acknowledgement.",
                session.convo_history,
            )
            if session.facts:
                extract_facts_from_history(
                    session.convo_history + [{"role": "user", "content": answer}],
                    session.facts,
                )
            session.controller.provide_answer(raw_q, answer)
        session.is_paused = False
        session.status    = SessionState.BROWSER
        emit("status", value=session.status)

    threading.Thread(target=_provide, daemon=True).start()
    return {"ok": True}


# ── POST /pause /resume /stop ──────────────────────────────────────────────────
@app.post("/pause")
def pause_task():
    if session.controller:
        session.controller.pause()
        session.is_paused = True
        session.status    = SessionState.PAUSED
        emit("status", value=session.status)
        threading.Thread(
            target=convo_acknowledge,
            args=("Paused. One sentence: tell user to say resume when ready.", session.convo_history),
            daemon=True,
        ).start()
    return {"ok": True}


@app.post("/resume")
def resume_task():
    if session.controller and session.is_paused:
        session.controller.resume()
        session.is_paused = False
        session.status    = SessionState.BROWSER
        emit("status", value=session.status)
        threading.Thread(
            target=convo_acknowledge,
            args=("Resuming now. One sentence only.", session.convo_history),
            daemon=True,
        ).start()
    return {"ok": True}


@app.post("/stop")
def stop_task():
    if session.controller:
        session.controller.stop()
    _ui_answer_q.put("__stop__")   # unblock any waiting ui_listen_for_answer()
    session.status = SessionState.IDLE
    emit("status", value=session.status)
    return {"ok": True}


@app.get("/history")
def get_history():
    return {"history": session.convo_history}


# ════════════════════════════════════════════════════════════════════════════
# BACKGROUND TASK RUNNER
# ════════════════════════════════════════════════════════════════════════════
def _run_handle_request(initial_utterance: str):
    try:
        session.convo_history = [{"role": "user", "content": initial_utterance}]

        # ── MOCK MODE (no pipeline) ──────────────────────────────────────
        if not PIPELINE_AVAILABLE:
            _ui_speak("Hi! I'm your Irembo assistant. What service do you need?")
            session.status = SessionState.CLARIFYING
            emit("status", value=session.status)
            answer = ui_listen_for_answer()
            _ui_speak(f"Got it, I'll help you with that. Starting the browser now.")
            session.status = SessionState.DONE
            emit("status", value=session.status)
            return

        # ── PHASE 1: Clarification ───────────────────────────────────────
        confirmed_task = ui_conversation_loop(session.convo_history)

        if not confirmed_task:
            session.status = SessionState.IDLE
            emit("status", value=session.status)
            return

        # ── Extract facts gathered during conversation ────────────────────
        session.facts = KnownFacts()
        extract_facts_from_history(session.convo_history, session.facts)
        if session.facts.all_known():
            emit("facts_updated", facts=session.facts.summary())

        # ── PHASE 2: Browser execution ────────────────────────────────────
        from browser_use import Browser
        browser      = Browser()
        browser_task = build_browser_task(confirmed_task, session.facts)
        controller   = BrowserAgentController(browser_task, browser, session.convo_history)
        session.controller = controller
        agent_thread = controller.start()

        session.status = SessionState.BROWSER
        emit("status", value=session.status)

        convo_acknowledge(
            "Browser is now running. Tell the user in one sentence you are filling the form.",
            session.convo_history,
        )

        done_q  = controller.result_queue()
        input_q = controller.input_request_queue()

        while True:
            # Done?
            try:
                _, payload = done_q.get(timeout=0.3)
                narrate_result(payload, session.convo_history)
                session.status = SessionState.DONE
                emit("status", value=session.status)
                break
            except queue.Empty:
                pass

            # Browser needs a form field from the user?
            try:
                raw_q = input_q.get_nowait()

                # Try known facts first
                cached = resolve_question(raw_q, session.facts)
                if cached is not None:
                    convo_acknowledge(
                        f"Already know the answer to '{raw_q}'. One sentence: using it now.",
                        session.convo_history,
                    )
                    controller.provide_answer(raw_q, cached)
                    continue

                # Ask the user via modal
                session._pending_question = raw_q
                rephrase_question(raw_q, session.convo_history)
                session.status = SessionState.WAITING
                emit("status", value=session.status)
                emit("browser_question", question=raw_q)

                # Block until POST /answer flips status back
                while session.status == SessionState.WAITING:
                    time.sleep(0.2)
                continue

            except queue.Empty:
                pass

            time.sleep(0.3)

        agent_thread.join(timeout=5)

    except Exception as e:
        print(f"[_run_handle_request] ERROR: {e}")
        import traceback; traceback.print_exc()
        _ui_speak(f"Something went wrong: {str(e)[:120]}")
        session.status = SessionState.ERROR
        emit("status", value=session.status)


# ════════════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════════════
def _handle_mid_task_utterance(text: str, cmd: Optional[str]):
    if cmd == "pause":
        pause_task()
    elif cmd == "resume":
        resume_task()
    elif cmd == "stop":
        stop_task()
    else:
        if PIPELINE_AVAILABLE:
            session.convo_history.append({"role": "user", "content": text})
            action = convo_call(session.convo_history)
            msg    = action.get("message", "")
            if msg:
                session.convo_history.append({"role": "assistant", "content": msg})
                _ui_speak(msg)


def _handle_exit():
    if session.controller:
        session.controller.stop()
    _ui_answer_q.put("__stop__")
    session.status = SessionState.IDLE
    emit("status", value=session.status)
    if PIPELINE_AVAILABLE:
        farewell_h = [{"role": "user", "content": "User is exiting."}]
        convo_acknowledge("Say goodbye in one sentence.", farewell_h)