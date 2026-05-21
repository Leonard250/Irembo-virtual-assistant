import os
import asyncio
import threading
import queue
import collections
import time
import json
import math

import pyttsx3
from faster_whisper import WhisperModel
import sounddevice as sd
import numpy as np
import webrtcvad
from anthropic import Anthropic
from dotenv import load_dotenv
from browser_use import Agent, Browser, ChatAnthropic as BrowserLLM

load_dotenv()
LLM_API_KEY  = os.getenv("LLM_API_KEY")
LLM_BASE_URL = "https://ai-gateway.andrew.cmu.edu"
MODEL        = "claude-sonnet-4-20250514-v1:0"
gpt_model    = "gpt-5.4-nano"


# ================================================================
# AUDIO FEEDBACK — instant beep so user knows they were heard
# ================================================================
def _play_beep(frequency=880, duration=0.12, volume=0.4):
    """Play a short confirmation beep without pyttsx3 (non-blocking-friendly)."""
    try:
        samplerate = 22050
        t = np.linspace(0, duration, int(samplerate * duration), endpoint=False)
        wave = (volume * np.sin(2 * math.pi * frequency * t)).astype(np.float32)
        sd.play(wave, samplerate)
        sd.wait()
    except Exception:
        pass  # Beep is best-effort — never crash over it


# ================================================================
# THINKING INDICATOR — prints + speaks a brief "processing" cue
# ================================================================
_thinking_thread: threading.Thread | None = None
_thinking_stop   = threading.Event()

def _thinking_dots():
    """Print animated dots to console while waiting for AI/browser."""
    symbols = ["⏳", "⌛"]
    i = 0
    while not _thinking_stop.is_set():
        print(f"\r   {symbols[i % 2]} Processing{'.' * (i % 4 + 1)}   ", end="", flush=True)
        i += 1
        time.sleep(0.5)
    print("\r" + " " * 40 + "\r", end="", flush=True)  # clear line

def start_thinking():
    global _thinking_thread, _thinking_stop
    _thinking_stop.clear()
    _thinking_thread = threading.Thread(target=_thinking_dots, daemon=True)
    _thinking_thread.start()

def stop_thinking():
    global _thinking_thread
    _thinking_stop.set()
    if _thinking_thread:
        _thinking_thread.join(timeout=1)
        _thinking_thread = None


# ================================================================
# LISTENING GATE
# ================================================================
LISTENING_ENABLED = True
_listening_lock   = threading.Lock()

def set_listening(enabled: bool):
    global LISTENING_ENABLED
    with _listening_lock:
        LISTENING_ENABLED = enabled


# ================================================================
# TTS
# ================================================================
def speak(text: str):
    print(f"\n🤖 {text}")
    set_listening(False)
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        voices = engine.getProperty("voices")
        if voices and len(voices) > 1:
            engine.setProperty("voice", voices[1].id)
        engine.say(text)
        engine.runAndWait()
        del engine
    except Exception as e:
        print(f"[TTS error] {e}")
    finally:
        time.sleep(0.4)
        set_listening(True)


# ================================================================
# VOICE LISTENER
# ================================================================
# FIX 1: WhisperModel — use "base" or "medium" with safe compute settings.
# If you still get ctranslate2 errors, try: compute_type="float32"
try:
    _whisper = WhisperModel("medium", device="cpu", compute_type="int8")
except Exception:
    # Fallback to float32 if int8 quantization is not supported on this build
    _whisper = WhisperModel("medium", device="cpu", compute_type="float32")

_vad = webrtcvad.Vad(0)
voice_q: queue.Queue = queue.Queue()

# FIX 2: WHISPER_PROMPT must be a plain string, NOT a tuple.
# Your original code had a trailing comma after "Jali " which accidentally
# created a Python tuple instead of a concatenated string.
WHISPER_PROMPT = (
    "Irembo, national ID, NID, OTP, one-time password, Rwanda, Kigali, "
    "Gasabo, Kicukiro, Nyarugenge, birth certificate, application, "
    "driving licence, marriage certificate, apply, resume, pause, stop, exit, "
    "Jali, Gatsata, reference number, phone number, citizen"
)

_HALLUCINATIONS = {
    "", ".", "thank you.", "thanks for watching.", "you", "you.",
    "thank you", "thanks", "bye", "bye.", "okay.", "okay",
    "subscribe.", "please subscribe.", "...", ". . .", "subtitles by", "number", "registration number"
}


def _record_until_silence(samplerate=16000, frame_ms=30, silence_ms=1000):
    frame_size  = int(samplerate * frame_ms / 1000)
    silence_cap = int(silence_ms / frame_ms)
    ring   = collections.deque(maxlen=silence_cap)
    frames = []
    active = False
    print("🎤 Listening...")
    with sd.InputStream(samplerate=samplerate, channels=1,
                        dtype="int16", blocksize=frame_size) as stream:
        while True:
            chunk, _ = stream.read(frame_size)
            is_speech = _vad.is_speech(chunk.tobytes(), samplerate)
            if not active:
                ring.append((chunk, is_speech))
                if sum(s for _, s in ring) > 0.5 * ring.maxlen:
                    active = True
                    frames.extend(f for f, _ in ring)
                    ring.clear()
            else:
                frames.append(chunk)
                ring.append((chunk, is_speech))
                if all(not s for _, s in ring):
                    break
    if not frames:
        return None
    audio = np.concatenate(frames).flatten().astype(np.float32) / 32768.0
    audio = np.nan_to_num(audio)
    peak = np.max(np.abs(audio))
    if peak > 10:
        audio = audio / peak * 0.95
    return audio if len(audio) >= 1600 else None


def _voice_worker():
    while True:
        with _listening_lock:
            enabled = LISTENING_ENABLED
        if not enabled:
            time.sleep(0.1)
            continue
        audio = _record_until_silence()
        if audio is None:
            continue
        try:
            # FIX 3: Use beam_size=5 (the safe default) instead of 7.
            # FIX 4: Pass initial_prompt as a plain string (fixed above in WHISPER_PROMPT).
            # FIX 5: Add word_timestamps=False to avoid extra argument conflicts.
            # FIX 6: Wrap segment iteration defensively — transcribe returns a generator;
            #         consuming it outside the try block could hide errors.
            segments, _ = _whisper.transcribe(
                audio,
                language="en",
                initial_prompt=WHISPER_PROMPT,
                vad_filter=True,
                beam_size=5,
                word_timestamps=False,
            )
            # Consume the generator inside the try so any lazy decode errors are caught
            text = " ".join(seg.text for seg in segments).strip()
        except Exception as e:
            print(f"[Whisper error] {e}")
            continue
        if text and text.lower().strip() not in _HALLUCINATIONS:
            print(f"   You said: {text}")
            voice_q.put(text)


threading.Thread(target=_voice_worker, daemon=True, name="voice").start()


def listen_for_answer() -> str:
    while not voice_q.empty():
        voice_q.get_nowait()
    print("   [Waiting for your answer...]")
    return voice_q.get()


def classify_command(text: str):
    t = text.lower()
    if any(w in t for w in ("pause", "hold on", "wait", "hold your horses")):  return "pause"
    if any(w in t for w in ("resume", "continue", "go")):                      return "resume"
    if any(w in t for w in ("stop", "cancel", "abort")):                       return "stop"
    if any(w in t for w in ("exit", "quit", "goodbye", "bye")):                return "exit"
    return None


# ================================================================
# CONVO AGENT — every spoken word goes through here
# ================================================================
_convo_client = Anthropic(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

CONVERSATION_SYSTEM = """
You are ConvoAgent — a voice assistant for Irembo, Rwanda's e-government portal.
You are the ONLY voice the user hears.

BREVITY IS YOUR MOST IMPORTANT RULE:
- Every "message" field MUST be 1-2 short sentences MAX. No exceptions.
- Never repeat information already stated.
- Never greet again mid-conversation.
- Never explain what you are about to do — just do it.
- No filler phrases: drop "Of course!", "Sure!", "Absolutely!", "Great!", "No problem!" entirely.
- Ask for ONE piece of information per message. Nothing else.
- Confirmations must be one sentence only e.g. "Got it." or "On it."
- Error messages: state the problem in one sentence, solution in one sentence.

You always respond in JSON with one of these shapes:

1. {"action": "clarify", "message": "<one short question only>"}
2. {"action": "start_task", "message": "<one sentence max>", "task": "<browser instruction>"}
3. {"action": "ask_user", "message": "<one short question only>"}
4. {"action": "narrate", "message": "<one or two sentences max>"}
5. {"action": "done", "message": "<one or two sentences with reference number if available>"}
6. {"action": "error", "message": "<one sentence problem, one sentence fix>"}
7. {"action": "status", "message": "<one sentence only>"}

OTHER RULES:
- Collect ALL required info BEFORE starting the browser, one field at a time.
- Never output anything outside the JSON object.
- English only.
"""


# ================================================================
# RAG
# ================================================================
def load_supporting_doc(path="supporting_document.txt"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "the supporting document for conversational RAG was not found."

def chunk_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def retrieve_relevant_chunks(query, chunks, k=3):
    query = query.lower()
    scored = []
    for chunk in chunks:
        score = sum(word in chunk.lower() for word in query.split())
        scored.append((score, chunk))
    scored.sort(reverse=True, key=lambda x: x[0])
    return [c for _, c in scored[:k]]

SUPPORTING_DOC = load_supporting_doc()
DOC_CHUNKS     = chunk_text(SUPPORTING_DOC)

def get_rag_context(query: str) -> str:
    chunks = retrieve_relevant_chunks(query, DOC_CHUNKS)
    return "\n\n".join(chunks)


# ================================================================
# convo_call — always returns a dict, never a raw string
# ================================================================
def convo_call(messages: list) -> dict:
    """
    Single entry point for ALL agent responses.
    Every spoken word in the application flows through here.
    Always returns a dict with at least {"action": ..., "message": ...}.
    """
    latest_user_msg = ""
    for m in reversed(messages):
        if m["role"] == "user":
            latest_user_msg = m["content"]
            break

    rag_context = get_rag_context(latest_user_msg)

    system_with_rag = CONVERSATION_SYSTEM + f"""

Additional knowledge from internal documents:
{rag_context}

Instructions:
- Use this knowledge if relevant to improve your answers.
- Do NOT repeat it verbatim.
- Do NOT mention "document" or "context".
"""

    response = _convo_client.messages.create(
        model=MODEL,
        max_tokens=512,
        system=system_with_rag,
        messages=messages,
    )

    raw = response.content[0].text.strip()
    print(f"[ConvoAgent] {raw}")
    print("call response", response)

    # Strip markdown code fences if present (e.g. ```json ... ```)
    cleaned = raw
    if cleaned.startswith("```"):
        parts = cleaned.split("```")
        if len(parts) >= 2:
            cleaned = parts[1]
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:]
            cleaned = cleaned.strip()

    try:
        result = json.loads(cleaned)
        if isinstance(result, dict):
            return result
        return {"action": "status", "message": str(result)}
    except (json.JSONDecodeError, ValueError):
        return {"action": "clarify", "message": raw}


def convo_speak(trigger: str, convo_history: list) -> str:
    """
    Ask ConvoAgent to produce a spoken message for any system event
    described by `trigger`, append both sides to history, and speak it.
    Returns the spoken message string.
    """
    convo_history.append({"role": "user", "content": trigger})
    action = convo_call(convo_history)
    message = action.get("message", "")
    if message:
        convo_history.append({"role": "assistant", "content": message})
        speak(message)
    return message


def conversation_loop(convo_history: list) -> str | None:
    """
    Clarifies the user's intent through dialogue.
    The first user message must already be in convo_history.
    Returns the confirmed task string, or None if the flow ended early.
    """
    while True:
        action = convo_call(convo_history)

        if not isinstance(action, dict):
            action = {"action": "clarify", "message": str(action)}

        action_type = action.get("action", "clarify")

        if action_type == "clarify":
            message = action.get("message", "")
            if message:
                speak(message)
                convo_history.append({"role": "assistant", "content": message})
            answer = listen_for_answer()
            convo_history.append({"role": "user", "content": answer})

        elif action_type == "start_task":
            message = action.get("message", "")
            if message:
                speak(message)
                convo_history.append({"role": "assistant", "content": message})
            return action.get("task", convo_history[0]["content"])

        elif action_type in ("error", "done"):
            message = action.get("message", "")
            if message:
                speak(message)
                convo_history.append({"role": "assistant", "content": message})
            return None

        else:
            message = action.get("message", "")
            if message:
                speak(message)
                convo_history.append({"role": "assistant", "content": message})

            if action_type == "ask_user":
                answer = listen_for_answer()
                convo_history.append({"role": "user", "content": answer})
            else:
                fallback = convo_speak(
                    "The system is about to start the browser task. "
                    "Please tell the user in a friendly way that you are on it.",
                    convo_history,
                )
                return convo_history[0]["content"]


# ================================================================
# BROWSER AGENT CONTROLLER
# ================================================================
class BrowserAgentController:

    SIGNAL = "WAITING_FOR_USER:"

    def __init__(self, task: str, browser, convo_history: list):
        self._llm = BrowserLLM(
            model=MODEL,
            api_key=LLM_API_KEY,
            base_url=LLM_BASE_URL,
        )
        self._task            = task
        self._browser         = browser
        self._agent           = None
        self._done_q          = queue.Queue()
        self._input_request_q = queue.Queue()
        self._convo_history   = convo_history
        self._last_handled_signal: str = ""
        self._agent_loop: asyncio.AbstractEventLoop | None = None

    def pause(self):
        if self._agent: self._agent.pause()

    def resume(self):
        if self._agent: self._agent.resume()

    def stop(self):
        if self._agent: self._agent.stop()

    def result_queue(self):
        return self._done_q

    def input_request_queue(self):
        return self._input_request_q

    def provide_answer(self, raw_question: str, answer: str):
        self._convo_history.append({
            "role": "user",
            "content": f"[Browser asked] {raw_question}"
        })
        self._convo_history.append({
            "role": "assistant",
            "content": f"[User answered] {answer}"
        })

        if self._agent is None or self._agent_loop is None:
            return

        async def _inject_and_resume():
            continuation = (
                f'The user just answered the question "{raw_question}" '
                f'with the value: "{answer}". '
                f"You are currently mid-form on the same browser tab. "
                f"Enter this value into the appropriate field and continue "
                f"filling the form from exactly this point. "
                f"Do NOT restart the task. Do NOT navigate back to the homepage. "
                f"Do NOT open a new tab. Stay on the current page and don't close it."
            )
            self._agent.add_new_task(continuation)
            self._agent.resume()
            print(f"[BrowserHook] Resumed — injected answer for: {raw_question}")

        asyncio.run_coroutine_threadsafe(_inject_and_resume(), self._agent_loop)

    async def _on_step_start(self, agent: Agent):
        try:
            history = agent.state.history
            if not history or not history.history:
                return
            last     = history.history[-1]
            results  = getattr(last, "result", []) or []
            last_txt = " ".join(str(r) for r in results)
        except Exception:
            return

        if self.SIGNAL not in last_txt:
            return

        raw_question = last_txt.split(self.SIGNAL, 1)[1].split("\n")[0].strip()

        if raw_question == self._last_handled_signal:
            return
        self._last_handled_signal = raw_question

        print(f"\n[BrowserHook] Agent needs: {raw_question}")
        agent.pause()
        self._input_request_q.put(raw_question)

    def _run_async(self):
        async def _main():
            self._agent_loop = asyncio.get_event_loop()
            self._agent = Agent(
                task=self._task,
                llm=self._llm,
                browser=self._browser,
                max_steps=60,
                on_step_start=self._on_step_start,
            )
            result = await self._agent.run()
            self._done_q.put(("done", str(result)))

        try:
            asyncio.run(_main())
        except Exception as e:
            self._done_q.put(("error", str(e)))

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self._run_async,
                             daemon=True, name="browser-agent")
        t.start()
        return t


# ================================================================
# BROWSER TASK BUILDER
# ================================================================
def build_browser_task(confirmed_task: str, facts: "KnownFacts | None" = None) -> str:
    known_section = ""
    if facts and facts.all_known():
        known_section = (
            "\nKNOWN USER DATA (use these values directly — do NOT ask for them again):\n"
            + facts.summary()
            + "\n"
        )
    return (
        "You are a browser automation agent working on Irembo (Rwanda e-government portal).\n"
        f"Your job: {confirmed_task}\n"
        f"{known_section}\n"
        "HOW TO REQUEST USER INPUT:\n"
        "Whenever you need a value that is NOT listed in KNOWN USER DATA above, output EXACTLY:\n"
        "    WAITING_FOR_USER: <specific question>\n"
        "Then STOP all actions and wait. Do NOT click anything. Do NOT navigate anywhere.\n"
        "The answer will be injected into your context automatically as a new instruction.\n"
        "When you see the injected answer, use it immediately and continue — do NOT restart.\n"
        "\n"
        "GENERAL STEPS:\n"
        "1. Go to https://irembo.gov.rw/home/citizen/all_services\n"
        "2. Change the language to English before doing anything else.\n"
        "3. Find the relevant service and click Apply.\n"
        "4. Login depending on the mode chosen by the user (guest vs account).\n"
        "5. Use KNOWN USER DATA for National ID and phone number.\n"
        "6. After login, fill the application form using KNOWN USER DATA wherever possible.\n"
        "   Output WAITING_FOR_USER only for fields whose values you do not have.\n"
        "7. Submit the form.\n"
        "8. Report the application reference number.\n"
        "\n"
        "RULES:\n"
        "- Never guess personal data. Always use KNOWN USER DATA or ask via WAITING_FOR_USER.\n"
        "- Ask for one piece of information at a time.\n"
        "- After receiving an injected answer, continue from the current page immediately.\n"
        "- Never navigate back to the homepage mid-task.\n"
        "- Never restart or open a new tab once the task has begun."
    )


# ================================================================
# KNOWN FACTS STORE
# ================================================================
class KnownFacts:
    SLOTS = {
        "national_id":    "National ID number",
        "phone_number":   "Phone number",
        "date_of_birth":  "Date of birth",
        "first_name":     "First name",
        "last_name":      "Last name",
        "gender":         "Gender",
        "province":       "Province",
        "district":       "District",
        "sector":         "Sector",
        "cell":           "Cell",
        "village":        "Village",
        "father_name":    "Father's name",
        "mother_name":    "Mother's name",
        "marital_status": "Marital status",
        "email":          "Email address",
    }

    def __init__(self):
        self._data: dict[str, str] = {}

    def set(self, key: str, value: str):
        self._data[key.lower().strip()] = value.strip()

    def get(self, key: str) -> str | None:
        return self._data.get(key.lower().strip())

    def all_known(self) -> dict[str, str]:
        return dict(self._data)

    def summary(self) -> str:
        if not self._data:
            return "No user information collected yet."
        lines = []
        for k, v in self._data.items():
            label = self.SLOTS.get(k, k.replace("_", " ").title())
            lines.append(f"  - {label}: {v}")
        return "\n".join(lines)


_EXTRACT_SYSTEM = """
You are a data-extraction assistant. Given a conversation history,
extract any personal user data that was explicitly stated.

Respond ONLY with a JSON object mapping canonical keys to values.
Use these exact keys (omit any you did not find):
  national_id, phone_number, date_of_birth, first_name, last_name,
  gender, province, district, sector, cell, village,
  father_name, mother_name, marital_status, email

Example output:
{"national_id": "1199780012345678", "phone_number": "0781234567"}

If nothing was found, output: {}
Never output anything outside the JSON object.
"""

def extract_facts_from_history(convo_history: list, facts: KnownFacts):
    try:
        resp = _convo_client.messages.create(
            model=gpt_model,
            max_tokens=256,
            system=_EXTRACT_SYSTEM,
            messages=convo_history,
        )
        raw = resp.content[0].text.strip()
        start, end = raw.find("{"), raw.rfind("}") + 1
        if start == -1:
            return
        extracted: dict = json.loads(raw[start:end])
        for k, v in extracted.items():
            if v and not facts.get(k):
                facts.set(k, v)
                print(f"[KnownFacts] Learned {k} = {v}")
    except Exception as e:
        print(f"[KnownFacts extract error] {e}")


_RESOLVE_SYSTEM = """
You are a question-answering assistant.
You are given:
  1. A question that a browser form is asking about the user.
  2. A set of facts already known about the user.

Decide whether the answer can be found in the known facts.

Respond ONLY with JSON in one of these two shapes:

If the answer IS available:
{"found": true, "value": "<the answer>"}

If the answer is NOT available:
{"found": false}

Rules:
- OTPs / one-time passwords are NEVER available — always return {"found": false}.
- Match flexibly: "NID", "national ID", "ID number" all map to national_id.
- "mobile number", "cell phone", "phone" all map to phone_number.
- Never invent or guess a value.
- Never output anything outside the JSON object.
"""

def resolve_question(raw_question: str, facts: KnownFacts) -> str | None:
    if not facts.all_known():
        return None
    prompt = (
        f"Question from the browser form: \"{raw_question}\"\n\n"
        f"Known facts about the user:\n{facts.summary()}"
    )
    try:
        resp = _convo_client.messages.create(
            model=MODEL,
            max_tokens=128,
            system=_RESOLVE_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.content[0].text.strip()
        start, end = raw.find("{"), raw.rfind("}") + 1
        if start == -1:
            return None
        result = json.loads(raw[start:end])
        if result.get("found"):
            value = result.get("value", "").strip()
            print(f"[KnownFacts] Auto-answered '{raw_question}' → {value}")
            return value if value else None
    except Exception as e:
        print(f"[KnownFacts resolve error] {e}")
    return None


# ================================================================
# NARRATE / REPHRASE HELPERS — all routed through convo_call
# ================================================================
def narrate_result(result_text: str, convo_history: list):
    convo_history.append({
        "role": "user",
        "content": f"The browser agent finished with this result:\n{result_text}"
    })
    action = convo_call(convo_history)
    message = action.get("message", "")
    if not message:
        convo_history.append({
            "role": "user",
            "content": "Please summarise the outcome for the user in a friendly way."
        })
        action = convo_call(convo_history)
        message = action.get("message", "")
    convo_history.append({"role": "assistant", "content": message})
    speak(message)


def rephrase_question(raw_question: str, convo_history: list) -> str:
    """
    Asks ConvoAgent to rephrase a browser field request into a natural
    spoken question, appends both sides to history, speaks it, and
    returns the spoken message. The CALLER must NOT call speak() again.
    """
    convo_history.append({
        "role": "user",
        "content": (
            f"The browser needs this from the user: '{raw_question}'\n"
            f"Please rephrase it as a warm natural voice question."
        )
    })
    action = convo_call(convo_history)
    rephrased = action.get("message", "")
    if not rephrased:
        convo_history.append({
            "role": "user",
            "content": f"Please ask the user: {raw_question}"
        })
        action2 = convo_call(convo_history)
        rephrased = action2.get("message", raw_question)
    convo_history.append({"role": "assistant", "content": rephrased})
    speak(rephrased)   # ONE speak() call — right here, never in the caller
    return rephrased


def convo_acknowledge(trigger: str, convo_history: list) -> str:
    """
    Ask ConvoAgent to generate a spoken line for any system event
    (browser starting, answer received, pause, resume, etc.).
    Returns the spoken message.
    """
    convo_history.append({"role": "user", "content": trigger})
    action = convo_call(convo_history)
    message = action.get("message", "")
    if message:
        convo_history.append({"role": "assistant", "content": message})
        speak(message)
    return message


# ================================================================
# MAIN TASK HANDLER
# ================================================================
def handle_request(initial_utterance: str) -> bool:
    convo_history: list = [{"role": "user", "content": initial_utterance}]

    # Phase 1 — Clarify intent
    confirmed_task = conversation_loop(convo_history)
    if not confirmed_task:
        return False

    # Extract facts collected during conversation
    facts = KnownFacts()
    extract_facts_from_history(convo_history, facts)
    if facts.all_known():
        print(f"[KnownFacts] Entering browser phase with:\n{facts.summary()}")

    # Phase 2 — Browser execution
    browser      = Browser()
    browser_task = build_browser_task(confirmed_task, facts)
    controller   = BrowserAgentController(browser_task, browser, convo_history)
    agent_thread = controller.start()
    done_q       = controller.result_queue()
    input_q      = controller.input_request_queue()
    is_paused    = False

    # ConvoAgent announces that work is starting
    convo_acknowledge(
        "Browser started. Tell the user in one sentence you are on it.",
        convo_history,
    )

    while True:
        # Check if agent finished
        try:
            status, payload = done_q.get(timeout=0.3)
            narrate_result(payload, convo_history)
            break
        except queue.Empty:
            pass

        # Check if agent needs user input
        try:
            raw_q = input_q.get_nowait()

            # Try to answer from already-known facts
            cached_answer = resolve_question(raw_q, facts)
            if cached_answer is not None:
                convo_acknowledge(
                    f"Already have '{raw_q}' on file. One sentence: using it now.",
                    convo_history,
                )
                controller.provide_answer(raw_q, cached_answer)
                is_paused = False
                continue

            # Not known — rephrase_question speaks the question internally via ConvoAgent
            rephrase_question(raw_q, convo_history)

            answer = listen_for_answer()

            # ConvoAgent acknowledges the answer
            convo_acknowledge(
                f"User answered '{raw_q}' with '{answer}'. Acknowledge in one sentence, nothing more.",
                convo_history,
            )

            extract_facts_from_history(
                convo_history + [{"role": "user", "content": answer}],
                facts,
            )

            controller.provide_answer(raw_q, answer)
            is_paused = False
            continue

        except queue.Empty:
            pass

        # Check for voice commands
        try:
            utterance = voice_q.get_nowait()
            cmd = classify_command(utterance)

            if cmd == "pause":
                controller.pause()
                is_paused = True
                convo_acknowledge(
                    "Paused. One sentence: tell user to say resume when ready.",
                    convo_history,
                )

            elif cmd == "resume":
                if is_paused:
                    controller.resume()
                    is_paused = False
                    convo_acknowledge(
                        "Resuming. One sentence only.",
                        convo_history,
                    )
                else:
                    convo_acknowledge(
                        "Task not paused. One sentence: tell user it's already running.",
                        convo_history,
                    )

            elif cmd == "stop":
                controller.stop()
                convo_acknowledge(
                    "Stopped. One sentence only.",
                    convo_history,
                )
                break

            elif cmd == "exit":
                controller.stop()
                agent_thread.join(timeout=3)
                return True

            else:
                # Unrecognised utterance — let ConvoAgent respond to it directly
                convo_history.append({"role": "user", "content": utterance})
                action = convo_call(convo_history)
                response_msg = action.get("message", "")
                if response_msg:
                    convo_history.append({"role": "assistant", "content": response_msg})
                    speak(response_msg)

        except queue.Empty:
            pass

        time.sleep(0.3)

    agent_thread.join(timeout=5)
    return False


# ================================================================
# MAIN ENTRY POINT
# ================================================================
def main():
    # Startup greeting — fully generated by ConvoAgent
    startup_history: list = []
    convo_acknowledge(
        "Greet user. Two sentences max: who you are and that they can say pause, resume, stop, or exit.",
        startup_history,
    )
    time.sleep(0.1)

    while True:
        set_listening(True)

        try:
            command = voice_q.get(timeout=60)
        except queue.Empty:
            continue

        set_listening(False)

        if classify_command(command) == "exit":
            farewell_history: list = [
                {"role": "user", "content": "User exiting."}
            ]
            convo_acknowledge(
                "Say goodbye. One sentence only.",
                farewell_history,
            )
            break

        if handle_request(command):
            farewell_history: list = [
                {"role": "user", "content": "Session ending."}
            ]
            convo_acknowledge(
                "Say goodbye. One sentence only.",
                farewell_history,
            )
            break


if __name__ == "__main__":
    main()