import os
import asyncio
import threading
import queue
import collections
import time
import json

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
# VOICE LISTENER  (improved)
# ================================================================

# faster-whisper medium: same accuracy as OpenAI medium, ~4x faster via CTranslate2.
# Change device="cuda" and compute_type="float16" if you have a GPU.
_whisper = WhisperModel("medium", device="cpu", compute_type="int8")

# VAD aggressiveness: 1 = less aggressive, catches soft/accented speech.
# (0 = most permissive, 3 = most aggressive / misses soft speech)
_vad = webrtcvad.Vad(1)

voice_q: queue.Queue = queue.Queue()

# Domain prompt steers Whisper toward Irembo-specific vocabulary and
# reduces mis-transcriptions of Rwandan names, IDs, and service terms.
WHISPER_PROMPT = (
    "Irembo, national ID, NID, OTP, one-time password, Rwanda, Kigali, "
    "certificate, application, birth certificate, driving licence, "
    "marriage certificate, apply, resume, pause, stop, exit, "
    "reference number, phone number, citizen"
)

# Whisper commonly hallucinates these phrases on near-silence or noise.
# Expand this list based on what you observe in production.
_HALLUCINATIONS = {
    "", ".", "thank you.", "thanks for watching.", "you", "you.",
    "thank you", "thanks", "bye", "bye.", "okay.", "okay",
    "subscribe.", "please subscribe.", "...", ". . .", "subtitles by",
}


def _record_until_silence(samplerate=16000, frame_ms=30, silence_ms=1200):
    """
    Record audio until 1.2 s of continuous silence is detected.
    The longer silence window (vs original 800 ms) prevents premature
    cutoff when users pause mid-sentence while dictating IDs or OTPs.
    """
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

    # Normalize volume so quiet microphones produce reliable transcriptions.
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.95

    return audio if len(audio) >= 1600 else None


def _voice_worker():
    while True:
        with _listening_lock:
            enabled = LISTENING_ENABLED
        if not enabled:
            time.sleep(0.2)
            continue

        audio = _record_until_silence()
        if audio is None:
            continue

        try:
            # faster-whisper returns a generator of segments.
            # vad_filter=True uses its built-in VAD to skip non-speech
            # segments before they even reach the model — eliminates most
            # hallucinations on silence without extra post-processing.
            segments, _ = _whisper.transcribe(
                audio,
                language="en",               # skip auto-detect; set None for multilingual
                initial_prompt=WHISPER_PROMPT,
                vad_filter=True,             # built-in silence filter
                beam_size=5,                 # higher beam = better accuracy, slightly slower
            )
            text = " ".join(seg.text for seg in segments).strip()
        except Exception as e:
            print(f"[Whisper error] {e}")
            continue

        # Secondary hallucination filter for anything the VAD didn't catch.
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
    if any(w in t for w in ("pause", "hold on")):            return "pause"
    if any(w in t for w in ("resume", "continue", "go")):   return "resume"
    if any(w in t for w in ("stop", "cancel", "abort")):    return "stop"
    if any(w in t for w in ("exit", "goodbye", "bye")):     return "exit"
    return None


_convo_client = Anthropic(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

CONVERSATION_SYSTEM = """
You are a warm, helpful voice assistant for Irembo — Rwanda's e-government portal.
You speak naturally and concisely (1-3 sentences max per turn).
You help users complete government services like applying for birth certificates,
marriage certificates, driving licences, and more.

You always respond in JSON with one of these shapes:

1. Need clarification from user:
{"action": "clarify", "message": "<natural question to ask the user>"}

2. Ready to start the browser task (all info confirmed):
{"action": "start_task", "message": "<brief friendly confirmation to speak>",
 "task": "<clear detailed instruction for the browser agent>"}

3. Rephrase a browser input request into a natural question:
{"action": "ask_user", "message": "<natural rephrased question to ask user>"}

4. Narrate a browser result back to the user:
{"action": "narrate", "message": "<friendly summary of what happened>"}

5. Task is fully done:
{"action": "done", "message": "<friendly completion message with key details like reference number>"}

6. Something went wrong:
{"action": "error", "message": "<friendly explanation of what went wrong>"}

Rules:
- Never ask for more than one piece of information at a time.
- Keep all messages short — this is a voice interface.
- Be warm and reassuring, especially when asking for sensitive data like ID numbers.
- When rephrasing browser questions, make them sound human and specific.
- When narrating results, highlight what matters (reference number, next steps).
- Never output anything outside the JSON object.
"""

# ================================================================
# RAG
# ================================================================
def load_supporting_doc(path="supporting_document.txt"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""

def chunk_text(text, chunk_size=400):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def retrieve_relevant_chunks(query, chunks, k=3):
    query = query.lower()
    scored = []
    for chunk in chunks:
        score = sum(word in chunk.lower() for word in query.split())
        scored.append((score, chunk))
    scored.sort(reverse=True, key=lambda x: x[0])
    return [c for _, c in scored[:k]]

SUPPORTING_DOC  = load_supporting_doc()
DOC_CHUNKS      = chunk_text(SUPPORTING_DOC)

def get_rag_context(query: str) -> str:
    chunks = retrieve_relevant_chunks(query, DOC_CHUNKS)
    return "\n\n".join(chunks)

def convo_call(messages: list) -> dict:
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
- Use this knowledge if relevant to improve your answers
- Do NOT repeat it verbatim
- Do NOT mention "document" or "context"
"""

    response = _convo_client.messages.create(
        model=MODEL,
        max_tokens=512,
        system=system_with_rag,
        messages=messages,
    )

    raw = response.content[0].text.strip()
    print(f"[ConvoAgent] {raw}")

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}") + 1
        if start != -1 and end > start:
            return json.loads(raw[start:end])
        return {"action": "clarify",
                "message": "Sorry, I did not understand that. Could you repeat?"}


# ================================================================
# CONVERSATION LOOP
# ================================================================
def conversation_loop(initial_utterance: str) -> str | None:
    convo_history = [{"role": "user", "content": initial_utterance}]

    while True:
        action = convo_call(convo_history)

        if action["action"] == "clarify":
            speak(action["message"])
            convo_history.append({"role": "assistant", "content": action["message"]})
            answer = listen_for_answer()
            convo_history.append({"role": "user", "content": answer})

        elif action["action"] == "start_task":
            speak(action["message"])
            return action["task"]

        elif action["action"] in ("error", "done"):
            speak(action["message"])
            return None

        else:
            speak("Let me get started on that for you.")
            return initial_utterance


# ================================================================
# BROWSER AGENT CONTROLLER
#
# HOW THE FIX WORKS
# -----------------
# The original code mixed threading primitives (threading.Event)
# with async code, and fell back to add_new_task() which replaces
# the entire task — closing the tab and resetting all browser state.
#
# The new design:
#
# 1. The hook signals the MAIN THREAD via a thread-safe queue
#    (_input_request_q) instead of trying to block inside async.
#
# 2. The agent is paused with agent.pause() immediately in the hook,
#    BEFORE yielding control anywhere — so the step loop is frozen.
#
# 3. The main thread collects the answer, then calls
#    _inject_answer_and_resume() which runs in the agent's own event
#    loop (via run_coroutine_threadsafe) to safely resume.
#
# 4. Resumption uses agent.add_new_task() with a tightly scoped
#    "continue from here" instruction — NOT a full task replacement.
#    The browser tab is still open because the agent was only paused,
#    never stopped.
#
# 5. A dedup key (_last_handled_signal) prevents the same question
#    from being asked twice if the hook fires on repeated steps.
# ================================================================
class BrowserAgentController:

    SIGNAL = "WAITING_FOR_USER:"

    def __init__(self, task: str, browser, convo_history: list):
        self._llm = BrowserLLM(
            model=MODEL,
            api_key=LLM_API_KEY,
            base_url=LLM_BASE_URL,
        )
        self._task          = task
        self._browser       = browser
        self._agent         = None
        self._done_q        = queue.Queue()
        self._input_request_q = queue.Queue()
        self._convo_history = convo_history

        self._last_handled_signal: str = ""
        self._agent_loop: asyncio.AbstractEventLoop | None = None

    # ── Public controls ──────────────────────────────────────────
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

    # ── Answer injection (called from main thread) ───────────────
    def provide_answer(self, raw_question: str, answer: str):
        """
        Called by the main thread after collecting the user's answer.
        Injects the answer into the agent's context and resumes it —
        all scheduled on the agent's own event loop so it's thread-safe.
        """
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
                f"Do NOT open a new tab. Stay on the current page."
            )
            self._agent.add_new_task(continuation)
            self._agent.resume()
            print(f"[BrowserHook] Resumed — injected answer for: {raw_question}")

        asyncio.run_coroutine_threadsafe(_inject_and_resume(), self._agent_loop)

    # ── Step hook (runs inside agent's async loop) ───────────────
    async def _on_step_start(self, agent: Agent):
        """
        Inspects the last step result for a WAITING_FOR_USER signal.
        If found: pauses the agent and posts the question to the main thread.
        The main thread will call provide_answer() to resume.
        """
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

    # ── Runner ───────────────────────────────────────────────────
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
def build_browser_task(confirmed_task: str) -> str:
    return f"""
You are a browser automation agent working on Irembo (Rwanda e-government portal).
Your job: {confirmed_task}

HOW TO REQUEST USER INPUT:
Whenever you need a value you cannot determine on your own, output EXACTLY:
    WAITING_FOR_USER: <specific question>
Then STOP all actions and wait. Do NOT click anything. Do NOT navigate anywhere.
The answer will be injected into your context automatically as a new instruction.
When you see the injected answer, use it immediately and continue — do NOT restart.

GENERAL STEPS:
1. Go to https://irembo.gov.rw/home/citizen/all_services
2. Change the language to English before doing anything else.
3. Find the relevant service and click Apply.
4. Choose "Login as guest" when prompted.
5. Output WAITING_FOR_USER for National ID, phone number, and OTP
   — one at a time, waiting for each answer before proceeding.
6. After login, fill the application form completely.
   Output WAITING_FOR_USER for any field value you do not have.
7. Submit the form.
8. Report the application reference number.

RULES:
- Never guess personal data. Always ask via WAITING_FOR_USER.
- Ask for one piece of information at a time.
- After receiving an injected answer, continue from the current page immediately.
- Never navigate back to the homepage mid-task.
- Never restart or open a new tab once the task has begun.
""".strip()


# ================================================================
# NARRATE RESULT
# ================================================================
def narrate_result(result_text: str, convo_history: list):
    convo_history.append({
        "role": "user",
        "content": f"The browser agent finished with this result:\n{result_text}"
    })
    action = convo_call(convo_history)
    message = action.get("message", "The task has been completed.")
    speak(message)


def rephrase_question(raw_question: str, convo_history: list) -> str:
    convo_history.append({
        "role": "user",
        "content": (
            f"The browser needs this from the user: '{raw_question}'\n"
            f"Please rephrase it as a warm natural voice question."
        )
    })
    action = convo_call(convo_history)
    rephrased = action.get("message", raw_question)
    convo_history.append({"role": "assistant", "content": rephrased})
    return rephrased


# ================================================================
# MAIN TASK HANDLER
# ================================================================
def handle_request(initial_utterance: str) -> bool:
    """Returns True if user said exit."""

    # Phase 1: Conversation — clarify intent
    convo_history = [{"role": "user", "content": initial_utterance}]
    confirmed_task = conversation_loop(initial_utterance)
    if not confirmed_task:
        return False

    # Phase 2: Browser execution
    browser      = Browser()
    browser_task = build_browser_task(confirmed_task)
    controller   = BrowserAgentController(browser_task, browser, convo_history)
    agent_thread = controller.start()
    done_q       = controller.result_queue()
    input_q      = controller.input_request_queue()
    is_paused    = False

    speak("I am on it. I will let you know if I need anything from you.")

    while True:
        # ── Check if agent finished ──────────────────────────────
        try:
            status, payload = done_q.get(timeout=0.3)
            narrate_result(payload, convo_history)
            break
        except queue.Empty:
            pass

        # ── Check if agent needs user input ─────────────────────
        try:
            raw_q = input_q.get_nowait()

            natural_q = rephrase_question(raw_q, convo_history)
            speak(natural_q)

            answer = listen_for_answer()
            speak("Got it, thank you.")

            convo_history.append({"role": "user", "content": answer})
            controller.provide_answer(raw_q, answer)
            is_paused = False
            continue

        except queue.Empty:
            pass

        # ── Check for voice commands ─────────────────────────────
        try:
            utterance = voice_q.get_nowait()
            cmd = classify_command(utterance)

            if cmd == "pause":
                controller.pause()
                is_paused = True
                speak("Paused. Just say resume whenever you are ready.")

            elif cmd == "resume":
                if is_paused:
                    controller.resume()
                    is_paused = False
                    speak("Resuming now.")
                else:
                    speak("I am already running.")

            elif cmd == "stop":
                controller.stop()
                speak("Okay, I have stopped the task.")
                break

            elif cmd == "exit":
                controller.stop()
                agent_thread.join(timeout=3)
                return True

            else:
                convo_history.append({"role": "user", "content": utterance})
                action = convo_call(convo_history)
                response_msg = action.get("message", "")
                if response_msg:
                    speak(response_msg)
                    convo_history.append(
                        {"role": "assistant", "content": response_msg}
                    )

        except queue.Empty:
            pass

        time.sleep(0.3)

    agent_thread.join(timeout=5)
    return False


# ================================================================
# ENTRY POINT
# ================================================================
def main():
    speak("Hello! I am your Irembo assistant. How can I help you today?")
    time.sleep(0.1)
    speak("You can say pause, resume, stop, or exit at any time.")

    while True:
        set_listening(True)

        try:
            command = voice_q.get(timeout=60)
        except queue.Empty:
            continue

        set_listening(False)

        if classify_command(command) == "exit":
            speak("Goodbye! Have a great day.")
            break

        if handle_request(command):
            speak("Goodbye! Have a great day.")
            break


if __name__ == "__main__":
    main()