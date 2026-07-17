"""
Irembo Voice Assistant — Optimised Build
=========================================
STT : gpt-4o-transcribe       via CMU AI Gateway  POST /v1/audio/transcriptions
TTS : Piper                   (local, PERSISTENT voice + output stream — see LATENCY FIXES)
LLM : claude-sonnet           via CMU AI Gateway  (Anthropic SDK)
Browser: browser-use / ChatAnthropic (same CMU Gateway + MODEL)

Reliability fixes
-----------------
- convo_call: timeout (20 s), up to 3 retries with exponential back-off,
  thinking-indicator shown while waiting, audible fallback on total failure
- listen_for_answer: hard 60-second timeout so the conversation never hangs
- conversation_loop / convo_acknowledge: fallback speech on empty/missing message
- All LLM call-sites wrapped so a single bad response cannot silence the assistant

LATENCY FIXES (this build)
---------------------------
1. TTS: Piper's voice model AND its output audio stream are now created
   ONCE at startup and reused for every speak() call, instead of
   re-initialising anything per utterance. Piper synthesizes in streaming
   PCM chunks, so speak() writes each chunk straight into the already-open
   sounddevice.OutputStream as it's produced — no per-call driver/device
   open overhead, and audio starts playing before the whole sentence has
   finished synthesizing. If the voice/stream ever ends up in a bad state,
   speak() rebuilds both once and retries.
2. The microphone InputStream is now opened ONCE in _voice_worker and kept
   open for the life of the process, instead of being opened/closed on every
   recording attempt inside _record_until_silence. Device open/close also
   costs on the order of 100-300 ms, and it was happening at the exact
   moment we wanted to start listening. While muted, we just drain frames
   from the already-open stream instead of tearing it down.
3. POST_TTS_MUTE_S is still here to avoid picking up speaker ring-out on
   open speakers. If you're on headphones you can safely lower this
   (e.g. to 0.05-0.1) since there's no acoustic leakage into the mic.

PIPER SETUP (one-time)
-----------------------
pip install piper-tts --break-system-packages
Download a voice model (example: English US, "amy", medium quality):
  mkdir voices
  curl -L -o voices/en_US-amy-medium.onnx https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx
  curl -L -o voices/en_US-amy-medium.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json
Set PIPER_MODEL_PATH env var, or edit TTS_MODEL_PATH below, if you use a
different voice or filename.
"""

import os
import asyncio
import threading
import queue
import collections
import time
import json
import io
import math
import wave

from piper import PiperVoice
import webrtcvad
import sounddevice as sd
import numpy as np
import requests
from anthropic import Anthropic, APITimeoutError, APIConnectionError, APIStatusError
from dotenv import load_dotenv
from browser_use import Agent, Browser, ChatAnthropic

load_dotenv()

LLM_API_KEY   = os.getenv("LLM_API_KEY")
LLM_BASE_URL  = "https://ai-gateway.andrew.cmu.edu"
MODEL         = "gpt-5.4-mini"   # used for both convo LLM and browser LLM
FAST_MODEL    = "gemini-2.5-flash"    # lightweight extraction / resolution calls

# ── STT endpoint (CMU gateway) ───────────────────────────────────
STT_URL      = f"{LLM_BASE_URL}/v1/audio/transcriptions"
STT_MODEL    = "gpt-4o-transcribe"
_STT_HEADERS = {"Authorization": f"Bearer {LLM_API_KEY}"}

# ── LLM call tuning ──────────────────────────────────────────────
LLM_TIMEOUT_S   = 60          # seconds before a single attempt is abandoned
LLM_MAX_RETRIES = 3           # how many times to retry on timeout / connection error
LLM_RETRY_BASE  = 1.5         # exponential back-off base (1.5 s, 3 s, …)

# ── listen_for_answer safety net ─────────────────────────────────
ANSWER_TIMEOUT_S = 60         # give up waiting for voice after this many seconds

# ── Audio stream config (shared by TTS-gate + mic worker) ────────
SAMPLE_RATE = 16000
FRAME_MS    = 20
FRAME_SIZE  = int(SAMPLE_RATE * FRAME_MS / 1000)

# ── Piper TTS voice model path ────────────────────────────────────
TTS_MODEL_PATH = os.getenv("PIPER_MODEL_PATH", "voices/en_US-amy-medium.onnx")


# ================================================================
# AUDIO FEEDBACK
# ================================================================
def _play_beep(frequency=880, duration=0.12, volume=1):
    try:
        samplerate = 22250
        t = np.linspace(0, duration, int(samplerate * duration), endpoint=False)
        wave_data = (volume * np.sin(2 * math.pi * frequency * t)).astype(np.float32)
        sd.play(wave_data, samplerate)
        sd.wait()
    except Exception:
        pass


# ================================================================
# THINKING INDICATOR
# ================================================================
_thinking_thread: threading.Thread | None = None
_thinking_stop   = threading.Event()

def _thinking_dots():
    symbols = ["⏳", "⌛"]
    i = 0
    while not _thinking_stop.is_set():
        print(f"\r   {symbols[i % 2]} Processing{'.' * (i % 4 + 1)}   ", end="", flush=True)
        i += 1
        time.sleep(0.5)
    print("\r" + " " * 40 + "\r", end="", flush=True)

def start_thinking():
    global _thinking_thread, _thinking_stop
    if _thinking_thread and _thinking_thread.is_alive():
        return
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

_tts_finished_at: float = 0.0
# How long after TTS finishes before the mic re-opens.
# 0.02 s was too short — the speaker ring-out was still being picked up.
# 0.3 s clears the speaker decay without feeling sluggish to the user.
# On headphones (no acoustic leakage into the mic) this can safely go lower.
POST_TTS_MUTE_S: float  = 0.30

def set_listening(enabled: bool):
    global LISTENING_ENABLED
    with _listening_lock:
        LISTENING_ENABLED = enabled

def _mic_is_open() -> bool:
    with _listening_lock:
        if not LISTENING_ENABLED:
            return False
    return (time.monotonic() - _tts_finished_at) >= POST_TTS_MUTE_S


# ── "Ready to listen" cue ─────────────────────────────────────────
# Tracks whether the mic was open on the previous check, so we can detect
# the closed→open transition and play a cue exactly once per transition —
# not on every loop iteration.
_mic_state_lock  = threading.Lock()
_mic_was_open    = False

def _mic_open_transitioned() -> bool:
    """
    Returns True the first time this is called after the mic goes from
    closed to open (covers both "after speak() finishes" and the very
    first time the mic opens at startup). Thread-safe.
    """
    global _mic_was_open
    open_now = _mic_is_open()
    with _mic_state_lock:
        just_opened = open_now and not _mic_was_open
        _mic_was_open = open_now
    return just_opened

def _play_ready_cue():
    """Short, gentle chime signalling the mic is now listening."""
    _play_beep(frequency=1200, duration=0.08, volume=0.8)


# ================================================================
# TTS — Piper (PERSISTENT voice + output stream, built once and reused)
# ================================================================
_tts_voice  = None
_tts_stream = None
_tts_lock   = threading.Lock()
_tts_call_count = 0
# Safety net: rebuild the voice + output stream every N calls in case the
# audio device drifts into a bad state after many calls in one process
# (mirrors the old pyttsx3 rebuild policy). Piper/sounddevice are more
# stable than the OS SAPI5/NSSpeechSynthesizer drivers were, so this is
# mostly a cheap insurance policy rather than a load-bearing fix.
_TTS_REBUILD_EVERY = 20


def _build_tts_voice() -> PiperVoice:
    return PiperVoice.load(TTS_MODEL_PATH)


def _build_tts_stream(voice: PiperVoice) -> sd.OutputStream:
    stream = sd.OutputStream(
        samplerate=voice.config.sample_rate,
        channels=1,
        dtype="int16",
    )
    stream.start()
    return stream


def _get_tts_voice() -> PiperVoice:
    global _tts_voice
    if _tts_voice is None:
        _tts_voice = _build_tts_voice()
    return _tts_voice


def _get_tts_stream() -> sd.OutputStream:
    global _tts_stream
    if _tts_stream is None:
        _tts_stream = _build_tts_stream(_get_tts_voice())
    return _tts_stream


def speak(text: str):
    """
    Speak text using a persistent Piper voice + persistent audio output
    stream. Both are created once (on first call) and reused thereafter,
    removing per-utterance model-load and device-open overhead. Piper
    streams PCM chunks as it synthesizes, and each chunk is written
    straight to the open stream, so playback can start before the full
    sentence has finished generating. If the voice/stream ever ends up in
    a bad state, we rebuild both once and retry before giving up.
    """
    global _tts_finished_at, _tts_voice, _tts_stream, _tts_call_count
    if not text:
        return
    print(f"\n🤖 {text}")
    set_listening(False)
    try:
        with _tts_lock:
            _tts_call_count += 1
            if _tts_call_count % _TTS_REBUILD_EVERY == 0:
                print("[TTS] Periodic engine rebuild (safety net)")
                try:
                    if _tts_stream is not None:
                        _tts_stream.stop()
                        _tts_stream.close()
                except Exception:
                    pass
                _tts_voice  = None
                _tts_stream = None

            voice  = _get_tts_voice()
            stream = _get_tts_stream()
            try:
                for audio_chunk in voice.synthesize(text):
                    pcm = np.frombuffer(audio_chunk.audio_int16_bytes, dtype=np.int16)
                    stream.write(pcm)
            except Exception as e:
                print(f"[TTS error] {e} — rebuilding voice/stream and retrying once")
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
                _tts_voice  = _build_tts_voice()
                _tts_stream = _build_tts_stream(_tts_voice)
                for audio_chunk in _tts_voice.synthesize(text):
                    pcm = np.frombuffer(audio_chunk.audio_int16_bytes, dtype=np.int16)
                    _tts_stream.write(pcm)

    except Exception as e:
        print(f"[TTS error] {e}")
    finally:
        _tts_finished_at = time.monotonic()
        set_listening(True)


# ================================================================
# STATIC ACK PHRASES
# ================================================================
_ACK_PHRASES: dict[str, str] = {
    "start":   "On it.",
    "pause":   "Paused — say 'resume' when you're ready.",
    "resume":  "Resuming now.",
    "stop":    "Stopped.",
    "answer":  "Got it.",
    "generic": "Understood.",
}

def quick_ack(key: str = "generic"):
    speak(_ACK_PHRASES.get(key, _ACK_PHRASES["generic"]))


# ================================================================
# STT — VAD-based recording + gpt-4o-transcribe
# ================================================================
_vad    = webrtcvad.Vad(2)
voice_q: queue.Queue = queue.Queue()

# FIX: WHISPER_PROMPT removed entirely. A keyword list passed as the Whisper prompt
# causes the model to hallucinate those exact words when audio is quiet or ambiguous.
# The prompt field is for style hints only (punctuation, casing) — not vocabulary.

_HALLUCINATIONS = {
    "", ".", "thank you.", "thanks for watching.", "you", "you.",
    "thank you", "thanks", "bye", "bye.", "okay.", "okay",
    "subscribe.", "please subscribe.", "...", ". . .", "subtitles by",
    "you.", "hmm.", "hmm", "hm.", "hm", "uh.", "uh", "um.", "um",
    "ah.", "ah", "[noise]", "[music]", "[applause]", "(music)",
}


def _record_until_silence(stream: sd.InputStream,
                           samplerate=SAMPLE_RATE,
                           frame_ms=FRAME_MS):
    """
    Reads from an ALREADY-OPEN InputStream (passed in) until a full
    utterance has been captured, using VAD + a short lookback ring buffer
    to catch the very start of speech.
    """
    frame_size = int(samplerate * frame_ms / 1000)

    # Shorter lookback = less pre-roll buffered before speech is confirmed
    LOOKBACK_MS = 300
    ring   = collections.deque(maxlen=int(LOOKBACK_MS / frame_ms))
    frames = []
    active = False
    MIN_RMS = 50

    print("🎤 Listening...")
    while True:
        if not _mic_is_open():
            return None

        chunk, _ = stream.read(frame_size)
        pcm_bytes = chunk.tobytes()
        is_speech = _vad.is_speech(pcm_bytes, samplerate)

        if not active:
            ring.append((pcm_bytes, is_speech))
            if sum(s for _, s in ring) > 0.50 * ring.maxlen:
                active = True
                frames.extend(b for b, _ in ring)
                ring.clear()
        else:
            frames.append(pcm_bytes)
            ring.append((pcm_bytes, is_speech))
            if all(not s for _, s in ring):
                break

    if not frames:
        return None

    raw_pcm = b"".join(frames)
    if len(raw_pcm) < 6400:
        return None

    samples = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32)
    rms = float(np.sqrt(np.mean(samples ** 2)))
    if rms < MIN_RMS:
        print(f"   [VAD] Clip rejected — too quiet (RMS {rms:.0f} < {MIN_RMS})")
        return None

    return raw_pcm


def _pcm_to_wav(pcm_bytes: bytes, samplerate=SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _transcribe(wav_bytes: bytes) -> str:
    resp = requests.post(
        STT_URL,
        headers=_STT_HEADERS,
        files={"file": ("audio.wav", wav_bytes, "audio/wav")},
        data={
            "model":    STT_MODEL,
            "language": "en",
            # Sentence-style prompt: tells Whisper the output format and language
            # without listing keywords that it could hallucinate verbatim.
            "prompt":   "The user is speaking in English about Rwandan government services.",
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("text", "").strip()


def _voice_worker():
    """
    Background thread: record → transcribe → push to voice_q.

    The InputStream is opened ONCE here and kept open for the life of the
    thread. When the mic is "closed" (muted during TTS), we just drain one
    frame at a time from the already-open stream instead of tearing the
    stream down and reopening it — that open/close cycle used to add
    100-300 ms of latency right at the moment we wanted to start listening.
    """
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                         dtype="int16", blocksize=FRAME_SIZE) as stream:
        while True:
            if not _mic_is_open():
                # Drain a frame so the stream's internal buffer doesn't
                # back up while we're muted, then check again.
                _mic_open_transitioned()  # keeps the closed/open tracker in sync
                try:
                    stream.read(FRAME_SIZE)
                except Exception:
                    pass
                continue

            if _mic_open_transitioned():
                # Mic just became ready to listen — play the cue and let
                # its playback finish BEFORE we start capturing frames,
                # so the beep itself is never picked up as speech.
                _play_ready_cue()

            pcm = _record_until_silence(stream)
            if pcm is None:
                continue

            if not _mic_is_open():
                print("   [VAD] Clip discarded — TTS started during recording")
                continue

            try:
                wav  = _pcm_to_wav(pcm)
                text = _transcribe(wav)
            except Exception as e:
                print(f"[STT error] {e}")
                continue

            normalized = text.lower().strip()
            if not text or normalized in _HALLUCINATIONS:
                print(f"   [VAD] Hallucination filtered: '{text}'")
                continue

            print(f"   You said: {text}")
            voice_q.put(text)


threading.Thread(target=_voice_worker, daemon=True, name="voice").start()


def listen_for_answer(timeout: float = ANSWER_TIMEOUT_S) -> str | None:
    """
    Flush stale input then block for a real answer.
    Returns None if nothing is heard within `timeout` seconds.
    The mic gate (_mic_is_open / POST_TTS_MUTE_S) is already enforced in
    _voice_worker, so we don't need a second sleep here.
    """
    # Drain anything queued before this call
    while not voice_q.empty():
        voice_q.get_nowait()

    print(f"   [Waiting for your answer — {timeout:.0f}s timeout...]")
    try:
        return voice_q.get(timeout=timeout)
    except queue.Empty:
        print("   [listen_for_answer] Timed out — no speech detected.")
        return None


def classify_command(text: str):
    t = text.lower()
    if any(w in t for w in ("pause", "hold on", "wait", "hold your horses")): return "pause"
    if any(w in t for w in ("resume", "continue", "go")):                     return "resume"
    if any(w in t for w in ("stop", "cancel", "abort")):                      return "stop"
    if any(w in t for w in ("exit", "quit", "goodbye", "bye")):               return "exit"
    return None


# ================================================================
# CONVO AGENT  (Anthropic / Claude)
# ================================================================
_convo_client = Anthropic(
    api_key=LLM_API_KEY,
    base_url=LLM_BASE_URL,
    timeout=LLM_TIMEOUT_S,
    max_retries=0,
)

CONVERSATION_SYSTEM = """
You are a voice assistant for Irembo, Rwanda's e-government portal.
You are the ONLY voice the user hears.

LANGUAGE RULE — NON-NEGOTIABLE:
- The user ALWAYS speaks in English. Never assume any other language.
- You ALWAYS respond in English. Never switch to Kinyarwanda, French, or any other language.
- If the transcription looks like another language, treat it as English anyway and respond in English.

BREVITY IS YOUR MOST IMPORTANT RULE:
- Every "message" field MUST be 1-2 short sentences MAX. No exceptions.
- please don't ask the user anything which is not relevant to the service he is looking for. get everything from 
the supporting_document that you are connected to.
- Never repeat information already stated.
- Never greet again mid-conversation.
- Never explain what you are about to do — just do it.
- Confirmations must be one sentence only e.g. "Got it." or "On it."
- Do NOT ask for login credentials. Login uses: phone <0780465060>, password <Nileo*01>.
- After collecting all required information, read it back to the user for confirmation
  using "ask_user". Wait for explicit confirmation before proceeding.
- Once the user confirms, return "start_task" immediately.
- Error messages: one sentence problem, one sentence fix.

You always respond in JSON with one of these shapes:

1. {"action": "clarify",    "message": "<one short question only>"}
2. {"action": "ask_user",   "message": "<one short question only>"}
3. {"action": "start_task", "message": "<one sentence max>", "task": "<full browser instruction>"}
4. {"action": "done",       "message": "<one or two sentences with reference number if available>"}
5. {"action": "error",      "message": "<one sentence problem, one sentence fix>"}
6. {"action": "status",     "message": "<one sentence only>"}

COLLECTION RULES:
- Ask for ONE piece of information per turn using "ask_user".
- Use "clarify" only when the user's reply is ambiguous.
- Use "ask_user" to recap all collected data and ask for confirmation before starting.
- Use "start_task" only after the user has explicitly said yes / confirmed.
- Never output anything outside the JSON object.
- Always respond in English regardless of how the input appears.
"""

_FALLBACK_RESPONSES = [
    "Sorry, I'm having trouble connecting right now. Could you say that again?",
    "I didn't catch that — the network seems slow. Please try once more.",
    "Something went wrong on my end. Give me a moment, then try again.",
]
_fallback_idx = 0

def _next_fallback() -> str:
    global _fallback_idx
    msg = _FALLBACK_RESPONSES[_fallback_idx % len(_FALLBACK_RESPONSES)]
    _fallback_idx += 1
    return msg


# ================================================================
# RAG — keyword scored chunks with result cache
# ================================================================
def load_supporting_doc(path="supporting_document.txt"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "the supporting document for conversational RAG was not found."

# ── BM25-only retriever (no transformer, instant startup) ────────
# Requires: pip install rank-bm25
from rank_bm25 import BM25Okapi

_RETRIEVAL_TOP_K = 3     # chunks returned to the LLM

def chunk_text(text: str, chunk_size: int = 500) -> list[str]:
    """Split text into overlapping character-level chunks."""
    overlap = chunk_size // 5          # 20 % overlap keeps context at boundaries
    chunks  = []
    start   = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += chunk_size - overlap
    return chunks


# ── Build BM25 index once at startup (fast, no download) ─────────
SUPPORTING_DOC    = load_supporting_doc()
DOC_CHUNKS        = chunk_text(SUPPORTING_DOC)
_tokenised_chunks = [c.lower().split() for c in DOC_CHUNKS]
_bm25_index       = BM25Okapi(_tokenised_chunks)
print("[RAG] BM25 index ready.")

_rag_cache: dict[str, str] = {}


def retrieve_relevant_chunks(query: str,
                              chunks: list[str],
                              k: int = _RETRIEVAL_TOP_K) -> list[str]:
    """Rank chunks by BM25 term overlap and return the top-k."""
    if not chunks:
        return []
    scores  = _bm25_index.get_scores(query.lower().split())
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [chunks[i] for i in top_idx]


def get_rag_context(query: str) -> str:
    key = query.strip().lower()
    if key in _rag_cache:
        return _rag_cache[key]
    top_chunks      = retrieve_relevant_chunks(query, DOC_CHUNKS)
    result          = "\n\n".join(top_chunks)
    _rag_cache[key] = result
    return result


def _parse_llm_response(raw: str) -> dict:
    """Strip markdown fences and parse JSON. Returns a dict always."""
    cleaned = raw.strip()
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
        return {"action": "clarify", "message": raw.strip()}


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
- Use this knowledge if relevant to improve your answers.
- Do NOT repeat it verbatim.
- Do NOT mention "document" or "context".
"""

    start_thinking()
    last_exc = None

    for attempt in range(1, LLM_MAX_RETRIES + 1):
        try:
            response = _convo_client.messages.create(
                model=MODEL,
                max_tokens=512,
                system=system_with_rag,
                messages=messages,
            )
            stop_thinking()
            raw = response.content[0].text.strip()
            print(f"[ConvoAgent] {raw}")
            return _parse_llm_response(raw)

        except (APITimeoutError, APIConnectionError) as exc:
            last_exc = exc
            wait = LLM_RETRY_BASE ** (attempt - 1)
            print(f"[ConvoAgent] Attempt {attempt}/{LLM_MAX_RETRIES} failed "
                  f"({type(exc).__name__}) — retrying in {wait:.1f}s")
            time.sleep(wait)

        except APIStatusError as exc:
            stop_thinking()
            print(f"[ConvoAgent] API error {exc.status_code}: {exc.message}")
            fallback = _next_fallback()
            speak(fallback)
            return {"action": "clarify", "message": fallback}

        except Exception as exc:
            stop_thinking()
            print(f"[ConvoAgent] Unexpected error: {exc}")
            fallback = _next_fallback()
            speak(fallback)
            return {"action": "clarify", "message": fallback}

    stop_thinking()
    print(f"[ConvoAgent] All {LLM_MAX_RETRIES} attempts failed. Last: {last_exc}")
    fallback = _next_fallback()
    speak(fallback)
    return {"action": "clarify", "message": fallback}


# ================================================================
# CONVERSATION LOOP
# ================================================================
def conversation_loop(convo_history: list) -> str | None:
    while True:
        action      = convo_call(convo_history)
        action_type = action.get("action", "clarify") if isinstance(action, dict) else "clarify"
        message     = action.get("message", "")       if isinstance(action, dict) else str(action)

        if message:
            speak(message)
            convo_history.append({"role": "assistant", "content": message})

        if action_type == "start_task":
            task = action.get("task", "").strip()
            if not task:
                task = next(
                    (m["content"] for m in convo_history if m["role"] == "user"),
                    "",
                )
            return task if task else None

        elif action_type in ("done", "error"):
            return None

        else:
            answer = listen_for_answer()
            if answer is None:
                speak("I didn't hear anything. Could you please repeat that?")
                continue
            convo_history.append({"role": "user", "content": answer})


# ================================================================
# convo_acknowledge — greetings
# ================================================================
def convo_acknowledge(trigger: str, convo_history: list) -> str:
    convo_history.append({"role": "user", "content": trigger})
    action  = convo_call(convo_history)
    message = action.get("message", "") if isinstance(action, dict) else str(action)

    if not message:
        return ""

    convo_history.append({"role": "assistant", "content": message})
    speak(message)
    return message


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
        "3. Login using: phone <0780465060>, password <Nileo*01>.\n"
        "4. Login BEFORE navigating to the service.\n"
        "5. Find the relevant service and click Apply.\n"
        "6. Use KNOWN USER DATA for National ID and phone number.\n"
        "7. Fill the application form using KNOWN USER DATA wherever possible.\n"
        "for the reason of application if required, if the user have entered the reason which is not one of the options please"
        "choose other and then specify the reason in the text are that appears after choosing other. "
        "8. Submit the form.\n"
        "9. pay with the same shared number."
        "9. Report the application reference number.\n"
        "\n"
        "RULES:\n"
        "- Never guess personal data. Use KNOWN USER DATA or ask via WAITING_FOR_USER.\n"
        "- Ask for one piece of information at a time.\n"
        "- After receiving an injected answer, continue from the current page immediately.\n"
        "- Never navigate back to the homepage mid-task.\n"
        "- Never restart or open a new tab once the task has begun."
    )


# ================================================================
# BROWSER AGENT CONTROLLER  ← reworked to use ChatAnthropic
# ================================================================
def _make_browser_llm() -> ChatAnthropic:
    """
    Build browser-use's native ChatAnthropic pointing at the CMU AI Gateway.
    Matches the working template: ChatAnthropic(model=..., base_url=..., api_key=...)
    """
    return ChatAnthropic(
        model=MODEL,
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
    )


class BrowserAgentController:
    """
    Runs a browser-use Agent in a dedicated daemon thread using its own
    asyncio event loop, and exposes thread-safe queues so the synchronous
    main loop can exchange data with it.

    Queues
    ------
    _result_q   : (status: str, payload: str) — posted when the agent finishes
    _input_req_q: str — raw WAITING_FOR_USER question posted by the agent
    _answer_q   : str — answer provided by the main loop via provide_answer()

    Control flags
    -------------
    _pause_event  : cleared → agent pauses before each action
    _stop_event   : set    → agent loop exits after the current action
    """

    # Sentinel injected into the task when the main loop supplies an answer
    _ANSWER_PREFIX = "USER_ANSWER: "

    def __init__(
        self,
        task: str,
        browser: Browser,
        convo_history: list,
    ):
        self._base_task      = task
        self._browser        = browser
        self._convo_history  = convo_history

        self._result_q    : queue.Queue = queue.Queue(maxsize=1)
        self._input_req_q : queue.Queue = queue.Queue()
        self._answer_q    : queue.Queue = queue.Queue(maxsize=1)

        self._pause_event = threading.Event()
        self._pause_event.set()          # not paused initially
        self._stop_event  = threading.Event()

        self._thread: threading.Thread | None = None
        self._loop  : asyncio.AbstractEventLoop | None = None

    # ── Public control API ────────────────────────────────────────
    def start(self) -> threading.Thread:
        self._thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name="browser-agent",
        )
        self._thread.start()
        return self._thread

    def pause(self):
        self._pause_event.clear()

    def resume(self):
        self._pause_event.set()

    def stop(self):
        self._stop_event.set()
        self._pause_event.set()      # unblock if paused

    def provide_answer(self, question: str, answer: str):
        """Called by the main loop to hand an answer back to the agent."""
        self._answer_q.put(f"{self._ANSWER_PREFIX}{answer}")

    def result_queue(self) -> queue.Queue:
        return self._result_q

    def input_request_queue(self) -> queue.Queue:
        return self._input_req_q

    # ── Internal async runner ─────────────────────────────────────
    def _run_loop(self):
        """Entry point for the daemon thread — owns its own event loop."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            result = self._loop.run_until_complete(self._agent_coroutine())
            self._result_q.put(("done", result))
        except Exception as exc:
            print(f"[BrowserAgent] Fatal error: {exc}")
            self._result_q.put(("error", str(exc)))
        finally:
            self._loop.close()

    async def _agent_coroutine(self) -> str:
        """
        Runs the browser-use Agent.  After each step we check for
        WAITING_FOR_USER markers in the agent's last message and broker
        the answer injection.  Pause / stop flags are also honoured here.
        """
        llm          = _make_browser_llm()
        current_task = self._base_task
        final_result = ""

        while not self._stop_event.is_set():
            # ── Pause gate ────────────────────────────────────────
            if not self._pause_event.is_set():
                await asyncio.sleep(0.2)
                continue

            agent = Agent(
                task=current_task,
                llm=llm,
                browser=self._browser,
                # Run one "macro step" at a time so we can intercept
                max_actions_per_step=10,
            )

            try:
                history = await agent.run(max_steps=50)
            except Exception as exc:
                print(f"[BrowserAgent] agent.run error: {exc}")
                return f"Error during browser task: {exc}"

            # Extract the last text output from the agent history
            last_output = ""
            if history and hasattr(history, "final_result"):
                last_output = history.final_result() or ""
            elif history:
                # Fallback: stringify the history object
                last_output = str(history)

            final_result = last_output

            # ── Check for WAITING_FOR_USER ────────────────────────
            marker = "WAITING_FOR_USER:"
            if marker in last_output:
                # Extract the question text after the marker
                question_part = last_output.split(marker, 1)[1].strip()
                # Take only the first line (the question itself)
                raw_question  = question_part.splitlines()[0].strip()

                print(f"[BrowserAgent] Waiting for user input: {raw_question}")
                self._input_req_q.put(raw_question)

                # Block until the main loop delivers an answer (or stop fires)
                answer = None
                while answer is None and not self._stop_event.is_set():
                    try:
                        answer = self._answer_q.get(timeout=1.0)
                    except queue.Empty:
                        continue

                if self._stop_event.is_set():
                    return "Task stopped by user."

                # Inject the answer as an additional instruction for the next
                # agent run, continuing from where we left off
                current_task = (
                    f"{self._base_task}\n\n"
                    f"CONTINUATION — you previously stopped at:\n"
                    f"  {raw_question}\n"
                    f"The user's answer is: {answer.removeprefix(self._ANSWER_PREFIX)}\n"
                    f"Continue the task from the current browser state. "
                    f"Do NOT navigate back to the beginning."
                )
                continue   # re-run the agent with the enriched task

            # ── No more WAITING_FOR_USER → task is complete ───────
            break

        return final_result


# ================================================================
# KNOWN FACTS STORE
# ================================================================
class KnownFacts:
    SLOTS = {}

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

If nothing was found, output: {}
Never output anything outside the JSON object.
"""

def extract_facts_from_history(convo_history: list, facts: KnownFacts):
    try:
        resp = _convo_client.messages.create(
            model=FAST_MODEL,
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


def extract_facts_async(convo_history: list, facts: KnownFacts):
    history_copy = list(convo_history)
    threading.Thread(
        target=extract_facts_from_history,
        args=(history_copy, facts),
        daemon=True,
        name="fact-extractor",
    ).start()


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
# RESULT NARRATOR — speaks the browser outcome to the user
# ================================================================
def narrate_result(result_text: str, convo_history: list):
    convo_history.append({
        "role": "user",
        "content": f"The browser agent finished with this result:\n{result_text}"
    })
    action  = convo_call(convo_history)
    message = action.get("message", "")
    if not message:
        convo_history.append({
            "role": "user",
            "content": "Please summarise the outcome for the user in one friendly sentence."
        })
        action  = convo_call(convo_history)
        message = action.get("message", "The task has been completed.")
    convo_history.append({"role": "assistant", "content": message})
    speak(message)


# ================================================================
# REPHRASE HELPER — turns a raw browser question into natural speech
# ================================================================
def rephrase_question(raw_question: str, convo_history: list) -> str:
    convo_history.append({
        "role": "user",
        "content": (
            f"The browser needs this from the user: '{raw_question}'\n"
            f"Please rephrase it as a warm natural voice question."
        )
    })
    action    = convo_call(convo_history)
    rephrased = action.get("message", "")
    if not rephrased:
        rephrased = raw_question
    convo_history.append({"role": "assistant", "content": rephrased})
    speak(rephrased)
    return rephrased


# ================================================================
# MAIN TASK HANDLER
# ================================================================
def handle_request(initial_utterance: str) -> bool:
    convo_history: list = [{"role": "user", "content": initial_utterance}]

    confirmed_task = conversation_loop(convo_history)
    if not confirmed_task:
        return False

    facts = KnownFacts()
    extract_facts_async(convo_history, facts)

    browser      = Browser()
    browser_task = build_browser_task(confirmed_task, facts)

    # ── Instantiate the reworked controller ──────────────────────
    controller   = BrowserAgentController(browser_task, browser, convo_history)
    agent_thread = controller.start()
    done_q       = controller.result_queue()
    input_q      = controller.input_request_queue()
    is_paused    = False

    quick_ack("start")

    while True:
        # ── Priority 1: browser finished ─────────────────────────────
        try:
            status, payload = done_q.get(timeout=0.5)
            narrate_result(payload, convo_history)
            break
        except queue.Empty:
            pass

        # ── Priority 2: browser needs user input ──────────────────────
        try:
            raw_q = input_q.get_nowait()

            cached_answer = resolve_question(raw_q, facts)
            if cached_answer is not None:
                quick_ack("answer")
                controller.provide_answer(raw_q, cached_answer)
                is_paused = False
                continue

            rephrase_question(raw_q, convo_history)
            answer = listen_for_answer()
            if answer is None:
                speak("I didn't hear you. Please say your answer now.")
                answer = listen_for_answer(timeout=90)
            if answer is None:
                speak("I still couldn't hear you. I'll skip this step for now.")
                controller.provide_answer(raw_q, "")
                is_paused = False
                continue

            quick_ack("answer")
            extract_facts_async(
                convo_history + [{"role": "user", "content": answer}],
                facts,
            )
            controller.provide_answer(raw_q, answer)
            is_paused = False
            continue

        except queue.Empty:
            pass

        # ── Priority 3: voice commands while browser runs ─────────────
        try:
            utterance = voice_q.get_nowait()
            cmd = classify_command(utterance)

            if cmd == "pause":
                controller.pause()
                is_paused = True
                quick_ack("pause")

            elif cmd == "resume":
                if is_paused:
                    controller.resume()
                    is_paused = False
                    quick_ack("resume")
                else:
                    speak("The task is already running.")

            elif cmd == "stop":
                controller.stop()
                quick_ack("stop")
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
                    convo_history.append({"role": "assistant", "content": response_msg})
                    speak(response_msg)

        except queue.Empty:
            pass

    agent_thread.join(timeout=5)
    return False


# ================================================================
# MAIN ENTRY POINT
# ================================================================
def main():
    # Warm up Piper (voice model + output stream) at startup rather than
    # on the first speak() call, so even the very first utterance gets
    # the fast path.
    _get_tts_stream()

    startup_history: list = []
    convo_acknowledge(
        "Greet user. Two sentences max: who you are and then kindly ask them to let you know what they want",
        startup_history,
    )
    time.sleep(0.1)

    while True:
        set_listening(True)

        try:
            command = voice_q.get(timeout=120)
        except queue.Empty:
            continue

        set_listening(False)

        if classify_command(command) == "exit":
            farewell_history: list = [{"role": "user", "content": "User exiting."}]
            convo_acknowledge("Say goodbye. One sentence only.", farewell_history)
            break

        if handle_request(command):
            farewell_history: list = [{"role": "user", "content": "Session ending."}]
            convo_acknowledge("Say goodbye. One sentence only.", farewell_history)
            break


if __name__ == "__main__":
    main()