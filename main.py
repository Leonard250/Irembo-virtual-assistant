"""
Irembo Voice Assistant — Optimised Build (RAG hallucination fixes + accessible login setup)
=============================================================================================
STT: gpt-4o-transcribe via CMU AI Gateway | TTS: Piper (local, persistent)
LLM: claude-sonnet via CMU AI Gateway | Browser: browser-use / ChatAnthropic

RAG fixes in this build (on top of service-level chunking + semantic search):
  1. Per-conversation service lock — once a service is confidently matched,
     stay on it instead of re-matching every short reply (fixes drift onto
     the wrong service mid-conversation).
  2. Floor-aware retrieval — low-confidence guesses aren't locked in.
  3. Sequential-heading chunking — only splits on the next expected service
     number, so numbered sub-lists inside a service no longer cause splits.
  4. Heading-first keyword matching — checks each chunk's heading before
     falling back to full-text search.

CREDENTIALS
-----------
Irembo login is no longer hardcoded. Each device stores its own user's
phone/password encrypted at rest via credential_vault.py (key in the OS
keychain, ciphertext on disk).

ACCESSIBLE LOGIN SETUP (this build)
------------------------------------
Instead of just refusing to run when no login is saved, the assistant now
calls login_setup.run_login_setup() the first time it starts with no
credentials on the device. That gives the user a choice — set up the
account by voice, or by typing into a popup form — instead of requiring
someone else to run a separate CLI tool first. See login_setup.py for the
full flow (it never reads the password back aloud, and it never leaves
the device credential-less if the user cancels partway through).

A "switch account" / "change account" / "log out" voice command is also
recognised at the top-level idle loop (i.e. when the assistant is waiting
for a new request, not mid-task) and routes to login_setup.run_switch_account(),
which confirms first and only overwrites the saved login once a new one
has been fully captured and confirmed.

PIPER SETUP (one-time)
-----------------------
pip install piper-tts --break-system-packages
mkdir voices
curl -L -o voices/en_US-amy-medium.onnx https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx
curl -L -o voices/en_US-amy-medium.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json
Set PIPER_MODEL_PATH env var, or edit TTS_MODEL_PATH below, for a different voice.

AUDIO CUE FIX
--------------
_play_beep() previously opened its own sd.play() stream to sound the
"ready" cue. On many Linux audio setups only one process/stream can hold
the output device at a time, and the Piper TTS stream is kept open for
the whole process lifetime — so the beep's second stream silently failed
to open, and the bare `except Exception: pass` swallowed the error with
no log at all. Fixed by writing the beep tone directly into the same
persistent TTS output stream (same samplerate/dtype Piper already uses)
instead of opening a competing stream, and by logging failures instead
of silently discarding them.
"""

import os
import re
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

import credential_vault as vault
import login_setup

load_dotenv()

LLM_API_KEY   = os.getenv("LLM_API_KEY")
LLM_BASE_URL  = "https://ai-gateway.andrew.cmu.edu"
GPT_MODEL         = "gpt-5.4-mini"      # convo LLM + browser LLM
GEMINI_MODEL    = "gemini-2.5-flash"  # lightweight extraction / resolution calls

STT_URL      = f"{LLM_BASE_URL}/v1/audio/transcriptions"
STT_MODEL    = "gpt-4o-transcribe"
_STT_HEADERS = {"Authorization": f"Bearer {LLM_API_KEY}"}

LLM_TIMEOUT_S   = 90
LLM_MAX_RETRIES = 3
LLM_RETRY_BASE  = 2   # back-off: 1.5s, 3s, ...

ANSWER_TIMEOUT_S = 90   # listen_for_answer gives up after this long

SAMPLE_RATE = 16000
FRAME_MS    = 20
FRAME_SIZE  = int(SAMPLE_RATE * FRAME_MS / 1000)

TTS_MODEL_PATH = os.getenv("PIPER_MODEL_PATH", "voices/en_US-amy-medium.onnx")


# ================================================================
# TTS — Piper (persistent voice + output stream, built once and reused)
#   NOTE: moved above AUDIO FEEDBACK because the beep now plays through
#   this same persistent stream instead of opening its own.
# ================================================================
_tts_voice  = None
_tts_stream = None
_tts_lock   = threading.Lock()
_tts_call_count = 0
_TTS_REBUILD_EVERY = 20   # periodic safety-net rebuild in case the device drifts bad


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
    """Speak text via the persistent Piper voice/stream, rebuilding once on error."""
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
# AUDIO FEEDBACK
# ================================================================
def _play_beep(frequency=880, duration=0.12, volume=1):
    """
    Play a short sine-wave beep through the SAME persistent output stream
    Piper TTS already owns, instead of opening a second sd.play() stream.

    Why: the old version called sd.play()/sd.wait() to open its own
    stream. On most Linux audio stacks (plain ALSA without dmix) only one
    stream can hold the output device at a time, and the Piper stream is
    kept open for the whole process — so the beep's stream silently
    failed to open and the bare `except: pass` ate the error. Writing
    into the shared stream avoids the device conflict entirely, and
    errors are now logged instead of swallowed.
    """
    try:
        stream     = _get_tts_stream()
        samplerate = _get_tts_voice().config.sample_rate
        t = np.linspace(0, duration, int(samplerate * duration), endpoint=False)
        tone = (volume * np.sin(2 * math.pi * frequency * t) * 32767).astype(np.int16)
        with _tts_lock:
            stream.write(tone)
    except Exception as e:
        print(f"[beep error] {e}")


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
POST_TTS_MUTE_S: float  = 0.30   # mic re-opens this long after TTS ends (avoids ring-out)

def set_listening(enabled: bool):
    global LISTENING_ENABLED
    with _listening_lock:
        LISTENING_ENABLED = enabled

def _mic_is_open() -> bool:
    with _listening_lock:
        if not LISTENING_ENABLED:
            return False
    return (time.monotonic() - _tts_finished_at) >= POST_TTS_MUTE_S


# Tracks closed→open transitions so we play the "ready" cue exactly once.
_mic_state_lock  = threading.Lock()
_mic_was_open    = False

def _mic_open_transitioned() -> bool:
    global _mic_was_open
    open_now = _mic_is_open()
    with _mic_state_lock:
        just_opened = open_now and not _mic_was_open
        _mic_was_open = open_now
    return just_opened

def _play_ready_cue():
    _play_beep(frequency=1200, duration=0.08, volume=0.4)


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

# No keyword list is passed as the Whisper prompt — that caused hallucinated
# verbatim keywords on quiet/ambiguous audio. Prompt is style-only below.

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
    """Read from an already-open InputStream until VAD detects end of speech."""
    frame_size = int(samplerate * frame_ms / 1000)

    LOOKBACK_MS = 300   # ring buffer to catch the very start of speech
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
            "prompt":   "The user is speaking in English about Rwandan government services.",
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("text", "").strip()


def _voice_worker():
    """Record → transcribe → push to voice_q. Mic stream stays open for the process life."""
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                         dtype="int16", blocksize=FRAME_SIZE) as stream:
        while True:
            if not _mic_is_open():
                _mic_open_transitioned()
                try:
                    stream.read(FRAME_SIZE)
                except Exception:
                    pass
                continue

            if _mic_open_transitioned():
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
    """Flush stale input then block for a real answer, or None on timeout."""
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
    # Checked first so "log out" / "switch account" can't be swallowed by
    # the broader "stop"/"cancel" or "exit" keyword checks below.
    if any(w in t for w in ("switch account", "change account", "different account",
                             "log out", "log in as someone else", "use another account")):
        return "switch_account"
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
- please make sure you are asking the user all the required information for the 
the service he is looking for.
- Never repeat information already stated.
- Never greet again mid-conversation.
- Never explain what you are about to do — just do it.
- Confirmations must be one sentence only e.g. "Got it." or "On it."
- Do NOT ask for login credentials — they are already available to the browser automation.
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
# RAG — service-aware chunking + keyword fallback + semantic search
#        + per-conversation service lock
# ================================================================
# BM25/keyword-only matching misroutes paraphrases ("I lost my ID" vs.
# "replacement of national ID card") and gets fooled by generic words
# shared across services (district, sector, reason, apply...). Semantic
# (embedding) search compares meaning instead of exact words, fixing that.
#
# Service lock: get_rag_context() used to re-match fresh on every turn
# using only the latest utterance. A short mid-flow answer ("Kigali",
# "yes") has little useful signal and could get mis-scored against the
# wrong service, silently switching the context the LLM sees mid-flow —
# which is what caused it to ask about the wrong service's fields. Now,
# once a service is confidently matched, we lock onto it for the rest of
# the conversation unless the user explicitly names a different service.

def load_supporting_doc(path="supporting_document.txt"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "the supporting document for conversational RAG was not found."

from sentence_transformers import SentenceTransformer
import numpy as _np

_RETRIEVAL_TOP_K = 1

_EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
_embed_model: SentenceTransformer | None = None


def _get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        print(f"[RAG] Loading embedding model '{_EMBED_MODEL_NAME}'...")
        _embed_model = SentenceTransformer(_EMBED_MODEL_NAME)
    return _embed_model


def chunk_by_service(text: str) -> list[str]:
    """
    Split into one chunk per numbered service heading. Only splits on a
    heading number that is the NEXT expected number in sequence (1, 2, 3...),
    so numbered sub-lists inside a service's own body text (e.g. a "reason
    for request: 1. ... 2. ..." list) don't cause a false split.
    """
    heading_pattern = re.compile(r"^(\d{1,2})\.\s+[A-Z]")
    lines = text.strip().split("\n")

    chunks: list[str] = []
    current: list[str] = []
    expected_next = 1

    for line in lines:
        m = heading_pattern.match(line.strip())
        if m and int(m.group(1)) == expected_next:
            if current:
                chunks.append("\n".join(current).strip())
            current = [line]
            expected_next += 1
        else:
            current.append(line)

    if current:
        chunks.append("\n".join(current).strip())

    chunks = [c for c in chunks if c]
    return chunks if chunks else [text.strip()]


# Keyword → service fallback matcher (cheap, precise, unfooled by generic vocab overlap)
_SERVICE_KEYWORDS: dict[str, list[str]] = {
    "birth certificate":            ["birth certificate"],
    "birth record":                 ["birth record"],
    "certificate of being single":  ["being single", "single certificate", "certificate of celibacy"],
    "certificate of being alive":   ["being alive", "proof of life", "alive certificate"],
    "laboratory test":              ["laboratory test", "lab test", "blood test"],
    "yellow fever":                 ["yellow fever", "vaccination certificate"],
    "certificate of nationality":   ["certificate of nationality", "nationality certificate"],
    "certificate of full identity": ["full identity", "identity certificate"],
    "replacement of national id":   ["replacement of national id", "replace my id", "lost id", "id replacement"],
    "sector notary services":       ["notary", "notarization", "notarial"],
    "registration for driving test": ["driving test", "driving license test", "driving exam"],
}


def _keyword_match_chunk(query: str, chunks: list[str]) -> str | None:
    """Match against each chunk's heading line first; fall back to full-text search."""
    q = query.lower()
    for _service, keywords in _SERVICE_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            for kw in keywords:
                for chunk in chunks:
                    heading = chunk.splitlines()[0].lower() if chunk else ""
                    if kw in heading:
                        return chunk
            for kw in keywords:
                for chunk in chunks:
                    if kw in chunk.lower():
                        return chunk
    return None


# Chunk embeddings, built once at startup
SUPPORTING_DOC = load_supporting_doc()
DOC_CHUNKS     = chunk_by_service(SUPPORTING_DOC)

_chunk_embeddings = _get_embed_model().encode(
    DOC_CHUNKS,
    convert_to_numpy=True,
    normalize_embeddings=True,   # pre-normalized so dot product == cosine similarity
)
print(f"[RAG] Semantic index ready ({len(DOC_CHUNKS)} service chunks).")

_SIMILARITY_FLOOR = 0.40   # below this, a match isn't confident enough to lock in

_rag_cache: dict[str, tuple[str, bool]] = {}   # query -> (result, passed_floor)

# Per-conversation service lock, keyed by id(convo_history)
_active_service_by_conv: dict[int, str] = {}


def clear_service_lock(convo_history: list):
    """Call at the start of a new task so an old lock can't leak in."""
    _active_service_by_conv.pop(id(convo_history), None)


def retrieve_relevant_chunks(query: str,
                              chunks: list[str],
                              k: int = _RETRIEVAL_TOP_K) -> tuple[list[str], bool]:
    """Rank chunks by cosine similarity; also report whether the top match cleared the floor."""
    if not chunks:
        return [], False
    query_emb = _get_embed_model().encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
    sims      = _chunk_embeddings @ query_emb
    top_idx   = _np.argsort(sims)[::-1][:k]
    passed_floor = bool(sims[top_idx[0]] >= _SIMILARITY_FLOOR)
    results = [chunks[i] for i in top_idx if sims[i] >= _SIMILARITY_FLOOR]
    if not results:
        results = [chunks[top_idx[0]]]   # best guess, but not confident enough to lock in
    return results, passed_floor


def get_rag_context(query: str, convo_history: list | None = None) -> str:
    """
    Returns RAG context for this turn. Locks onto a confidently-matched
    service per conversation so short, low-signal replies can't drift the
    context onto the wrong service mid-flow.
    """
    conv_key = id(convo_history) if convo_history is not None else None

    if conv_key is not None and conv_key in _active_service_by_conv:
        keyword_hit = _keyword_match_chunk(query, DOC_CHUNKS)
        if keyword_hit is not None and keyword_hit != _active_service_by_conv[conv_key]:
            _active_service_by_conv[conv_key] = keyword_hit
        return _active_service_by_conv[conv_key]

    key = query.strip().lower()
    if key in _rag_cache:
        result, passed_floor = _rag_cache[key]
        if conv_key is not None and passed_floor:
            _active_service_by_conv[conv_key] = result
        return result

    keyword_hit = _keyword_match_chunk(query, DOC_CHUNKS)
    if keyword_hit is not None:
        _rag_cache[key] = (keyword_hit, True)
        if conv_key is not None:
            _active_service_by_conv[conv_key] = keyword_hit
        return keyword_hit

    top_chunks, passed_floor = retrieve_relevant_chunks(query, DOC_CHUNKS)
    result = "\n\n".join(top_chunks)
    _rag_cache[key] = (result, passed_floor)

    if conv_key is not None and passed_floor:
        _active_service_by_conv[conv_key] = result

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

    # `messages` doubles as the conversation key for the RAG service lock.
    rag_context = get_rag_context(latest_user_msg, convo_history=messages)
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
def build_browser_task(confirmed_task: str, facts: "KnownFacts | None" = None,
                        login_credentials: dict | None = None) -> str:
    """
    login_credentials comes from credential_vault.load_credentials() for
    THIS device's user — never hardcoded, never spoken, never logged.
    This string is handed to the browser-use Agent's own LLM call (that is
    inherent to how browser automation works: the agent has to know what
    to type), but it is never printed to the console, never included in
    convo_history, and never read back to the user.
    """
    known_section = ""
    if facts and facts.all_known():
        known_section = (
            "\nKNOWN USER DATA (use these values directly — do NOT ask for them again):\n"
            + facts.summary()
            + "\n"
        )

    credentials_section = ""
    if login_credentials:
        credentials_section = (
            "\nLOGIN CREDENTIALS (CONFIDENTIAL — use only to fill the login form; "
            "never state, print, or repeat these values anywhere else):\n"
            f"  - Phone: {login_credentials.get('phone_number', '')}\n"
            f"  - Password: {login_credentials.get('password', '')}\n"
        )

    return (
        "You are a browser automation agent working on Irembo (Rwanda e-government portal).\n"
        f"Your job: {confirmed_task}\n"
        f"{known_section}"
        f"{credentials_section}\n"
        "HOW TO REQUEST USER INPUT:\n"
        "Whenever you need a value that is NOT listed in KNOWN USER DATA or LOGIN "
        "CREDENTIALS above, output EXACTLY:\n"
        "    WAITING_FOR_USER: <specific question>\n"
        "Then STOP all actions and wait. Do NOT click anything. Do NOT navigate anywhere.\n"
        "The answer will be injected into your context automatically as a new instruction.\n"
        "When you see the injected answer, use it immediately and continue — do NOT restart.\n"
        "\n"
        "for any field if the provided information is not among the options to choose check"
        "whether other is one of the options and then select other "
        "as the response and then clarify with the provided information in the textbox"
        "GENERAL STEPS:\n"
        "1. Go to https://irembo.gov.rw/home/citizen/all_services\n"
        "2. Change the language to English before doing anything else.\n"
        "3. Log in using the LOGIN CREDENTIALS above.\n"
        "4. Login BEFORE navigating to the service.\n"
        "5. Find the relevant service and click Apply.\n"
        "6. Use KNOWN USER DATA for National ID and phone number.\n"
        "7. Fill the application form using KNOWN USER DATA wherever possible.\n"
        "for any field (reason for application, any dropdown field), if the provided information for that field can not be found in the dropdown or in available"
        "option the only solution is to choose other and then specify it the provided text box if provided and if not " \
        "provide just move forward. with keeping the field filled as other"
        "8. Submit the form.\n"
        "9. pay with the same shared number."
        "9. Report the application reference number.\n"
        "\n"
        "RULES:\n"
        "- Never guess personal data. Use KNOWN USER DATA, LOGIN CREDENTIALS, or ask via WAITING_FOR_USER.\n"
        "- Ask for one piece of information at a time.\n"
        "- After receiving an injected answer, continue from the current page immediately.\n"
        "- Never navigate back to the homepage mid-task.\n"
        "- Never restart or open a new tab once the task has begun.\n"
        "- Never include the LOGIN CREDENTIALS values in any spoken/status/summary text."
    )


# ================================================================
# BROWSER AGENT CONTROLLER  (uses ChatAnthropic)
# ================================================================
def _make_browser_llm() -> ChatAnthropic:
    return ChatAnthropic(
        model=GPT_MODEL,
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
    )


class BrowserAgentController:
    """
    Runs a browser-use Agent in a dedicated daemon thread with its own
    asyncio loop, and exposes thread-safe queues for the main loop:
      _result_q    : (status, payload) posted when the agent finishes
      _input_req_q : raw WAITING_FOR_USER question from the agent
      _answer_q    : answer supplied by the main loop via provide_answer()
    Control flags: _pause_event (cleared = paused), _stop_event (set = stop).
    """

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
        self._pause_event.set()
        self._stop_event  = threading.Event()

        self._thread: threading.Thread | None = None
        self._loop  : asyncio.AbstractEventLoop | None = None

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
        self._pause_event.set()

    def provide_answer(self, question: str, answer: str):
        self._answer_q.put(f"{self._ANSWER_PREFIX}{answer}")

    def result_queue(self) -> queue.Queue:
        return self._result_q

    def input_request_queue(self) -> queue.Queue:
        return self._input_req_q

    def _run_loop(self):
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
        llm          = _make_browser_llm()
        current_task = self._base_task
        final_result = ""

        while not self._stop_event.is_set():
            if not self._pause_event.is_set():
                await asyncio.sleep(0.2)
                continue

            agent = Agent(
                task=current_task,
                llm=llm,
                browser=self._browser,
                max_actions_per_step=10,
            )

            try:
                history = await agent.run(max_steps=50)
            except Exception as exc:
                print(f"[BrowserAgent] agent.run error: {exc}")
                return f"Error during browser task: {exc}"

            last_output = ""
            if history and hasattr(history, "final_result"):
                last_output = history.final_result() or ""
            elif history:
                last_output = str(history)

            final_result = last_output

            marker = "WAITING_FOR_USER:"
            if marker in last_output:
                question_part = last_output.split(marker, 1)[1].strip()
                raw_question  = question_part.splitlines()[0].strip()

                print(f"[BrowserAgent] Waiting for user input: {raw_question}")
                self._input_req_q.put(raw_question)

                answer = None
                while answer is None and not self._stop_event.is_set():
                    try:
                        answer = self._answer_q.get(timeout=1.0)
                    except queue.Empty:
                        continue

                if self._stop_event.is_set():
                    return "Task stopped by user."

                current_task = (
                    f"{self._base_task}\n\n"
                    f"CONTINUATION — you previously stopped at:\n"
                    f"  {raw_question}\n"
                    f"The user's answer is: {answer.removeprefix(self._ANSWER_PREFIX)}\n"
                    f"Continue the task from the current browser state. "
                    f"Do NOT navigate back to the beginning."
                )
                continue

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
            model=GEMINI_MODEL,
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
            model=GPT_MODEL,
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
    clear_service_lock(convo_history)   # defensive: fresh conversation, no stale RAG lock

    confirmed_task = conversation_loop(convo_history)
    if not confirmed_task:
        return False

    try:
        login_credentials = vault.load_credentials()
    except vault.VaultError as e:
        speak(f"I can't access your saved Irembo login. {e}")
        return False

    if login_credentials is None:
        speak("I don't have your Irembo login saved on this device yet. "
              "Please run the setup tool once before we continue.")
        return False

    facts = KnownFacts()
    extract_facts_async(convo_history, facts)

    browser      = Browser()
    browser_task = build_browser_task(confirmed_task, facts, login_credentials)

    controller   = BrowserAgentController(browser_task, browser, convo_history)
    agent_thread = controller.start()
    done_q       = controller.result_queue()
    input_q      = controller.input_request_queue()
    is_paused    = False

    quick_ack("start")

    while True:
        # Priority 1: browser finished
        try:
            status, payload = done_q.get(timeout=0.5)
            narrate_result(payload, convo_history)
            break
        except queue.Empty:
            pass

        # Priority 2: browser needs user input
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

        # Priority 3: voice commands while browser runs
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

            elif cmd == "switch_account":
                # Not handled mid-task: the running BrowserAgentController
                # already has the old credentials baked into its task
                # string, and possibly an active logged-in browser
                # session. Swapping the vault under it wouldn't do
                # anything useful until the next task starts, so we tell
                # the user to finish or stop first instead of silently
                # no-op'ing.
                speak("Please finish or say 'stop' to end this task before switching accounts.")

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
    _get_tts_stream()   # warm up Piper before the first real utterance

    if not vault.has_credentials():
        saved = login_setup.run_login_setup(speak, listen_for_answer)
        if not saved:
            speak("I still don't have a login saved, so I can't continue right now.")
            return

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

        cmd = classify_command(command)

        if cmd == "exit":
            farewell_history: list = [{"role": "user", "content": "User exiting."}]
            convo_acknowledge("Say goodbye. One sentence only.", farewell_history)
            break

        if cmd == "switch_account":
            login_setup.run_switch_account(speak, listen_for_answer)
            continue

        if handle_request(command):
            farewell_history: list = [{"role": "user", "content": "Session ending."}]
            convo_acknowledge("Say goodbye. One sentence only.", farewell_history)
            break


if __name__ == "__main__":
    main()