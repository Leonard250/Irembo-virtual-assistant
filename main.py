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

RAG FIXES (this build)
------------------------
Previously the supporting document was chunked into fixed 500-character
windows. Because each Irembo service in the document is a dense, run-on
paragraph with no clean sentence breaks, this caused:
  - services being sliced in half mid-list (e.g. the "reason for request"
    options getting truncated), so the LLM only ever saw a partial list
    and would either drop options or invent new ones
  - unrelated services being glued together inside the same chunk
  - retrieval misranking chunks, since generic words like "district",
    "sector", "reason", "apply", "payment" appear in almost every
    service, so a fragment from the WRONG service could easily outscore
    the fragment from the RIGHT service on word overlap alone
  - top_k=3 then returning 3 arbitrary fragments, sometimes from 3
    different services, instead of one coherent description

Fix:
  1. chunk_by_service() splits the document on each numbered service
     heading (e.g. "1. Birth services", "10. Registration for driving
     test:") instead of on a fixed character count, so every chunk is a
     complete, self-contained service description — nothing gets
     truncated mid-list.
  2. _RETRIEVAL_TOP_K dropped from 3 to 1, since one complete, correctly
     matched service chunk is better context than three fragments.
  3. A lightweight keyword -> service fallback matcher runs BEFORE
     retrieval. If the user's query obviously names a service (or a
     common synonym), we return that service's full chunk directly.
  4. Retrieval uses STATIC (non-transformer) semantic embeddings via
     model2vec instead of a full sentence-transformer. A live
     sentence-transformer forward pass per query was adding real
     latency to every conversational turn and competing for CPU with
     the mic/TTS threads. model2vec distills a sentence-transformer
     down into a static per-token vector lookup — encoding a query is
     just averaging pre-computed token vectors (pure numpy, no
     inference), so it's effectively instant while still catching
     paraphrases that plain BM25/keyword matching would miss (e.g.
     "I lost my ID" vs. "replacement of national ID card"). A
     similarity floor still prevents a low-confidence match from being
     handed to the LLM as if it were certain.

PIPER SETUP (one-time)
-----------------------
pip install piper-tts --break-system-packages
Download a voice model (example: English US, "amy", medium quality):
  mkdir voices
  curl -L -o voices/en_US-amy-medium.onnx https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx
  curl -L -o voices/en_US-amy-medium.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json
Set PIPER_MODEL_PATH env var, or edit TTS_MODEL_PATH below, if you use a
different voice or filename.

RAG SETUP (one-time)
-----------------------
pip install model2vec --break-system-packages
(No sentence-transformers / torch required anymore — model2vec ships its
own lightweight inference path and downloads its small distilled model
once, then caches it locally.)

MULTI-USER LOGIN (this build)
------------------------------
Previously the Irembo phone number and password were hardcoded directly
into the system prompt and browser task string, so the assistant could
only ever log in as one specific account. That's wrong for a tool meant
to serve many different people — especially people with visual
impairments who are relying on voice as their only input channel.

Fix: a small encrypted CredentialStore now maps phone number -> password.
On first use, the assistant asks for the phone number and password once
(spoken), encrypts and saves them, and never asks for the password again
for that number. Every session after that, only the phone number is
needed. The password capture path deliberately bypasses the
conversational LLM entirely (it's never added to convo_history, so it's
never sent to the chat model) and is excluded from console logging.

NEW: When a saved credential is found for a spoken phone number, the
assistant now asks the user whether to continue with that saved account
or log in with a different one, instead of silently reusing whatever was
saved last. Choosing "different" loops back to the phone-number prompt;
if that number also turns out to have a saved password, the password
capture step overwrites it, so the credential store always keeps only
the latest password per phone number (never asks for a password to be
re-confirmed as "old" vs "new" — last one spoken wins).

NEW: Login now checks for ANY saved account before asking anything else.
As soon as collect_login_credentials() runs, _offer_existing_account()
checks the store; if at least one account is already saved, it names the
most recently used one and asks the user to continue with it or log in
with a different account — all before the voice-vs-text method choice or
any phone number/email prompt is ever shown. Only if nothing is saved, or
the user asks for a different account, does the flow continue on to
choose_login_method() and credential entry as before.

NEW: Login now has two entry paths. At the start of every session,
choose_login_method() asks whether to log in by voice or by typing on
screen:
  - Voice: unchanged spoken flow (see _collect_login_credentials_via_voice).
  - Text: a small Tkinter pop-up (_collect_credentials_via_popup) collects
    a phone number OR email plus a password. If a saved credential exists
    for what was typed, the password field can be left blank to reuse it;
    typing a password always overwrites whatever was saved before for
    that identifier, so — same as the voice path — only the latest
    credential per identifier is ever kept.
Requires Tkinter (bundled with most Python installs; on some Linux
distros install separately with `sudo apt install python3-tk`). If
Tkinter isn't importable, the assistant falls back to voice-only login
automatically.

One-time setup:
  pip install cryptography --break-system-packages
  python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
Put the printed value in your .env as:
  IREMBO_CRED_KEY=<the generated value>
This key is what makes the encrypted credential file on disk unreadable
without it — never hardcode it, never commit it.

Known limitation: the password still has to be SPOKEN the first time,
since voice is the only input channel this assistant has. That's an
inherent tradeoff of a voice-only interface, not something fixed in
code — anyone nearby could overhear it during that one-time setup step.
For a real deployment, replacing spoken-password setup with Irembo's own
OTP/SMS login would remove that exposure; flagging it here as a known
limitation rather than solving it in this build.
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
from browser_use import Agent, Browser, ChatAnthropic, Tools, ActionResult
from cryptography.fernet import Fernet

# Tkinter powers the optional "type your login" pop-up window (see
# choose_login_method / _collect_credentials_via_popup below). It ships
# with the standard CPython installer on Windows/macOS; on Linux it's
# sometimes a separate OS package (e.g. `sudo apt install python3-tk`).
# We degrade gracefully to voice-only login if it isn't available rather
# than crashing the whole assistant over an optional input method.
try:
    import tkinter as tk
    _TKINTER_AVAILABLE = True
except Exception:
    _TKINTER_AVAILABLE = False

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
    _play_beep(frequency=1200, duration=0.08, volume=0.4)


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

# ── Sensitive-input capture (passwords, etc.) ─────────────────────
# _voice_worker normally prints every transcription to the console for
# debugging. That's fine for ordinary answers, but it would print a
# spoken password in plaintext. Setting this flag makes _voice_worker
# log a redacted placeholder instead, for exactly the duration of a
# sensitive capture (see listen_for_sensitive_answer below).
_suppress_transcript_log = threading.Event()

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

            if _suppress_transcript_log.is_set():
                print("   You said: [hidden — sensitive input]")
            else:
                print(f"   You said: {text}")
            voice_q.put(text)


threading.Thread(target=_voice_worker, daemon=True, name="voice").start()


def listen_for_sensitive_answer(timeout: float = ANSWER_TIMEOUT_S) -> str | None:
    """
    Same as listen_for_answer(), but the transcribed text is never
    printed to the console. Use this for anything that shouldn't end up
    in logs — passwords, in particular. The caller is also responsible
    for not appending the result to convo_history, since convo_history
    is sent to the conversational LLM on every turn.
    """
    _suppress_transcript_log.set()
    try:
        return listen_for_answer(timeout=timeout)
    finally:
        _suppress_transcript_log.clear()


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
- Do NOT ask for Irembo login credentials — that's handled separately, before this
  conversation even starts. Never ask for or reference a password in any message.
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
# RAG — service-aware chunking + keyword fallback + static embeddings
# ================================================================
# sentence-transformers was too slow for a real-time voice loop (model
# load + transformer forward pass per query, competing with mic/TTS
# threads). Pure BM25 was too dumb (word-overlap only — misroutes
# paraphrases like "I lost my ID" vs "replacement of national ID card").
#
# model2vec gives us semantic matching WITHOUT a transformer forward
# pass: it's a static embedding model distilled from a sentence-
# transformer, so encoding a query is just averaging pre-computed
# per-token vectors — pure numpy, no inference, no torch at runtime.
# Effectively instant even on CPU, while still catching paraphrases
# that plain keyword/BM25 matching would miss.

def load_supporting_doc(path="supporting_document.txt"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "the supporting document for conversational RAG was not found."


from model2vec import StaticModel
import numpy as _np

_RETRIEVAL_TOP_K = 1     # one complete, correctly matched service chunk

# Small general-purpose distilled model — good semantic quality, tiny
# footprint, no GPU needed. Downloads once, cached locally after that.
_EMBED_MODEL_NAME = "minishlab/potion-base-8M"
_embed_model: StaticModel | None = None


def _get_embed_model() -> StaticModel:
    global _embed_model
    if _embed_model is None:
        print(f"[RAG] Loading static embedding model '{_EMBED_MODEL_NAME}'...")
        _embed_model = StaticModel.from_pretrained(_EMBED_MODEL_NAME)
    return _embed_model


def chunk_by_service(text: str) -> list[str]:
    """
    Split the supporting document into one chunk PER NUMBERED SERVICE
    (e.g. '1. Birth services...', '10. Registration for driving test:')
    instead of by a fixed character count.

    Why: the old 500-char chunker sliced services in half mid-list (e.g.
    truncating the "reason for request" options) and glued unrelated
    services together in the same chunk, which is what was driving the
    retrieval hallucinations. Splitting on the service heading keeps each
    service's full description — every sub-case, every option list —
    intact as a single, self-contained unit.
    """
    # Matches the start of a line like "1. Birth services" or
    # "10. Registration for driving test:" — i.e. a number, a period,
    # a space, then a capital letter.
    pattern = re.compile(r"\n(?=\d{1,2}\.\s+[A-Z])")
    parts = pattern.split(text.strip())
    chunks = [p.strip() for p in parts if p.strip()]
    return chunks if chunks else [text.strip()]


# ── Keyword → service fallback matcher ────────────────────────────
# The static embedding model is fast, but shared generic vocabulary
# (district, sector, reason, apply, payment...) across services still
# makes near-duplicate chunks distinguishable mainly by their specific
# service terms. If the user's query obviously names a service (or a
# common synonym), we match it directly rather than trusting a ranking
# across near-identical chunks.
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
    q = query.lower()
    for _service, keywords in _SERVICE_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            # Find the chunk whose text contains this same keyword —
            # i.e. the chunk that actually describes this service.
            for kw in keywords:
                for chunk in chunks:
                    if kw in chunk.lower():
                        return chunk
    return None


# ── Build chunk embeddings once at startup ────────────────────────
SUPPORTING_DOC = load_supporting_doc()
DOC_CHUNKS     = chunk_by_service(SUPPORTING_DOC)

_chunk_embeddings = _get_embed_model().encode(DOC_CHUNKS)
_chunk_embeddings = _chunk_embeddings / _np.linalg.norm(
    _chunk_embeddings, axis=1, keepdims=True
)

# Warm the query encode path too, so the very first real query in the
# conversation isn't slower than the rest (guards against any first-call
# caching/allocation overhead).
_get_embed_model().encode(["warmup"])

print(f"[RAG] Static-embedding semantic index ready ({len(DOC_CHUNKS)} service chunks).")

# Below this similarity score, we don't trust the match enough to hand it
# to the LLM as if it were the right service — better to pass no extra
# context than confidently wrong context. model2vec cosine scores don't
# necessarily sit on the same scale as sentence-transformers' did, so
# treat this as a starting point and retune against logged scores from
# real queries (see the print in get_rag_context below).
_SIMILARITY_FLOOR = 0.30

_rag_cache: dict[str, str] = {}


def retrieve_relevant_chunks(query: str,
                              chunks: list[str],
                              k: int = _RETRIEVAL_TOP_K) -> list[str]:
    """Rank chunks by cosine similarity (static embeddings) to the query and return the top-k."""
    if not chunks:
        return []
    query_emb = _get_embed_model().encode([query])[0]
    query_emb = query_emb / _np.linalg.norm(query_emb)
    sims      = _chunk_embeddings @ query_emb     # cosine similarity, since both are normalized
    top_idx   = _np.argsort(sims)[::-1][:k]
    print(f"[RAG] top similarity for '{query[:60]}' = {sims[top_idx[0]]:.3f}")
    results   = [chunks[i] for i in top_idx if sims[i] >= _SIMILARITY_FLOOR]
    if not results:
        # Nothing cleared the floor — still return the single best guess
        # rather than nothing, since the LLM has zero context otherwise.
        results = [chunks[top_idx[0]]]
    return results


def get_rag_context(query: str) -> str:
    key = query.strip().lower()
    if key in _rag_cache:
        return _rag_cache[key]

    # 1. Try the keyword fallback matcher first — cheap, precise, and not
    #    fooled by shared generic vocabulary across services.
    keyword_hit = _keyword_match_chunk(query, DOC_CHUNKS)
    if keyword_hit is not None:
        _rag_cache[key] = keyword_hit
        return keyword_hit

    # 2. Fall back to static-embedding semantic search over whole-service
    #    chunks for anything the keyword map doesn't catch. This is what
    #    handles paraphrases and indirect phrasing that share no
    #    vocabulary with the target service — without paying for a live
    #    transformer forward pass.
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

    t0 = time.perf_counter()
    rag_context = get_rag_context(latest_user_msg)
    print(f"[RAG] retrieval took {time.perf_counter() - t0:.3f}s")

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
# CREDENTIAL STORE — per-user Irembo login, encrypted at rest
# ================================================================
# WHY THIS EXISTS:
# Login used to be a single hardcoded phone/password pair baked into the
# system prompt and browser task. That only ever worked for one account,
# which defeats the point of a general-purpose accessibility tool — every
# person using this assistant needs to log in as themselves.
#
# It was also a quiet security problem: that hardcoded line lived in
# CONVERSATION_SYSTEM, which is sent to the conversational LLM on every
# turn. If a user ever spoke a password, it would land in convo_history
# and get sent to the CMU Gateway repeatedly, and printed to the console
# via the normal transcript log.
#
# Design:
#   - Phone number identifies the account. Password is looked up from an
#     encrypted local store, never re-spoken once saved.
#   - First-time setup requires speaking the password once. That capture
#     uses listen_for_sensitive_answer() (never printed to console) and
#     is NEVER appended to convo_history, so it is never sent to the
#     conversational LLM as chat content.
#   - The password only ever leaves this process once: inside the
#     browser-automation task text, which the browser-use agent's LLM
#     needs in order to actually type it into the Irembo login form —
#     the same trust boundary the old hardcoded version already had,
#     just scoped per-user now instead of to one fixed account.
#   - NEW: if a saved credential already exists for a spoken phone
#     number, the user is asked to confirm continuing with it or
#     switching to a different account, rather than it being silently
#     assumed. The store only ever keeps the LATEST password saved per
#     phone number — set() always overwrites, so re-entering a number
#     with a new spoken password replaces the old one for that number.
#   - NEW: before login even starts (before choosing voice or text, and
#     before asking for a phone number/email), the assistant now checks
#     whether ANY account is already saved at all. If so, it names the
#     saved account and asks the user to continue with it or log in with
#     a different one — see _offer_existing_account() below. This needed
#     the store to remember which identifier was used most recently, so
#     the on-disk format grew a small "last_used" field alongside the
#     account map. Older on-disk stores (a flat {phone: password} dict)
#     are migrated automatically on load — see CredentialStore._load().
_CRED_STORE_PATH = os.getenv("IREMBO_CRED_STORE_PATH", "irembo_credentials.enc")
_CRED_KEY_ENV    = "IREMBO_CRED_KEY"


class CredentialStore:
    """Encrypted at-rest store of Irembo accounts.

    On disk this is {"accounts": {identifier: password}, "last_used": str|None}.
    Always stores only the latest password per identifier — set()
    overwrites any previous entry for that identifier rather than keeping
    history, and updates last_used to match.
    """

    def __init__(self, path: str = _CRED_STORE_PATH):
        self._path = path
        key = os.getenv(_CRED_KEY_ENV)
        if not key:
            raise RuntimeError(
                f"{_CRED_KEY_ENV} is not set. Generate one once with:\n"
                f'  python -c "from cryptography.fernet import Fernet; '
                f'print(Fernet.generate_key().decode())"\n'
                f"then add it to your .env as {_CRED_KEY_ENV}=<the generated value>.\n"
                f"Never hardcode this key or commit it to version control."
            )
        self._fernet = Fernet(key.encode())
        self._data: dict = self._load()

    def _load(self) -> dict:
        empty = {"accounts": {}, "last_used": None}
        if not os.path.exists(self._path):
            return empty
        try:
            with open(self._path, "rb") as f:
                blob = f.read()
            decrypted = self._fernet.decrypt(blob)
            data = json.loads(decrypted.decode())
            if "accounts" not in data:
                # Legacy on-disk format was a flat {identifier: password}
                # map with no last_used tracking — wrap it so older stores
                # keep working after this update.
                data = {"accounts": data, "last_used": None}
            data.setdefault("accounts", {})
            data.setdefault("last_used", None)
            return data
        except Exception as e:
            print(f"[CredentialStore] Could not read store ({e}) — starting empty.")
            return empty

    def _save(self):
        blob = self._fernet.encrypt(json.dumps(self._data).encode())
        with open(self._path, "wb") as f:
            f.write(blob)

    def get(self, identifier: str) -> str | None:
        return self._data["accounts"].get(identifier.strip())

    def set(self, identifier: str, password: str):
        """Overwrites any existing password for this identifier, so the
        store always reflects only the most recently captured credential,
        and marks it as the most recently used account."""
        identifier = identifier.strip()
        self._data["accounts"][identifier] = password
        self._data["last_used"] = identifier
        self._save()

    def list_identifiers(self) -> list[str]:
        """All phone numbers/emails currently saved, in the order they
        were first added."""
        return list(self._data["accounts"].keys())

    def get_last_used(self) -> str | None:
        """The identifier most recently logged in with, if it's still
        present in the store (accounts can't be deleted today, but this
        stays defensive in case that changes later)."""
        last_used = self._data.get("last_used")
        if last_used and last_used in self._data["accounts"]:
            return last_used
        return None

    def mark_used(self, identifier: str):
        """Updates last_used without touching the saved password — used
        when the user continues with an existing saved account rather
        than typing/speaking a new password."""
        identifier = identifier.strip()
        if identifier in self._data["accounts"]:
            self._data["last_used"] = identifier
            self._save()


_credential_store: CredentialStore | None = None


def _get_credential_store() -> CredentialStore:
    global _credential_store
    if _credential_store is None:
        _credential_store = CredentialStore()
    return _credential_store


def _classify_login_choice(text: str) -> str | None:
    """
    Lightweight keyword classifier for "continue with saved account" vs
    "log in with a different one". Kept out of the conversational LLM
    path deliberately — this decision sits right next to credential
    handling, and that whole path never touches convo_history or the
    chat model, same as password capture itself.
    """
    t = text.lower()
    if any(w in t for w in ("new", "different", "another", "switch", "someone else")):
        return "new"
    if any(w in t for w in ("continue", "yes", "existing", "same", "yeah", "yep", "sure", "keep")):
        return "continue"
    return None


def _classify_login_method(text: str) -> str | None:
    """
    Lightweight keyword classifier for "log in by voice" vs "log in by
    typing on screen". Kept out of the conversational LLM path for the
    same reason the rest of the credential flow is: it sits right next
    to password handling and should never touch convo_history.
    """
    t = text.lower()
    if any(w in t for w in (
        "text", "type", "typing", "screen", "pop up", "popup",
        "keyboard", "written", "on-screen",
    )):
        return "text"
    if any(w in t for w in ("voice", "speak", "speaking", "talk", "talking", "say")):
        return "voice"
    return None


def choose_login_method() -> str:
    """
    Asks the user whether they'd rather log in by speaking their phone
    number/email and password, or by typing them into a pop-up window.
    Falls back to voice if tkinter isn't installed on this machine, or if
    the spoken answer can't be classified — voice is this assistant's
    primary channel, so it's the safe default either way.
    """
    if not _TKINTER_AVAILABLE:
        return "voice"

    speak("Would you like to log in by voice, or by typing on screen?")
    answer = listen_for_answer()
    method = _classify_login_method(answer) if answer else None
    if method is None:
        speak("I'll use voice login for now.")
        return "voice"
    return method


def _normalize_login_identifier(identifier: str) -> str:
    """Phone numbers are normalized to digits-only; anything with an '@'
    is treated as an email and lowercased. Used as the CredentialStore key
    for both the voice and pop-up login paths."""
    identifier = identifier.strip()
    if "@" in identifier:
        return identifier.lower()
    return re.sub(r"\D", "", identifier)


def _collect_credentials_via_popup(store: "CredentialStore") -> tuple[str, str] | None:
    """
    Opens a small Tkinter window so the user can type their Irembo login
    identifier (phone number or email) and password instead of speaking
    them — useful for anyone who'd rather not say a password out loud, or
    who finds typing more reliable than voice. Blocks the calling thread
    until the window is submitted or closed.

    Behavior mirrors the voice flow:
      - If the typed identifier already has a saved password, the field
        can be left blank to reuse it.
      - Typing a password (for a new OR existing identifier) saves it,
        overwriting whatever was stored before for that identifier — the
        store only ever keeps the latest password per identifier.

    Returns (identifier, password), or None if the window was closed
    without a valid submission.
    """
    result: dict[str, str] = {}

    root = tk.Tk()
    root.title("Irembo Login")
    root.resizable(False, False)

    tk.Label(root, text="Phone number or email", anchor="w").grid(
        row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(12, 0)
    )
    identifier_entry = tk.Entry(root, width=32)
    identifier_entry.grid(row=1, column=0, columnspan=2, padx=12, pady=(0, 6))
    identifier_entry.focus_set()

    status_label = tk.Label(root, text="", fg="#227722", wraplength=280, justify="left")
    status_label.grid(row=2, column=0, columnspan=2, sticky="w", padx=12)

    tk.Label(root, text="Password", anchor="w").grid(
        row=3, column=0, columnspan=2, sticky="w", padx=12, pady=(6, 0)
    )
    password_entry = tk.Entry(root, width=32, show="*")
    password_entry.grid(row=4, column=0, columnspan=2, padx=12, pady=(0, 2))

    tk.Label(
        root,
        text="Leave password blank to use a saved login for this account.",
        fg="#666666", wraplength=280, justify="left", font=("TkDefaultFont", 8),
    ).grid(row=5, column=0, columnspan=2, sticky="w", padx=12, pady=(0, 8))

    error_label = tk.Label(root, text="", fg="#cc3333", wraplength=280, justify="left")
    error_label.grid(row=6, column=0, columnspan=2, sticky="w", padx=12)

    def _on_identifier_change(_event=None):
        key = _normalize_login_identifier(identifier_entry.get())
        if key and store.get(key):
            status_label.config(
                text="Saved login found — leave password blank to use it, "
                     "or enter a new one to replace it."
            )
        else:
            status_label.config(text="")

    identifier_entry.bind("<KeyRelease>", _on_identifier_change)

    def _submit(_event=None):
        key      = _normalize_login_identifier(identifier_entry.get())
        password = password_entry.get()

        if not key:
            error_label.config(text="Please enter a phone number or email.")
            return

        if not password:
            saved = store.get(key)
            if not saved:
                error_label.config(text="No saved login for this account — please enter a password.")
                return
            password = saved
        else:
            store.set(key, password)

        result["identifier"] = key
        result["password"]   = password
        root.destroy()

    def _cancel():
        root.destroy()

    button_frame = tk.Frame(root)
    button_frame.grid(row=7, column=0, columnspan=2, pady=(4, 12))
    tk.Button(button_frame, text="Log in", width=12, command=_submit).grid(row=0, column=0, padx=4)
    tk.Button(button_frame, text="Cancel", width=12, command=_cancel).grid(row=0, column=1, padx=4)

    root.bind("<Return>", _submit)
    root.protocol("WM_DELETE_WINDOW", _cancel)

    root.mainloop()

    if "identifier" not in result:
        return None
    return result["identifier"], result["password"]


def _offer_existing_account(store: "CredentialStore") -> tuple[str, str] | str | None:
    """
    Runs BEFORE the user is asked anything else about logging in. If the
    credential store already has one or more saved accounts, this names
    the most recently used one and asks whether to continue with it or
    log in with a different account — instead of only surfacing that
    choice after the user has already started typing/speaking a number.

    Returns:
      - (identifier, password) — the user chose to continue with the
        saved account; the caller should use this directly and skip
        both the voice/text method choice and credential entry entirely.
      - "new"   — the user chose to log in with a different account;
        the caller should proceed to the normal method choice + entry.
      - None    — nothing is saved yet, so there's nothing to offer;
        the caller should proceed exactly as before.
    """
    identifiers = store.list_identifiers()
    if not identifiers:
        return None

    highlighted = store.get_last_used() or identifiers[-1]
    password    = store.get(highlighted)
    if password is None:
        # Shouldn't happen, but don't offer a broken entry if it does.
        return None

    speak(
        f"I found a saved login already in store for {highlighted}. "
        "Would you like to continue with this account, or log in with a different one?"
    )
    answer = listen_for_answer()
    choice = _classify_login_choice(answer) if answer else None

    if choice == "new":
        speak("Okay, let's set up a different account.")
        return "new"

    if choice is None:
        # Didn't understand — fail safe toward the existing account
        # rather than looping forever, but say so plainly.
        speak("I didn't quite catch that, so I'll continue with the saved account.")

    store.mark_used(highlighted)
    speak("Continuing with your saved account.")
    return highlighted, password


def collect_login_credentials() -> tuple[str, str] | None:
    """
    Top-level entry point for identifying which Irembo account this
    session should use. Before anything else, checks whether any account
    is already saved and — if so — offers to continue with it via
    _offer_existing_account(). Only if there's nothing saved, or the user
    asks for a different account, does it move on to choose_login_method()
    (voice vs. typing into a pop-up window) and the matching entry flow.
    Returns (identifier, password), or None if login couldn't be completed.
    """
    store = _get_credential_store()

    existing = _offer_existing_account(store)
    if existing not in (None, "new"):
        return existing

    method = choose_login_method()

    if method == "text":
        creds = _collect_credentials_via_popup(store)
        if creds is None:
            speak("Login was cancelled.")
            return None
        speak("Got it — logged in.")
        return creds

    return _collect_login_credentials_via_voice(store)


def _collect_login_credentials_via_voice(store: "CredentialStore") -> tuple[str, str] | None:
    """
    Voice-driven login flow: identifies which Irembo account this session
    should use and returns (phone, password). Phone numbers are spoken
    normally. Passwords are captured via listen_for_sensitive_answer()
    (never logged) and never touch convo_history (never sent to the
    conversational LLM).

    If a saved credential already exists for the spoken phone number, the
    user is asked whether to continue with it or log in with a different
    account instead, rather than it being silently reused. Choosing to
    switch loops back to the phone-number prompt; if a new password is
    then spoken for any number, it replaces whatever was saved before for
    that number — the store only ever keeps the latest credential per
    number, never a history of old ones.

    Returns None if the user couldn't be understood after a retry.

    Known limitation: a new password still has to be SPOKEN the first
    time it's captured, since voice is this assistant's only input
    channel — that's an inherent tradeoff of a voice-only interface, not
    something this function can fix. Anyone nearby could overhear it
    during that one-time setup step. Anyone who'd rather avoid that can
    use the pop-up text login instead (see choose_login_method).
    """
    while True:
        speak("Which phone number is your Irembo account registered to?")
        phone = listen_for_answer()
        if not phone:
            speak("I didn't catch a phone number. Let's try again in a moment.")
            return None

        digits   = re.sub(r"\D", "", phone)
        password = store.get(digits)

        if not password:
            # No saved credential for this number — go straight to capture.
            speak(
                "I don't have a saved password for that number yet. "
                "Please say your Irembo password now, and I'll remember it securely for next time."
            )
            password = listen_for_sensitive_answer()
            if not password:
                speak("I didn't catch that. Let's try again in a moment.")
                return None
            store.set(digits, password)
            speak("Saved. I'll use this account for you from now on.")
            return digits, password

        # A saved credential exists for this number — confirm before
        # assuming it's the one the user wants to use this session.
        speak(
            "I already have a saved login for this number. "
            "Should I continue with it, or log in with a different account?"
        )
        choice_text = listen_for_answer()
        choice = _classify_login_choice(choice_text) if choice_text else None

        if choice == "new":
            speak("Okay, let's set up a different account.")
            continue  # loop back and ask for a (different) phone number

        if choice is None:
            # Didn't understand — fail safe toward the existing saved
            # account rather than looping forever, but say so plainly.
            speak("I didn't quite catch that, so I'll continue with the saved account.")

        speak("Got it — using your saved account.")
        return digits, password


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
def build_browser_task(
    confirmed_task: str,
    facts: "KnownFacts | None" = None,
    login_identifier: str = "",
    login_password: str = "",
) -> str:
    """
    login_identifier/login_password come from CredentialStore via
    collect_login_credentials() — one account per user, never a single
    hardcoded account. login_identifier is a phone number when captured
    via voice, or a phone number or email when captured via the text
    pop-up login. They're passed in explicitly (not via `facts`) so the
    password never ends up in KnownFacts.summary(), which is both
    printed to the console during fact extraction and echoed back into
    KNOWN USER DATA — neither of which should ever show a password.
    """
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
        "Whenever you need a value that is NOT listed in KNOWN USER DATA above, call the\n"
        "ask_user tool with your question as its argument. Do NOT click anything or navigate\n"
        "anywhere while waiting — the tool call itself pauses you until the answer arrives,\n"
        "and its result tells you what the user said. Use that answer immediately and continue\n"
        "the task from exactly where you left off — you are never restarted.\n"
        "\n"
        "GENERAL STEPS:\n"
        "1. Go to https://irembo.gov.rw/home/citizen/all_services\n"
        "2. Change the language to English before doing anything else.\n"
        f"3. Login using this phone number or email: <{login_identifier}>, password <{login_password}>.\n"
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
        "- Never guess personal data. Use KNOWN USER DATA or ask via the ask_user tool.\n"
        "- Ask for one piece of information at a time.\n"
        "- After the ask_user tool returns an answer, continue from the current page immediately.\n"
        "- Never navigate back to the homepage mid-task.\n"
        "- Never restart or open a new tab once the task has begun."
    )


def make_ask_user_tools(controller: "BrowserAgentController") -> Tools:
    """
    Builds a Tools() instance with a single custom action, ask_user, bound
    to the given BrowserAgentController.

    WHY THIS REPLACES THE OLD "WAITING_FOR_USER:" TEXT MARKER APPROACH:
    Previously, when the agent needed input, it printed a special text
    string, and our code detected that string, then built a brand-new
    Agent object with an updated task description and called agent.run()
    again. Each new Agent had NO memory of the previous run's steps —
    only whatever we could cram into the task text (e.g. "don't go back
    to homepage"). The LLM had no real memory of where it was, so it
    would sometimes re-navigate or repeat steps: effectively "starting
    over" even though the code intended to continue.

    Here, ask_user is a genuine browser-use tool/action. When the LLM
    calls it mid-task, THIS SAME COROUTINE just awaits an asyncio.Queue
    until the main voice loop supplies an answer — the agent.run() call
    that's already in progress simply pauses at that await point. Nothing
    is recreated: the same Agent object, the same step history, the same
    open browser page, and the same current-page memory all persist
    exactly as they were. When the answer arrives, the tool call returns
    it as a normal ActionResult, which becomes part of the agent's own
    history/memory like any other action result, and it continues its
    existing run loop from there — a true continuation, not a restart.
    """
    tools = Tools()

    @tools.action(
        description=(
            "Ask the human user a question when you need a piece of information "
            "that is not already given in KNOWN USER DATA (for example a district, "
            "a reason for the request, or a confirmation). This call waits for the "
            "user's spoken answer and returns it to you — you are not restarted or "
            "paused in any way that loses your progress; simply continue with the "
            "returned answer once you have it."
        )
    )
    async def ask_user(question: str) -> ActionResult:
        answer = await controller.request_user_input(question)
        return ActionResult(
            extracted_content=f"User answered: {answer}",
            long_term_memory=f"Asked the user: '{question}'. They answered: {answer}",
        )

    return tools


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

    KEY DESIGN POINT (fixes the "starts all over" problem):
    The Agent object is created ONCE, in _agent_coroutine, and agent.run()
    is called exactly ONCE. When the agent needs information it doesn't
    have, it calls the ask_user tool (see make_ask_user_tools), which
    awaits request_user_input() below — an await on an asyncio.Queue that
    lives inside THIS SAME coroutine/event loop. That await doesn't kill
    or restart anything: it just pauses that one tool call until the main
    voice loop supplies an answer via provide_answer(). The agent's step
    history, current page, and task memory are completely untouched, so
    when the answer arrives the agent continues exactly where it left
    off — a real continuation, not a fresh run with a rewritten task.

    Queues
    ------
    _result_q    : (status: str, payload: str) — posted when the agent finishes
    _input_req_q : str — question posted by the ask_user tool, for the voice loop to relay
    _answer_ready: asyncio.Queue[str] — created inside the agent's own event
                   loop; the ask_user tool awaits this, and provide_answer()
                   delivers into it via call_soon_threadsafe (since
                   provide_answer is called from a different thread).
    """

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

        self._stop_event  = threading.Event()

        self._thread : threading.Thread | None = None
        self._loop   : asyncio.AbstractEventLoop | None = None
        self._agent  : Agent | None = None
        # Created inside _agent_coroutine, once the event loop is running.
        self._answer_ready: asyncio.Queue | None = None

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
        """Pauses the underlying browser-use Agent directly (real API, no polling flag)."""
        if self._agent is not None:
            try:
                self._agent.pause()
            except Exception as e:
                print(f"[BrowserAgent] pause() error: {e}")

    def resume(self):
        if self._agent is not None:
            try:
                self._agent.resume()
            except Exception as e:
                print(f"[BrowserAgent] resume() error: {e}")

    def stop(self):
        self._stop_event.set()
        if self._agent is not None:
            try:
                self._agent.stop()
            except Exception as e:
                print(f"[BrowserAgent] stop() error: {e}")
        # Unblock ask_user if it's currently awaiting an answer, so the
        # coroutine can exit cleanly instead of hanging forever.
        if self._loop is not None and self._answer_ready is not None:
            self._loop.call_soon_threadsafe(self._answer_ready.put_nowait, "")

    def provide_answer(self, answer: str):
        """
        Called by the main (voice) thread to hand the user's answer back
        to whichever ask_user call is currently awaiting one. Uses
        call_soon_threadsafe because this runs on a different thread than
        the agent's own event loop.
        """
        if self._loop is not None and self._answer_ready is not None:
            self._loop.call_soon_threadsafe(self._answer_ready.put_nowait, answer)
        else:
            print("[BrowserAgent] provide_answer() called before agent was ready — dropped.")

    def result_queue(self) -> queue.Queue:
        return self._result_q

    def input_request_queue(self) -> queue.Queue:
        return self._input_req_q

    # ── Called from inside the ask_user tool (same event loop) ────
    async def request_user_input(self, question: str) -> str:
        """
        Posts `question` to the main loop via the thread-safe
        _input_req_q, then awaits an answer on _answer_ready. This is the
        actual pause point — it suspends only the current tool call, not
        the agent's browser state or step history.
        """
        self._input_req_q.put(question)
        answer = await self._answer_ready.get()
        return answer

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
        Creates the Agent ONCE (with the ask_user tool bound to this
        controller) and calls agent.run() ONCE. All question/answer
        exchanges happen through ask_user tool calls mid-run, so there is
        exactly one continuous agent session for the whole task —
        matching how a human would actually work through the form without
        losing their place.
        """
        # Must be created here, inside the running event loop, so the
        # ask_user tool (which runs in this same loop) can await it and
        # provide_answer's call_soon_threadsafe targets the right loop.
        self._answer_ready = asyncio.Queue()

        llm   = _make_browser_llm()
        tools = make_ask_user_tools(self)

        self._agent = Agent(
            task=self._base_task,
            llm=llm,
            browser=self._browser,
            tools=tools,
            max_actions_per_step=10,
            # Default step_timeout (180s) can be too short if the user
            # takes a while to answer aloud — listen_for_answer alone can
            # wait up to 60-90s, plus LLM round-trips on top of that.
            # Raised so a slow spoken answer doesn't get treated as a
            # stuck/failed step.
            step_timeout=240,
        )

        try:
            history = await self._agent.run(max_steps=50)
        except Exception as exc:
            print(f"[BrowserAgent] agent.run error: {exc}")
            return f"Error during browser task: {exc}"

        if history and hasattr(history, "final_result"):
            return history.final_result() or ""
        elif history:
            return str(history)
        return ""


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
def handle_request(initial_utterance: str, login_identifier: str, login_password: str) -> bool:
    convo_history: list = [{"role": "user", "content": initial_utterance}]

    confirmed_task = conversation_loop(convo_history)
    if not confirmed_task:
        return False

    facts = KnownFacts()
    extract_facts_async(convo_history, facts)

    browser      = Browser()
    browser_task = build_browser_task(confirmed_task, facts, login_identifier, login_password)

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
                controller.provide_answer(cached_answer)
                is_paused = False
                continue

            rephrase_question(raw_q, convo_history)
            answer = listen_for_answer()
            if answer is None:
                speak("I didn't hear you. Please say your answer now.")
                answer = listen_for_answer(timeout=90)
            if answer is None:
                speak("I still couldn't hear you. I'll skip this step for now.")
                controller.provide_answer("")
                is_paused = False
                continue

            quick_ack("answer")
            extract_facts_async(
                convo_history + [{"role": "user", "content": answer}],
                facts,
            )
            controller.provide_answer(answer)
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

    # Identify which Irembo account this session belongs to. Asked once
    # per run (not per request) so repeat tasks in one sitting don't
    # re-prompt for it. collect_login_credentials() first asks whether to
    # log in by voice or by typing into a pop-up window (choose_login_method),
    # then dispatches accordingly. See that function for why the password
    # itself never touches convo_history or the console log, and for the
    # continue-vs-switch-account behavior in each flow.
    credentials = collect_login_credentials()
    if credentials is None:
        speak("I couldn't get your account details. Please restart me and try again.")
        return
    login_identifier, login_password = credentials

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

        if handle_request(command, login_identifier, login_password):
            farewell_history: list = [{"role": "user", "content": "Session ending."}]
            convo_acknowledge("Say goodbye. One sentence only.", farewell_history)
            break


if __name__ == "__main__":
    main()