import os
import re
import asyncio
import threading
import queue
import collections
import time
import json
import math

import torch
import webrtcvad
import sounddevice as sd
import numpy as np
from transformers import (
    VitsModel,
    AutoTokenizer,
    Wav2Vec2BertProcessor,
    Wav2Vec2BertForCTC,
)
from anthropic import Anthropic, APITimeoutError, APIConnectionError, APIStatusError
from dotenv import load_dotenv
from browser_use import Agent, Browser, ChatAnthropic, Tools, ActionResult
from cryptography.fernet import Fernet


try:
    import tkinter as tk
    _TKINTER_AVAILABLE = True
except Exception:
    _TKINTER_AVAILABLE = False

load_dotenv()

LLM_API_KEY   = os.getenv("LLM_API_KEY")
LLM_BASE_URL  = "https://ai-gateway.andrew.cmu.edu"
MODEL         = "gpt-5.4-mini"      # used for both convo LLM and browser LLM
FAST_MODEL    = "gemini-2.5-flash"  # lightweight extraction / resolution calls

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

# ── Local Kinyarwanda model names ─────────────────────────────────
STT_MODEL_NAME = os.getenv("KIN_STT_MODEL", "badrex/w2v-bert-2.0-kinyarwanda-asr-1000h")
TTS_MODEL_NAME = os.getenv("KIN_TTS_MODEL", "Leonard250/mms-tts-kin-finetuned")

_TORCH_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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
LISTENING_ENABLED = False

_listening_lock   = threading.Lock()

_tts_finished_at: float = 0.0
# How long after TTS finishes before the mic re-opens. Same rationale as
# the Piper build: clears speaker ring-out on open speakers; lower this
# (e.g. 0.05-0.1) if you're on headphones with no acoustic leakage.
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
_mic_state_lock  = threading.Lock()
_mic_was_open    = False

def _mic_open_transitioned() -> bool:
    """
    Returns True the first time this is called after the mic goes from
    closed to open. Thread-safe.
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
# TTS — Kinyarwanda VITS (facebook/mms-tts-kin)
# Persistent model + persistent output stream, built once and reused.
# ================================================================
_tts_model      = None
_tts_tokenizer  = None
_tts_stream     = None
_tts_lock       = threading.Lock()
_tts_call_count = 0

# FIX: this constant was referenced in speak() but never defined, which
# raised a NameError on every single call. That NameError was caught by
# the broad `except Exception` below and only printed to the console as
# "[TTS error] ...", so text would print and print(...) would run, but
# _synthesize()/stream.write() never executed -> no audio, no visible
# crash. Defining it here fixes the silent-TTS bug.
_TTS_REBUILD_EVERY = 50   # rebuild the output stream every N speak() calls


def _build_tts_model():
    print(f"[TTS] Loading Kinyarwanda VITS model '{TTS_MODEL_NAME}' on {_TORCH_DEVICE}...")
    model = VitsModel.from_pretrained(TTS_MODEL_NAME).to(_TORCH_DEVICE)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(TTS_MODEL_NAME)
    return model, tokenizer


def _build_tts_stream(sample_rate: int) -> sd.OutputStream:
    # VITS returns float32 waveforms in roughly [-1, 1], unlike Piper's
    # int16 PCM chunks — so this persistent stream is float32, not int16.
    stream = sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32")
    stream.start()
    return stream


def _get_tts_model():
    global _tts_model, _tts_tokenizer
    if _tts_model is None:
        _tts_model, _tts_tokenizer = _build_tts_model()
    return _tts_model, _tts_tokenizer


def _get_tts_stream() -> sd.OutputStream:
    global _tts_stream
    if _tts_stream is None:
        model, _ = _get_tts_model()
        _tts_stream = _build_tts_stream(model.config.sampling_rate)
    return _tts_stream


def _synthesize(text: str, model, tokenizer) -> np.ndarray:
    inputs = tokenizer(text, return_tensors="pt").to(_TORCH_DEVICE)
    with torch.inference_mode():
        output = model(**inputs).waveform
    return output.squeeze().float().cpu().numpy()


def speak(text: str):
    """
    Speak Kinyarwanda text using a persistent VITS model + persistent
    sounddevice output stream. Both are built once (on first call) and
    reused thereafter, so per-call cost is just synthesis + playback —
    no per-utterance model load or device open. Unlike Piper, VITS
    computes the FULL waveform before returning (no chunk-by-chunk
    streaming), so there's no early-start-of-playback benefit here; the
    persistent stream still saves the 100-300ms device open/close cost
    that mattered for turn-taking latency.
    """
    global _tts_finished_at, _tts_stream, _tts_call_count
    if not text:
        return
    print(f"\n🤖 {text}")
    set_listening(False)
    try:
        with _tts_lock:
            _tts_call_count += 1
            if _tts_call_count % _TTS_REBUILD_EVERY == 0:
                print("[TTS] Periodic stream rebuild (safety net)")
                try:
                    if _tts_stream is not None:
                        _tts_stream.stop()
                        _tts_stream.close()
                except Exception:
                    pass
                _tts_stream = None

            model, tokenizer = _get_tts_model()
            stream = _get_tts_stream()
            try:
                audio = _synthesize(text, model, tokenizer)
                stream.write(audio)
            except Exception as e:
                print(f"[TTS error] {e} — rebuilding stream and retrying once")
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
                _tts_stream = _build_tts_stream(model.config.sampling_rate)
                audio = _synthesize(text, model, tokenizer)
                _tts_stream.write(audio)

    except Exception as e:
        import traceback
        print(f"[TTS error] {e}")
        traceback.print_exc()
    finally:
        _tts_finished_at = time.monotonic()
        set_listening(True)


# ================================================================
# STATIC ACK PHRASES  (Kinyarwanda — DRAFT, please have reviewed)
# ================================================================
_ACK_PHRASES: dict[str, str] = {
    "start":   "Ndabikoreraho.",
    "pause":   "Nahagaritse — vuga 'komeza' igihe uziteguye.",
    "resume":  "Ndakomeza.",
    "stop":    "Byahagaritswe.",
    "answer":  "Yego, nabyumvise.",
    "generic": "Nabyumvise.",
}

def quick_ack(key: str = "generic"):
    speak(_ACK_PHRASES.get(key, _ACK_PHRASES["generic"]))


# ================================================================
# STT — VAD-based recording + local Kinyarwanda Wav2Vec2-BERT CTC
# ================================================================
_vad    = webrtcvad.Vad(2)
voice_q: queue.Queue = queue.Queue()

# ── Sensitive-input capture (passwords, etc.) ─────────────────────
_suppress_transcript_log = threading.Event()

_stt_processor  = None
_stt_model      = None
_stt_load_lock  = threading.Lock()


def _get_stt_model():
    global _stt_processor, _stt_model
    # Belt-and-suspenders: even with the listening-gate fix above
    # preventing the mic worker from calling this during warmup, a lock
    # here means two threads can never both pass the "is None" check and
    # both start from_pretrained() at once.
    with _stt_load_lock:
        if _stt_model is None:
            print(f"[STT] Loading Kinyarwanda ASR model '{STT_MODEL_NAME}' on {_TORCH_DEVICE}...")
            _stt_processor = Wav2Vec2BertProcessor.from_pretrained(STT_MODEL_NAME)
            _stt_model     = Wav2Vec2BertForCTC.from_pretrained(STT_MODEL_NAME).to(_TORCH_DEVICE)
            _stt_model.eval()
        return _stt_processor, _stt_model


# PLACEHOLDER — see the module docstring's "HALLUCINATION FILTER" note.
# This is a short, conservative starting set, not a validated list for
# this specific model. Build the real list from the
# "[VAD] Hallucination filtered: '...'" console output over real use.
_HALLUCINATIONS = {
    "", ".", "..", "...", "e", "ee", "eee", "mm", "mmh", "hmm", "hm",
}


def _record_until_silence(stream: sd.InputStream,
                           samplerate=SAMPLE_RATE,
                           frame_ms=FRAME_MS):
    """
    Reads from an ALREADY-OPEN InputStream (passed in) until a full
    utterance has been captured, using VAD + a short lookback ring buffer
    to catch the very start of speech. Unchanged from the English build —
    VAD is language-agnostic.
    """
    frame_size = int(samplerate * frame_ms / 1000)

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


def _pcm_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """int16 mic PCM -> float32 in [-1, 1], the format
    Wav2Vec2BertProcessor expects (matching the standalone demo script's
    librosa/processor pipeline)."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    return samples / 32768.0


def _transcribe(pcm_bytes: bytes) -> str:
    """
    Local Kinyarwanda transcription. Replaces the old
    _pcm_to_wav() + requests.post() round-trip to the CMU Gateway
    entirely — no network call, no WAV encoding needed. Audio from
    _record_until_silence is already at SAMPLE_RATE (16000 Hz), which
    matches what this model expects, so no resampling step is needed
    here (the standalone demo script resamples defensively in case its
    recording sample rate ever changes — this pipeline's recording rate
    is fixed at 16000 Hz by SAMPLE_RATE, so it's skipped).
    """
    processor, model = _get_stt_model()
    audio = _pcm_to_float32(pcm_bytes)

    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    input_features = inputs.input_features.to(_TORCH_DEVICE)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(_TORCH_DEVICE)

    with torch.no_grad():
        if attention_mask is not None:
            logits = model(input_features, attention_mask=attention_mask).logits
        else:
            logits = model(input_features).logits

    predicted_ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(predicted_ids)[0].strip()


def _voice_worker():
    """
    Background thread: record → transcribe → push to voice_q.
    Unchanged in structure from the English build — only _transcribe()
    underneath is now local instead of a network call.
    """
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
                text = _transcribe(pcm)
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
    printed to the console. Use for passwords. Caller is responsible for
    not appending the result to convo_history.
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
    """
    while not voice_q.empty():
        voice_q.get_nowait()

    print(f"   [Waiting for your answer — {timeout:.0f}s timeout...]")
    try:
        return voice_q.get(timeout=timeout)
    except queue.Empty:
        print("   [listen_for_answer] Timed out — no speech detected.")
        return None


def classify_command(text: str):
    """
    Kinyarwanda command keywords — DRAFT, please review. Kept as simple
    substring matching (same approach as the English build) rather than
    routing through the LLM, since these are safety-relevant controls
    (pause/stop/exit) that should work even if the LLM call is slow or
    failing.
    """
    t = text.lower()
    if any(w in t for w in ("hagarara", "tegereza", "reka")):           return "pause"
    if any(w in t for w in ("komeza", "genda")):                        return "resume"
    if any(w in t for w in ("hagarika", "kuraho")):                     return "stop"
    if any(w in t for w in ("gusohoka", "muraho", "ndagiye")):          return "exit"
    return None


# ================================================================
# CONVO AGENT  (Anthropic / Claude — unchanged, LLM stays on CMU Gateway)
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
- Ukoresha ino serivisi avuga ikinyarwanda gusa.
- You must ALWAYS respond in Kinyarwanda ("message" field). Never switch
  to English or French, even if the transcription looks ambiguous or
  contains stray English/French words — treat it as Kinyarwanda anyway
  and respond in Kinyarwanda.

BREVITY IS YOUR MOST IMPORTANT RULE:
- Every "message" field MUST be 1-2 short sentences MAX. No exceptions.
- Don't ask the user anything not relevant to the service they want — get
  everything possible from the supporting_document you're connected to.
- Never repeat information already stated.
- Never greet again mid-conversation.
- Never explain what you are about to do — just do it.
- Confirmations must be one short sentence only.
- Do NOT ask for Irembo login credentials — that's handled separately,
  before this conversation even starts. Never ask for or reference a
  password in any message.
- After collecting all required information, read it back to the user for
  confirmation using "ask_user". Wait for explicit confirmation before
  proceeding.
- Once the user confirms, return "start_task" immediately.
- Error messages: one sentence problem, one sentence fix.

You always respond in JSON with one of these shapes:

1. {"action": "clarify",    "message": "<one short Kinyarwanda question only>"}
2. {"action": "ask_user",   "message": "<one short Kinyarwanda question only>"}
3. {"action": "start_task", "message": "<one Kinyarwanda sentence max>", "task": "<full browser instruction, in English is fine>"}
4. {"action": "done",       "message": "<one or two Kinyarwanda sentences with reference number if available>"}
5. {"action": "error",      "message": "<one Kinyarwanda sentence problem, one sentence fix>"}
6. {"action": "status",     "message": "<one Kinyarwanda sentence only>"}

COLLECTION RULES:
- Ask for ONE piece of information per turn using "ask_user".
- Use "clarify" only when the user's reply is ambiguous.
- Use "ask_user" to recap all collected data and ask for confirmation
  before starting.
- Use "start_task" only after the user has explicitly confirmed.
- Never output anything outside the JSON object.
- The "message" field is always in Kinyarwanda, regardless of how the
  input transcription looked.
"""

# Fallback messages — Kinyarwanda DRAFT, please review.
_FALLBACK_RESPONSES = [
    "Ihangane, mfite ikibazo cya tekiniki sindi kumva neza ibyo wavuze. Mfasha usubiremo",
    "Sinabyumvishije neza. Ongera ugerageze.",
    "Habaye ikibazo kuri sisitemu. Tegereza gato hanyuma ugerageze nanone.",
]
_fallback_idx = 0

def _next_fallback() -> str:
    global _fallback_idx
    msg = _FALLBACK_RESPONSES[_fallback_idx % len(_FALLBACK_RESPONSES)]
    _fallback_idx += 1
    return msg



def load_supporting_doc(path="supporting_document.txt"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "the supporting document for conversational RAG was not found."


from model2vec import StaticModel
import numpy as _np

_RETRIEVAL_TOP_K = 1

_EMBED_MODEL_NAME = "minishlab/potion-base-8M"
_embed_model: StaticModel | None = None


def _get_embed_model() -> StaticModel:
    global _embed_model
    if _embed_model is None:
        print(f"[RAG] Loading static embedding model '{_EMBED_MODEL_NAME}'...")
        _embed_model = StaticModel.from_pretrained(_EMBED_MODEL_NAME)
    return _embed_model


def chunk_by_service(text: str) -> list[str]:
    pattern = re.compile(r"\n(?=\d{1,2}\.\s+[A-Z])")
    parts = pattern.split(text.strip())
    chunks = [p.strip() for p in parts if p.strip()]
    return chunks if chunks else [text.strip()]



_SERVICE_KEYWORDS: dict[str, list[str]] = {
    "Icyemezo cy' amavuko":            ["icyemezo cy' amavuko"],
    "Inyandiko y ivuko":                 ["Inyandiko y ivuko"],
    "icyemezo cy uko uri ingaragu":  ["icyangombwa cy uko ndi ingaragu", "icyemezo cy uko uri ingaragu", "ikirango/ igihamya cyuko ndi ingaragu "],
    "Icyemezo cy' uko umuntu ariho":   ["icyemezo cyuko ndiho", "ndiho", "icyangombwa cyuko ndi muzima"],
    "Ibizamini bya Laboratwari":              ["Ibizamini bya laboratwari", "ibizamini bya labo", "Ibizamini by ubuzima"],
    "urukingo rwa yellow fever":                 ["yellow fever", "urukingo", "kwikingiza"],
    "Ubwenegihugu":   ["icyangombwa cy ubwenegihugu", "icyemezo cy ubwenegihugu", "ubwenegihugu"],
    "icyemezo cy umwirondoro wuzuye": ["icyemezo cy umwirondoro wuzuye", "umwirondoro wuzuye"],
    "gusimbuza indangamuntu yatakaye":   ["gusimbuza indangamuntu", "nataye indangamuntu", "nabuze indangamuntu"],
    "serivisi za noteri z umurenge":       ["serivisi za noteri", "noteri ku murenge", "Serivisi za noteri z umurenge"],
    "Kwiyandikisha gukora ikizamini cyo gutwara ibinyabiziga": ["ibinyabiziga", "ikizamini cyo gutwara", "ikizamini cyo gutwara ibinyabiziga"],
}


def _keyword_match_chunk(query: str, chunks: list[str]) -> str | None:
    q = query.lower()
    for _service, keywords in _SERVICE_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            for kw in keywords:
                for chunk in chunks:
                    if kw in chunk.lower():
                        return chunk
    return None


SUPPORTING_DOC = load_supporting_doc()
DOC_CHUNKS     = chunk_by_service(SUPPORTING_DOC)

_chunk_embeddings = _get_embed_model().encode(DOC_CHUNKS)
_chunk_embeddings = _chunk_embeddings / _np.linalg.norm(
    _chunk_embeddings, axis=1, keepdims=True
)
_get_embed_model().encode(["warmup"])

print(f"[RAG] Static-embedding semantic index ready ({len(DOC_CHUNKS)} service chunks).")

_SIMILARITY_FLOOR = 0.30
_rag_cache: dict[str, str] = {}


def retrieve_relevant_chunks(query: str,
                              chunks: list[str],
                              k: int = _RETRIEVAL_TOP_K) -> list[str]:
    if not chunks:
        return []
    query_emb = _get_embed_model().encode([query])[0]
    query_emb = query_emb / _np.linalg.norm(query_emb)
    sims      = _chunk_embeddings @ query_emb
    top_idx   = _np.argsort(sims)[::-1][:k]
    print(f"[RAG] top similarity for '{query[:60]}' = {sims[top_idx[0]]:.3f}")
    results   = [chunks[i] for i in top_idx if sims[i] >= _SIMILARITY_FLOOR]
    if not results:
        results = [chunks[top_idx[0]]]
    return results


def get_rag_context(query: str) -> str:
    key = query.strip().lower()
    if key in _rag_cache:
        return _rag_cache[key]

    keyword_hit = _keyword_match_chunk(query, DOC_CHUNKS)
    if keyword_hit is not None:
        _rag_cache[key] = keyword_hit
        return keyword_hit

    top_chunks      = retrieve_relevant_chunks(query, DOC_CHUNKS)
    result          = "\n\n".join(top_chunks)
    _rag_cache[key] = result
    return result


def _parse_llm_response(raw: str) -> dict:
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



_CRED_STORE_PATH = os.getenv("IREMBO_CRED_STORE_PATH", "irembo_credentials.enc")
_CRED_KEY_ENV    = "IREMBO_CRED_KEY"


class CredentialStore:
    """Encrypted at-rest store of Irembo accounts.

    On disk this is {"accounts": {identifier: password}, "last_used": str|None}.
    set() always overwrites any previous entry for that identifier.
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
        identifier = identifier.strip()
        self._data["accounts"][identifier] = password
        self._data["last_used"] = identifier
        self._save()

    def list_identifiers(self) -> list[str]:
        return list(self._data["accounts"].keys())

    def get_last_used(self) -> str | None:
        last_used = self._data.get("last_used")
        if last_used and last_used in self._data["accounts"]:
            return last_used
        return None

    def mark_used(self, identifier: str):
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
    """Kinyarwanda keyword classifier — DRAFT, please review."""
    t = text.lower()
    if any(w in t for w in ("indi", "ikindi", "guhindura", "gushaka indi")):
        return "new"
    if any(w in t for w in ("komeza", "yego", "ni yo", "egho", "ego", "nibyo")):
        return "continue"
    return None


def _classify_login_method(text: str) -> str | None:
    """Kinyarwanda keyword classifier — DRAFT, please review."""
    t = text.lower()
    if any(w in t for w in ("kwandika", "andika", "kuri ecran", "urupapuro")):
        return "text"
    if any(w in t for w in ("ijwi", "kuvuga", "vuga")):
        return "voice"
    return None


def choose_login_method() -> str:
    """
    Asks (in Kinyarwanda) whether to log in by voice or by typing into a
    pop-up window. Falls back to voice if tkinter isn't available or the
    answer can't be classified.
    """
    if not _TKINTER_AVAILABLE:
        return "voice"

    speak("Wifuza kwinjira ukoresheje ijwi, cyangwa urashaka gukoresha kwandika?")
    answer = listen_for_answer()
    method = _classify_login_method(answer) if answer else None
    if method is None:
        speak("Reka nkoreshe ijwi kugira ngo twinjire.")
        return "voice"
    return method


def _normalize_login_identifier(identifier: str) -> str:
    identifier = identifier.strip()
    if "@" in identifier:
        return identifier.lower()
    return re.sub(r"\D", "", identifier)


def _collect_credentials_via_popup(store: "CredentialStore") -> tuple[str, str] | None:
    """
    Text pop-up login. UI labels are Kinyarwanda DRAFT strings — please
    review. Behavior is unchanged from the English build: blank password
    reuses a saved one for that identifier; a typed password always
    overwrites whatever was stored before for that identifier.
    """
    result: dict[str, str] = {}

    root = tk.Tk()
    root.title("Kwinjira kuri Irembo")
    root.resizable(False, False)

    tk.Label(root, text="Nimero ya telefoni cyangwa imeyili", anchor="w").grid(
        row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(12, 0)
    )
    identifier_entry = tk.Entry(root, width=32)
    identifier_entry.grid(row=1, column=0, columnspan=2, padx=12, pady=(0, 6))
    identifier_entry.focus_set()

    status_label = tk.Label(root, text="", fg="#227722", wraplength=280, justify="left")
    status_label.grid(row=2, column=0, columnspan=2, sticky="w", padx=12)

    tk.Label(root, text="Ijambo ry'ibanga", anchor="w").grid(
        row=3, column=0, columnspan=2, sticky="w", padx=12, pady=(6, 0)
    )
    password_entry = tk.Entry(root, width=32, show="*")
    password_entry.grid(row=4, column=0, columnspan=2, padx=12, pady=(0, 2))

    tk.Label(
        root,
        text="singombwa kuzuza irindi jambo banga reka dukoreshe iriri mu bubiko.",
        fg="#666666", wraplength=280, justify="left", font=("TkDefaultFont", 8),
    ).grid(row=5, column=0, columnspan=2, sticky="w", padx=12, pady=(0, 8))

    error_label = tk.Label(root, text="", fg="#cc3333", wraplength=280, justify="left")
    error_label.grid(row=6, column=0, columnspan=2, sticky="w", padx=12)

    def _on_identifier_change(_event=None):
        key = _normalize_login_identifier(identifier_entry.get())
        if key and store.get(key):
            status_label.config(
                text="Konti ibitswe yabonetse reka kuzuza ijambo banga kugirirangou ukoreshe iryabitswe"
                     "cyangwa ushyiremo indi konti."
            )
        else:
            status_label.config(text="")

    identifier_entry.bind("<KeyRelease>", _on_identifier_change)

    def _submit(_event=None):
        key      = _normalize_login_identifier(identifier_entry.get())
        password = password_entry.get()

        if not key:
            error_label.config(text="Nyamuneka andika nimero ya telefoni cyangwa imeyili.")
            return

        if not password:
            saved = store.get(key)
            if not saved:
                error_label.config(text="Nta jambo ry'ibanga ribitswe kuri iyi konti — nyamuneka ryandike.")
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
    tk.Button(button_frame, text="Injira", width=12, command=_submit).grid(row=0, column=0, padx=4)
    tk.Button(button_frame, text="Hagarika", width=12, command=_cancel).grid(row=0, column=1, padx=4)

    root.bind("<Return>", _submit)
    root.protocol("WM_DELETE_WINDOW", _cancel)

    root.mainloop()

    if "identifier" not in result:
        return None
    return result["identifier"], result["password"]


def _offer_existing_account(store: "CredentialStore") -> tuple[str, str] | str | None:
    """
    Runs before anything else about login. If a saved account exists,
    names it (Kinyarwanda, DRAFT) and asks whether to continue with it or
    log in with a different one.
    """
    identifiers = store.list_identifiers()
    if not identifiers:
        return None

    highlighted = store.get_last_used() or identifiers[-1]
    password    = store.get(highlighted)
    if password is None:
        return None

    speak(
        f"Mbonye konti ibitswe kuri {highlighted}. "
        "Wifuza gukomeza kuri iyi konti, cyangwa winjire ukoresheje indi?"
    )
    answer = listen_for_answer()
    choice = _classify_login_choice(answer) if answer else None

    if choice == "new":
        speak("Sawa, reka dushake indi konti.")
        return "new"

    if choice is None:
        speak("Sinabyumvishije neza, ndakomeza nkoresheje konti ibitswe.")

    store.mark_used(highlighted)
    speak("Ndakomeza nkoresheje konti yawe ibitswe.")
    return highlighted, password


def collect_login_credentials() -> tuple[str, str] | None:
    """
    Top-level entry point for identifying which Irembo account this
    session should use. Unchanged in logic from the English build.
    """
    store = _get_credential_store()

    existing = _offer_existing_account(store)
    if existing not in (None, "new"):
        return existing

    method = choose_login_method()

    if method == "text":
        creds = _collect_credentials_via_popup(store)
        if creds is None:
            speak("Kwinjira byahagaritswe.")
            return None
        speak("Nabyumvise — winjiye.")
        return creds

    return _collect_login_credentials_via_voice(store)


def _collect_login_credentials_via_voice(store: "CredentialStore") -> tuple[str, str] | None:
    """
    Voice-driven login flow. Passwords captured via
    listen_for_sensitive_answer() (never logged, never added to
    convo_history). Kinyarwanda strings below are DRAFT — this is the
    most sensitive UX path in the app, please have it reviewed.
    """
    while True:
        speak("Konti yawe ya Irembo yanditswe kuri nimero ki ya telefoni?")
        phone = listen_for_answer()
        if not phone:
            speak("Sinumvise nimero ya telefoni. Reka tugerageze nanone.")
            return None

        digits   = re.sub(r"\D", "", phone)
        password = store.get(digits)

        if not password:
            speak(
                "Nta jambo ry'ibanga ribitswe kuri iyi nimero. "
                "Nyamuneka vuga ijambo ry'ibanga rya Irembo, ndaribika neza kugira ngo utazongera kurivuga."
            )
            password = listen_for_sensitive_answer()
            if not password:
                speak("Sinumvise. Reka tugerageze nanone.")
                return None
            store.set(digits, password)
            speak("Byabitswe. Nzakoresha iyi konti uhereye ubu.")
            return digits, password

        speak(
            "mbonye dusanzwe dufite ino nimero ya telefoni mu bubiko, mbese urifuza tukomeze n iyi konti"
        )
        choice_text = listen_for_answer()
        choice = _classify_login_choice(choice_text) if choice_text else None

        if choice == "new":
            speak("Sawa, reka dukoreshe indi konti.")
            continue

        if choice is None:
            speak("Sinabyumvishije neza, ndakomeza nkoreshe konti yawe dufite mu bubiko.")

        speak("Nabyumvise — ndakoresha konti yawe dufite mu bubiko.")
        return digits, password


# ================================================================
# CONVERSATION LOOP  (unchanged)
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
                speak("Sinumvise ikintu. Wongere uvuge ibyo wavuze?")
                continue
            convo_history.append({"role": "user", "content": answer})


# ================================================================
# convo_acknowledge — greetings  (unchanged)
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
# BROWSER TASK BUILDER  (unchanged — task text stays English since it's
# read by the browser-use LLM, not spoken to the user)
# ================================================================
def build_browser_task(
    confirmed_task: str,
    facts: "KnownFacts | None" = None,
    login_identifier: str = "",
    login_password: str = "",
) -> str:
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
        "2. Change the language to Kinyarwanda before doing anything else.\n"
        f"3. Login using this phone number or email: <{login_identifier}>, password <{login_password}>.\n"
        "4. Login BEFORE navigating to the service.\n"
        "5. Find the relevant service and click Apply.\n"
        "6. Use KNOWN USER DATA for National ID and phone number.\n"
        "7. Fill the application form using KNOWN USER DATA wherever possible.\n"
        "for the reason of application if required, if the user has entered a reason which is not one of the options please "
        "choose other and then specify the reason in the text area that appears after choosing other. "
        "8. Submit the form.\n"
        "9. pay with the same phone number."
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
    """Unchanged from the English build — see original inline rationale
    preserved here about why this replaces the old text-marker approach."""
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



def _make_browser_llm() -> ChatAnthropic:
    return ChatAnthropic(
        model=MODEL,
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
    )


class BrowserAgentController:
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
        self._answer_ready: asyncio.Queue | None = None

    def start(self) -> threading.Thread:
        self._thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name="browser-agent",
        )
        self._thread.start()
        return self._thread

    def pause(self):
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
        if self._loop is not None and self._answer_ready is not None:
            self._loop.call_soon_threadsafe(self._answer_ready.put_nowait, "")

    def provide_answer(self, answer: str):
        if self._loop is not None and self._answer_ready is not None:
            self._loop.call_soon_threadsafe(self._answer_ready.put_nowait, answer)
        else:
            print("[BrowserAgent] provide_answer() called before agent was ready — dropped.")

    def result_queue(self) -> queue.Queue:
        return self._result_q

    def input_request_queue(self) -> queue.Queue:
        return self._input_req_q

    async def request_user_input(self, question: str) -> str:
        self._input_req_q.put(question)
        answer = await self._answer_ready.get()
        return answer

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
        self._answer_ready = asyncio.Queue()

        llm   = _make_browser_llm()
        tools = make_ask_user_tools(self)

        self._agent = Agent(
            task=self._base_task,
            llm=llm,
            browser=self._browser,
            tools=tools,
            max_actions_per_step=10,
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
# KNOWN FACTS STORE  (unchanged)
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
You are a data-extraction assistant. Given a conversation history (in
Kinyarwanda), extract any personal user data that was explicitly stated.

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
# RESULT NARRATOR — speaks the browser outcome to the user (unchanged
# structurally; the LLM will naturally reply in Kinyarwanda per
# CONVERSATION_SYSTEM)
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
            "content": "Please summarise the outcome for the user in one friendly Kinyarwanda sentence."
        })
        action  = convo_call(convo_history)
        message = action.get("message", "Igikorwa cyarangiye.")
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
            f"Please rephrase it as a warm natural Kinyarwanda voice question."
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
# MAIN TASK HANDLER  (unchanged structurally)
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

    controller   = BrowserAgentController(browser_task, browser, convo_history)
    agent_thread = controller.start()
    done_q       = controller.result_queue()
    input_q      = controller.input_request_queue()
    is_paused    = False

    quick_ack("start")

    while True:
        try:
            status, payload = done_q.get(timeout=0.5)
            narrate_result(payload, convo_history)
            break
        except queue.Empty:
            pass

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
                speak("Sinakumvise. Nyamuneka vuga igisubizo cyawe ubu.")
                answer = listen_for_answer(timeout=90)
            if answer is None:
                speak("Sinakumvise nanone. Ndasimbukira iki gice by'igihe gito.")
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
                    speak("Igikorwa kiracyakomeje.")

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

    print("[Startup] Warming up local models (STT + TTS)...")
    try:
        _get_stt_model()
        _get_tts_stream()
    except Exception:
        import traceback
        print("[Startup] Model warmup failed — full traceback below:")
        traceback.print_exc()
        input("Press Enter to exit...")
        return


    set_listening(True)

    startup_history: list = []
    convo_acknowledge(
        "Greet the user in Kinyarwanda. Two sentences max: who you are, "
        "then kindly ask what they'd like to do.",
        startup_history,
    )
    time.sleep(0.1)

    credentials = collect_login_credentials()
    if credentials is None:
        speak("Ntabwo nabashije kubona amakuru ya konti yawe. Ongera utangire iyi serivisi nanone.")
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
            convo_acknowledge("Say goodbye in Kinyarwanda. One sentence only.", farewell_history)
            break

        if handle_request(command, login_identifier, login_password):
            farewell_history: list = [{"role": "user", "content": "Session ending."}]
            convo_acknowledge("Say goodbye in Kinyarwanda. One sentence only.", farewell_history)
            break


if __name__ == "__main__":
    main()