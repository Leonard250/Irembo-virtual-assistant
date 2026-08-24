"""
irembo_server.py  —  Irembo Voice Agent  (all-in-one, HTML embedded in Python)
===============================================================================
Setup:
    pip install flask flask-socketio python-dotenv requests
    pip install piper-tts                      # English bootstrap prompt
    pip install torch transformers              # Kinyarwanda bootstrap prompt
    pip install sounddevice webrtcvad numpy      # needed if you want the
                                    # language question to be answerable
                                    # by VOICE (not just the on-screen
                                    # buttons / typed text).

Run:
    python irembo_server.py

Then open http://localhost:5000 — NO separate HTML file needed.

Your agents must be named:
    main.py       — the English build (see main.py's own module docstring)
    main_kin.py   — the Kinyarwanda build (see main_kin.py's own module docstring)
both living in this same folder.

LANGUAGE SELECTION (this build)
--------------------------------
Previously this server auto-discovered a single agent file and ran it
immediately. Since there are now two separate builds — English (main.py)
and Kinyarwanda (main_kin.py) — a session now starts with a short,
bilingual language-selection step instead of jumping straight into
either agent:

  1. An English prompt plays first: "...would you like to continue in
     English? Say 'English', or use the English button."
  2. A Kinyarwanda prompt plays next: "Mbese mwifuza gukoresha
     Ikinyarwanda? ..."
  3. The user can answer any of three ways, whichever is easiest for
     them: say it out loud, type "english" / "kinyarwanda" into the
     message box, or tap one of the two language buttons that appear
     on screen during this step.

Only once a language is chosen does the server import and run the
matching agent module (main.py or main_kin.py).

NO PYTTSX3, EVER. Both prompts are rendered with the SAME real models
the agents themselves use — never a generic fallback voice:
  - English prompt     -> Piper, loaded directly here with piper-tts
                           (same voice file main.py points at via
                           PIPER_MODEL_PATH / voices/en_US-amy-medium.onnx).
  - Kinyarwanda prompt  -> the same Kinyarwanda VITS model from the Hub
                           that main_kin.py uses (KIN_TTS_MODEL, default
                           "Leonard250/mms-tts-kin-finetuned").
Each is loaded directly with piper-tts / transformers here in the
server, rather than by importing the full main.py / main_kin.py module
— importing either of those pulls in a lot of unrelated heavy stuff
(browser-use, the RAG index, the credential store, etc.), and if ANY of
that fails to import, the whole prompt used to silently fail with it.
Loading just the TTS engine directly avoids that entirely.

CACHE-KEYED-BY-TEXT (fix): prompt WAVs are now cached under a filename
derived from a hash of the prompt text itself (see _prompt_cache_path),
instead of a fixed "en_select_prompt.wav" / "kin_select_prompt.wav".
Previously, editing the prompt wording in _select_language() only
changed what was *displayed* in the transcript — the old cached WAV
kept playing the stale words forever, since "if not path.exists()"
never became true again for a fixed path. Now any wording change
produces a new hash and therefore a fresh render automatically. Old
cached files for retired wordings are simply orphaned on disk
(harmless — delete lang_prompts_cache/ periodically if you want to
clean them up).

If a model genuinely can't load (package not installed, no internet to
pull it from the Hub the first time, etc.), that prompt is shown as
text only in the transcript and NOT spoken — it does not fall back to
pyttsx3 or any other generic voice. Check the console output; it prints
exactly why loading failed.

LANGUAGE-SELECTION STT (this build)
------------------------------------
Voice recognition for the language answer itself runs TWO transcribers
on every recorded clip, not one:

  1. A LOCAL Kinyarwanda ASR model (badrex/w2v-bert-2.0-kinyarwanda-asr-1000h,
     a Wav2Vec2-BERT CTC model trained on 1000h of Kinyarwanda) — this is
     what actually lets someone say "Ikinyarwanda" and be understood
     correctly, since it carries no English bias.
  2. The general CMU Gateway STT endpoint (gpt-4o-transcribe) — kept
     as before, since it's the one that reliably catches English.

Both transcriptions are combined into one string before keyword
classification, so a match against either language's keywords succeeds
regardless of which model understood the utterance. This is a
best-effort, separate, single-purpose step — not either agent's own
full STT pipeline — and everything still degrades gracefully to the
on-screen buttons / typed text if models aren't available or nothing
is understood.

ONSET-CLIPPING FIX: earlier testing showed both transcribers correctly
agreeing on a truncated word (e.g. hearing 'anda' instead of
'Ikinyarwanda') — the dual-STT combination was working, but the VAD
was triggering too late and eating the first syllables of quieter
speech before "active" recording even started. Two changes address
this in _record_and_transcribe:
  - the pre-speech lookback ring buffer is now 500ms (was 300ms), so
    more audio before the detected onset is preserved and included,
  - the trigger threshold is now 30% of frames in the ring flagged as
    speech (was 50%), so onset is detected sooner on quieter audio,
  - webrtcvad now runs in mode 1 (was mode 2 / more aggressive), which
    is less likely to classify a soft syllable onset as silence.
If clipping persists after this, the most common remaining cause is
mic input gain — check Windows Sound Settings → Input → Device
Properties → Levels (or WSLg audio passthrough attenuation).

RESPONSIVE STOP FIX: the recording loop now checks stop_event inside
its polling loop, so if the answer already arrived via button/typed
text, the background voice-listening thread releases the mic
immediately instead of continuing to hold it open for up to
max_listen_s.

BROADER KEYWORD MATCH: _classify_lang_choice's Kinyarwanda keyword
list now also matches partial/stem forms ("nyarwand", "kiny"), as a
safety net for the occasional short/clipped ASR result even after the
onset-clipping fix above.

For quicker testing, /api/start also accepts a JSON body of
{"lang": "en"} or {"lang": "kin"} to skip the spoken prompts entirely
and jump straight into that agent.
"""
import os, sys, io, time, wave, queue, hashlib, collections, threading, importlib
from pathlib import Path
from flask import Flask, Response, jsonify, request
from flask_socketio import SocketIO, emit

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

import requests


try:
    from piper import PiperVoice
    _PIPER_AVAILABLE = True
except Exception:
    _PIPER_AVAILABLE = False
    print("[lang-select] piper-tts not installed — the English prompt "
          "will show as text only until this is installed. "
          "Install with: pip install piper-tts")

try:
    from transformers import VitsModel, AutoTokenizer
    import torch as _torch
    _VITS_AVAILABLE = True
except Exception:
    _VITS_AVAILABLE = False
    print("[lang-select] torch/transformers not available — the "
          "Kinyarwanda prompt will show as text only until these are "
          "installed. Install with: pip install torch transformers")


try:
    from transformers import Wav2Vec2BertProcessor, Wav2Vec2BertForCTC
    _KIN_ASR_AVAILABLE = True
except Exception:
    _KIN_ASR_AVAILABLE = False
    print("[lang-select] Kinyarwanda ASR components not available — "
          "language selection will rely on the general gateway STT "
          "endpoint only, which is less reliable for Kinyarwanda.")

try:
    import sounddevice as sd
    import numpy as np
    import webrtcvad
    _AUDIO_AVAILABLE = True
except Exception:
    _AUDIO_AVAILABLE = False
    print("[lang-select] sounddevice/webrtcvad/numpy not available — "
          "the language question can only be answered via the on-screen "
          "buttons or typed text, not by voice.")

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "irembo-secret")
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading",
                    logger=False, engineio_logger=False)

_LOCK = threading.Lock()
STATE = {"status":"idle","transcript":[],"browser_status":"","known_facts":{},"is_paused":False,"language":None}

def update_state(**kw):
    with _LOCK: STATE.update(kw)
    socketio.emit("state", _snap())

def _snap():
    with _LOCK: return dict(STATE)

def push_msg(role, text):
    entry = {"role": role, "text": text, "ts": time.strftime("%H:%M:%S")}
    with _LOCK: STATE["transcript"].append(entry)
    socketio.emit("transcript", entry)
    return entry


# ================================================================
# LANGUAGE-SELECTION STEP
# ================================================================
LLM_API_KEY  = os.environ.get("LLM_API_KEY")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://ai-gateway.andrew.cmu.edu")
STT_URL      = f"{LLM_BASE_URL}/v1/audio/transcriptions"
STT_MODEL    = "gpt-4o-transcribe"

_LANG_SAMPLE_RATE = 16000
_LANG_FRAME_MS    = 20
_LANG_FRAME_SIZE  = int(_LANG_SAMPLE_RATE * _LANG_FRAME_MS / 1000)

_lang_input_q: "queue.Queue" = queue.Queue()

_LANG_PROMPT_CACHE_DIR = BASE_DIR / "lang_prompts_cache"
_LANG_PROMPT_CACHE_DIR.mkdir(exist_ok=True)


def _prompt_cache_path(text: str, prefix: str) -> Path:
    """
    Cache filename derived from a hash of the prompt text itself, so
    editing the prompt wording automatically invalidates the old cached
    audio instead of silently continuing to play stale words forever.
    """
    h = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    return _LANG_PROMPT_CACHE_DIR / f"{prefix}_{h}.wav"


# ── English: Piper, loaded directly (same voice file main.py uses) ──
EN_TTS_MODEL_PATH = os.environ.get("PIPER_MODEL_PATH", "voices/en_US-amy-medium.onnx")
_en_piper_voice = None
_en_piper_lock  = threading.Lock()


def _get_en_piper_voice():
    global _en_piper_voice
    if _en_piper_voice is None:
        print(f"[lang-select] Loading Piper voice '{EN_TTS_MODEL_PATH}' "
              f"for the English prompt (one-time — cached afterwards)...")
        _en_piper_voice = PiperVoice.load(EN_TTS_MODEL_PATH)
    return _en_piper_voice


def _synthesize_english_wav(text: str, out_path: Path) -> bool:
    """
    Renders `text` with Piper — the exact voice main.py itself speaks
    with — and writes it to `out_path` as a 16-bit PCM WAV. Loaded
    directly with piper-tts rather than by importing main.py, so an
    unrelated import failure elsewhere in main.py can't break this.
    """
    if not _PIPER_AVAILABLE:
        print("[lang-select] piper-tts isn't installed — cannot render "
              "the English prompt.")
        return False
    try:
        with _en_piper_lock:
            voice = _get_en_piper_voice()
            pcm_bytes = b"".join(
                chunk.audio_int16_bytes for chunk in voice.synthesize(text)
            )
            sample_rate = voice.config.sample_rate

        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm_bytes)
        return True
    except Exception as e:
        print(f"[lang-select] Piper synthesis failed for the English "
              f"prompt: {e}")
        return False


def _speak_english_bootstrap(text: str):
    """
    English language-selection prompt — Piper only, no fallback voice.
    If Piper can't render it, the text still shows in the transcript but
    nothing is spoken (check the console for why). Cache path is keyed
    off `text` itself, so edited wording is re-rendered automatically.
    """
    push_msg("assistant", text)

    wav_path = _prompt_cache_path(text, "en")
    if not wav_path.exists():
        _synthesize_english_wav(text, wav_path)

    if wav_path.exists() and _AUDIO_AVAILABLE:
        try:
            with wave.open(str(wav_path), "rb") as wf:
                sr  = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(raw, dtype=np.int16)
            sd.play(pcm, sr)
            sd.wait()
        except Exception as e:
            print(f"[lang-select] Could not play cached English prompt ({e})")


# ── Kinyarwanda: the same VITS model from the Hub main_kin.py uses ──
KIN_TTS_MODEL_NAME = os.environ.get("KIN_TTS_MODEL", "Leonard250/mms-tts-kin-finetuned")
_kin_vits_model     = None
_kin_vits_tokenizer = None
_kin_vits_device    = None
_kin_vits_lock      = threading.Lock()


def _get_kin_vits_model():
    global _kin_vits_model, _kin_vits_tokenizer, _kin_vits_device
    if _kin_vits_model is None:
        _kin_vits_device = "cuda" if _torch.cuda.is_available() else "cpu"
        print(f"[lang-select] Loading Kinyarwanda VITS model "
              f"'{KIN_TTS_MODEL_NAME}' from the Hub on {_kin_vits_device} "
              f"for the prompt (one-time — cached afterwards)...")
        _kin_vits_model = VitsModel.from_pretrained(KIN_TTS_MODEL_NAME).to(_kin_vits_device)
        _kin_vits_model.eval()
        _kin_vits_tokenizer = AutoTokenizer.from_pretrained(KIN_TTS_MODEL_NAME)
    return _kin_vits_model, _kin_vits_tokenizer


def _synthesize_kinyarwanda_wav(text: str, out_path: Path) -> bool:
    """
    Renders `text` with the same Kinyarwanda VITS model (from the Hub)
    that main_kin.py itself uses, and writes it to `out_path` as a
    16-bit PCM WAV. Loaded directly with transformers/torch rather than
    by importing main_kin.py, so an unrelated import failure elsewhere
    in main_kin.py can't break this.
    """
    if not _VITS_AVAILABLE:
        print("[lang-select] torch/transformers aren't available — "
              "cannot render the Kinyarwanda prompt.")
        return False
    try:
        with _kin_vits_lock:
            model, tokenizer = _get_kin_vits_model()
            inputs = tokenizer(text, return_tensors="pt").to(_kin_vits_device)
            with _torch.inference_mode():
                output = model(**inputs).waveform
            audio = output.squeeze().float().cpu().numpy()
            sample_rate = model.config.sampling_rate

        pcm16 = np.clip(audio, -1.0, 1.0)
        pcm16 = (pcm16 * 32767.0).astype(np.int16)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm16.tobytes())
        return True
    except Exception as e:
        print(f"[lang-select] VITS synthesis failed for the Kinyarwanda "
              f"prompt: {e}")
        return False


def _speak_kinyarwanda_bootstrap(text: str):
    """
    Kinyarwanda language-selection prompt — the Hub VITS model only, no
    fallback voice. If it can't render, the text still shows in the
    transcript but nothing is spoken (check the console for why). Cache
    path is keyed off `text` itself, so edited wording is re-rendered
    automatically instead of silently replaying stale audio.
    """
    push_msg("assistant", text)

    wav_path = _prompt_cache_path(text, "kin")
    if not wav_path.exists():
        _synthesize_kinyarwanda_wav(text, wav_path)

    if wav_path.exists() and _AUDIO_AVAILABLE:
        try:
            with wave.open(str(wav_path), "rb") as wf:
                sr  = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(raw, dtype=np.int16)
            sd.play(pcm, sr)
            sd.wait()
        except Exception as e:
            print(f"[lang-select] Could not play cached Kinyarwanda prompt ({e})")


# ── Local Kinyarwanda ASR, used only for THIS step's own voice
# recognition — kept deliberately separate from main_kin.py's own STT
# so an unrelated import failure in main_kin.py can't break language
# selection, and vice versa. Same model, loaded independently here. ──
KIN_ASR_MODEL_NAME = os.environ.get("KIN_STT_MODEL", "badrex/w2v-bert-2.0-kinyarwanda-asr-1000h")
_kin_asr_model     = None
_kin_asr_processor = None
_kin_asr_device    = None
_kin_asr_lock      = threading.Lock()


def _get_kin_asr_model():
    global _kin_asr_model, _kin_asr_processor, _kin_asr_device
    if _kin_asr_model is None:
        _kin_asr_device = "cuda" if _torch.cuda.is_available() else "cpu"
        print(f"[lang-select] Loading Kinyarwanda ASR model "
              f"'{KIN_ASR_MODEL_NAME}' on {_kin_asr_device} "
              f"(one-time — cached afterwards)...")
        _kin_asr_processor = Wav2Vec2BertProcessor.from_pretrained(KIN_ASR_MODEL_NAME)
        _kin_asr_model = Wav2Vec2BertForCTC.from_pretrained(KIN_ASR_MODEL_NAME).to(_kin_asr_device)
        _kin_asr_model.eval()
    return _kin_asr_processor, _kin_asr_model


def _transcribe_kinyarwanda_locally(raw_pcm: bytes) -> str | None:
    """
    Local Kinyarwanda transcription for the language-selection step,
    run ALONGSIDE the general gateway STT below (not instead of it) —
    at this point we don't yet know which language is being spoken, so
    both transcribers get a chance and their outputs are combined
    before keyword matching. This is what actually fixes "Ikinyarwanda"
    being understood: the general gateway model has heavy English bias
    and very unreliably transcribes Kinyarwanda speech.
    """
    if not _KIN_ASR_AVAILABLE:
        return None
    try:
        with _kin_asr_lock:
            processor, model = _get_kin_asr_model()
            samples = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
            inputs = processor(samples, sampling_rate=_LANG_SAMPLE_RATE, return_tensors="pt")
            input_features = inputs.input_features.to(_kin_asr_device)
            attention_mask = inputs.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(_kin_asr_device)
            with _torch.no_grad():
                if attention_mask is not None:
                    logits = model(input_features, attention_mask=attention_mask).logits
                else:
                    logits = model(input_features).logits
            predicted_ids = _torch.argmax(logits, dim=-1)
            return processor.batch_decode(predicted_ids)[0].strip()
    except Exception as e:
        print(f"[lang-select] Local Kinyarwanda ASR error: {e}")
        return None


def _record_and_transcribe(max_listen_s: float = 12.0, stop_event: "threading.Event | None" = None):
    """
    One-shot VAD-gated recording, then TWO transcriptions run on the
    same clip: the local Kinyarwanda ASR model and the general CMU
    Gateway STT. Both outputs are combined into one string before
    keyword classification, since at this point in the flow we don't
    yet know which language was spoken.

    ONSET-CLIPPING FIX: the pre-speech lookback ring buffer is 500ms
    (was 300ms) and the trigger threshold is 30% of frames flagged as
    speech (was 50%), so quieter speech onsets (e.g. the "Iki-" in
    "Ikinyarwanda") are captured instead of being clipped off before
    "active" recording starts. webrtcvad also now runs in mode 1
    (was mode 2), which is less aggressive about classifying soft
    onsets as silence.

    RESPONSIVE STOP FIX: if `stop_event` is provided and gets set (e.g.
    because the answer already arrived via button/typed text), the
    polling loop exits immediately instead of continuing to hold the
    mic open for up to `max_listen_s`.

    Returns the combined transcribed text, or None if audio isn't
    available, nothing was said, or both transcriptions failed.
    """
    if not _AUDIO_AVAILABLE:
        return None

    vad     = webrtcvad.Vad(1)
    frames  = []
    active  = False
    ring    = collections.deque(maxlen=int(500 / _LANG_FRAME_MS))  # ~500ms lookback

    try:
        with sd.InputStream(samplerate=_LANG_SAMPLE_RATE, channels=1,
                             dtype="int16", blocksize=_LANG_FRAME_SIZE) as stream:
            start = time.time()
            while time.time() - start < max_listen_s:
                if stop_event is not None and stop_event.is_set():
                    break
                chunk, _ = stream.read(_LANG_FRAME_SIZE)
                pcm_bytes = chunk.tobytes()
                is_speech = vad.is_speech(pcm_bytes, _LANG_SAMPLE_RATE)

                if not active:
                    ring.append((pcm_bytes, is_speech))
                    if sum(s for _, s in ring) > 0.30 * ring.maxlen:
                        active = True
                        frames.extend(b for b, _ in ring)
                        ring.clear()
                else:
                    frames.append(pcm_bytes)
                    ring.append((pcm_bytes, is_speech))
                    if all(not s for _, s in ring):
                        break
    except Exception as e:
        print(f"[lang-select audio error] {e}")
        return None

    if stop_event is not None and stop_event.is_set():
        return None

    if not frames:
        return None
    raw_pcm = b"".join(frames)
    if len(raw_pcm) < 3200:   # too short to be a real answer
        return None

    kin_text = _transcribe_kinyarwanda_locally(raw_pcm)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(_LANG_SAMPLE_RATE)
        wf.writeframes(raw_pcm)

    gateway_text = None
    if LLM_API_KEY:
        try:
            resp = requests.post(
                STT_URL,
                headers={"Authorization": f"Bearer {LLM_API_KEY}"},
                files={"file": ("audio.wav", buf.getvalue(), "audio/wav")},
                data={"model": STT_MODEL},
                timeout=20,
            )
            resp.raise_for_status()
            gateway_text = resp.json().get("text", "").strip()
        except Exception as e:
            print(f"[lang-select STT error] {e}")

    print(f"   [lang-select] Kinyarwanda ASR heard: {kin_text!r} | "
          f"Gateway STT heard: {gateway_text!r}")

    # Combine both so _classify_lang_choice can match keywords from
    # either transcription, regardless of which language was spoken.
    combined = " ".join(t for t in (kin_text, gateway_text) if t)
    return combined if combined else None


def _voice_listen_worker(q: "queue.Queue", stop_event: threading.Event):
    text = _record_and_transcribe(stop_event=stop_event)
    if text and not stop_event.is_set():
        q.put({"source": "voice", "text": text})


def _classify_lang_choice(raw: str):
    t = raw.lower()
    # Broader Kinyarwanda match, including partial/stem forms, as a
    # safety net for short or slightly clipped ASR results.
    kin_words = ("kinyarwanda", "ikinyarwanda", "nyarwand", "kiny",
                 "yego", "ego", " kin", "kin ")
    en_words  = ("english", "yes", "yeah", "sure", "okay", "ok")
    if any(w in t for w in kin_words):
        return "kin"
    if any(w in t for w in en_words):
        return "en"
    return None


def _select_language(max_attempts: int = 2, listen_timeout: float = 14.0) -> str:
    """
    Plays the English prompt, then the Kinyarwanda prompt, then waits for
    an answer from ANY of: spoken voice, the on-screen language buttons
    (/api/select_language), or typed text in the message box
    (/api/inject, routed here while status == "selecting_language").
    Falls back to English after `max_attempts` unclear answers.
    """
    while not _lang_input_q.empty():
        _lang_input_q.get_nowait()

    en_prompt = (
        "Welcome to the Irembo voice assistant. "
        "Would you like to continue in English? "
        "Say 'English', or use the English button on screen."
    )
    kin_prompt = (
        "Ikaze! dufasha abantu kubona serivisi z'irembo   "
        "Mbese mwifuza gukoresha Ikinyarwanda? "
        "Muvuge 'Ikinyarwanda', cyangwa mukande buto y'Ikinyarwanda."
    )

    for attempt in range(1, max_attempts + 1):
        update_state(status="selecting_language")
        _speak_english_bootstrap(en_prompt)
        _speak_kinyarwanda_bootstrap(kin_prompt)

        stop_event = threading.Event()
        threading.Thread(
            target=_voice_listen_worker,
            args=(_lang_input_q, stop_event),
            daemon=True, name="lang-select-voice",
        ).start()

        try:
            item = _lang_input_q.get(timeout=listen_timeout)
        except queue.Empty:
            item = None
        finally:
            stop_event.set()

        if item is None:
            continue

        if item.get("lang") in ("en", "kin"):
            return item["lang"]

        text = item.get("text", "")
        if text:
            push_msg("user", text)
        choice = _classify_lang_choice(text)
        if choice:
            return choice

    _speak_english_bootstrap("I didn't catch a clear answer, so I'll continue in English.")
    return "en"


# ================================================================
# AGENT MODULE LOADING (per language)
# ================================================================
AGENT_FILE_CANDIDATES = {
    "en":  ["main", "irembo_agent", "agent"],
    "kin": ["main_kin", "irembo_agent_kin", "agent_kin", "main_kinyarwanda"],
}
LANG_LABELS = {"en": "English", "kin": "Ikinyarwanda"}

_agents: dict = {}
_agents_lock = threading.Lock()
_active_lang: str | None = None


def _find_agent_module(lang: str):
    sys.path.insert(0, str(BASE_DIR))
    for name in AGENT_FILE_CANDIDATES.get(lang, []):
        if (BASE_DIR / f"{name}.py").exists():
            print(f"[agent:{lang}] Loading: {BASE_DIR / (name + '.py')}")
            return importlib.import_module(name)
    all_py = [p.name for p in BASE_DIR.glob("*.py")]
    raise FileNotFoundError(
        f"No {LANG_LABELS.get(lang, lang)} agent file found in {BASE_DIR}. "
        f"Expected one of {[c + '.py' for c in AGENT_FILE_CANDIDATES.get(lang, [])]}. "
        f"Files present: {all_py}"
    )


def _patch_module(mod):
    """Wires an agent module's speak()/start_thinking()/voice_q into the
    UI's transcript + status feed. Unchanged in behaviour from before —
    now just applied per-language instead of to a single global agent."""
    orig_speak = mod.speak
    def _speak(t):
        push_msg("assistant", t); update_state(status="listening"); orig_speak(t)
    mod.speak = _speak

    if hasattr(mod, "start_thinking"):
        orig_st = mod.start_thinking
        def _st(): update_state(status="processing"); orig_st()
        mod.start_thinking = _st

    if hasattr(mod, "voice_q"):
        import queue as _queue
        orig_q = mod.voice_q

        class _TrackedQueue(_queue.Queue):
            """Wrapper that emits user messages to the UI whenever text is enqueued."""
            def put(self, item, block=True, timeout=None):
                if isinstance(item, str) and item.strip() and item not in ("exit", "pause", "resume"):
                    push_msg("user", item.strip())
                super().put(item, block=block, timeout=timeout)
            def put_nowait(self, item):
                if isinstance(item, str) and item.strip() and item not in ("exit", "pause", "resume"):
                    push_msg("user", item.strip())
                super().put_nowait(item)

        tracked = _TrackedQueue()
        while not orig_q.empty():
            try: tracked.put_nowait(orig_q.get_nowait())
            except Exception: break
        mod.voice_q = tracked

    return mod


def _load(lang: str):
    if lang not in ("en", "kin"):
        raise ValueError(f"Unknown language '{lang}'")
    with _agents_lock:
        if lang in _agents:
            return _agents[lang]
        mod = _find_agent_module(lang)
        _patch_module(mod)
        _agents[lang] = mod
        return mod


_thread = None

def _run(preset_lang: str | None = None):
    global _active_lang
    try:
        if preset_lang in ("en", "kin"):
            lang = preset_lang
            update_state(status="selecting_language", browser_status="", known_facts={}, is_paused=False)
            push_msg("system", f"Language pre-selected: {LANG_LABELS[lang]}")
        else:
            update_state(status="selecting_language", browser_status="", known_facts={}, is_paused=False, language=None)
            push_msg("system", "Choosing a language / Guhitamo ururimi…")
            lang = _select_language()

        _active_lang = lang
        update_state(language=lang)
        push_msg("system", f"Language selected: {LANG_LABELS[lang]}")

        mod = _load(lang)
        update_state(status="listening", browser_status="", known_facts={}, is_paused=False)
        push_msg("system", "Session started — listening…")
        mod.main()
    except Exception as exc:
        import traceback; traceback.print_exc()
        update_state(status="error"); push_msg("system", f"Error: {exc}")
    finally:
        update_state(status="idle")
        push_msg("system", "Session ended.")
        _active_lang = None


UI = r"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Irembo Voice Agent</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap" rel="stylesheet"/>
<script src="https://unpkg.com/react@18/umd/react.production.min.js"></script>
<script src="https://unpkg.com/react-dom@18/umd/react-dom.production.min.js"></script>
<script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
<script src="https://cdn.socket.io/4.7.5/socket.io.min.js"></script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;background:#F1EFE8;font-family:'DM Sans',sans-serif}
#root{height:100%}
@keyframes pulse-ring{0%,100%{transform:scale(1);opacity:.4}50%{transform:scale(2.4);opacity:0}}
@keyframes wave{from{height:15%}to{height:92%}}
@keyframes fadeUp{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}
.btn{padding:9px 18px;border-radius:9px;border:.5px solid #D3D1C7;background:white;color:#2C2C2A;
  font-size:13px;font-family:'DM Sans',sans-serif;cursor:pointer;font-weight:500;
  display:inline-flex;align-items:center;gap:6px;line-height:1;
  transition:background .14s,border-color .14s,transform .1s}
.btn:hover:not(:disabled){background:#F1EFE8;border-color:#B4B2A9}
.btn:active:not(:disabled){transform:scale(.97)}
.btn:disabled{opacity:.38;cursor:not-allowed}
.btn-g{background:#085041;color:#E1F5EE;border-color:#0F6E56}
.btn-g:hover:not(:disabled){background:#0F6E56}
.btn-r{background:#FCEBEB;color:#A32D2D;border-color:#F7C1C1}
.btn-r:hover:not(:disabled){background:#F7C1C1}
.btn-a{background:#FAEEDA;color:#854F0B;border-color:#FAC775}
.btn-a:hover:not(:disabled){background:#FAC775}
.btn-p{background:#ECE9FB;color:#3C3489;border-color:#C9C2F5}
.btn-p:hover:not(:disabled){background:#DAD4F7}
.me{animation:fadeUp .22s ease both}
input[type=text]{font-family:'DM Sans',sans-serif;font-size:14px;border:.5px solid #D3D1C7;
  border-radius:10px;background:white;color:#2C2C2A;outline:none;padding:10px 14px;transition:border-color .15s}
input[type=text]:focus{border-color:#1D9E75;box-shadow:0 0 0 3px rgba(29,158,117,.12)}
input[type=text]:disabled{opacity:.5}
::-webkit-scrollbar{width:4px}::-webkit-scrollbar-thumb{background:#D3D1C7;border-radius:4px}
</style></head><body><div id="root"></div>
<script type="text/babel">
const {useState,useEffect,useRef,useCallback}=React;
const SM={
  idle:{l:"Idle",c:"#5F5E5A",bg:"#F1EFE8",d:"#888780",p:false},
  selecting_language:{l:"Choosing Language",c:"#3C3489",bg:"#ECE9FB",d:"#6C63FF",p:true},
  listening:{l:"Listening",c:"#0F6E56",bg:"#E1F5EE",d:"#1D9E75",p:true},
  processing:{l:"Processing",c:"#185FA5",bg:"#E6F1FB",d:"#378ADD",p:true},
  browser:{l:"Automating",c:"#854F0B",bg:"#FAEEDA",d:"#EF9F27",p:true},
  paused:{l:"Paused",c:"#993C1D",bg:"#FAECE7",d:"#D85A30",p:false},
  done:{l:"Done",c:"#3B6D11",bg:"#EAF3DE",d:"#639922",p:false},
  error:{l:"Error",c:"#A32D2D",bg:"#FCEBEB",d:"#E24B4A",p:false},
};
function Dot({c,p}){return(<span style={{position:"relative",display:"inline-flex",width:9,height:9,flexShrink:0}}>{p&&<span style={{position:"absolute",inset:0,borderRadius:"50%",background:c,animation:"pulse-ring 1.4s ease infinite"}}/>}<span style={{width:9,height:9,borderRadius:"50%",background:c,position:"relative",zIndex:1,display:"block"}}/></span>);}
function Badge({status}){const m=SM[status]||SM.idle;return(<span style={{display:"inline-flex",alignItems:"center",gap:7,padding:"5px 13px",borderRadius:20,background:m.bg,color:m.c,fontSize:11,fontWeight:600,fontFamily:"'DM Mono',monospace",letterSpacing:"0.06em"}}><Dot c={m.d} p={m.p}/>{m.l.toUpperCase()}</span>);}
const BARS=Array.from({length:22},(_,i)=>({delay:`${(i*.055).toFixed(3)}s`,dur:`${(.5+(i%5)*.15).toFixed(2)}s`}));
function Wave({active}){return(<div style={{display:"flex",alignItems:"center",gap:3,height:34,padding:"0 4px"}}>{BARS.map((b,i)=>(<div key={i} style={{width:3,borderRadius:3,background:active?"#1D9E75":"#D3D1C7",minHeight:4,height:active?undefined:"28%",animation:active?`wave ${b.dur} ease-in-out ${b.delay} infinite alternate`:"none"}}/>))}</div>);}
function Msg({role,text,ts}){
  if(role==="system")return(<div style={{textAlign:"center",margin:"8px 0"}}><span style={{fontSize:11,color:"#888780",fontFamily:"'DM Mono',monospace",background:"#F1EFE8",padding:"3px 12px",borderRadius:10}}>{text} · {ts}</span></div>);
  const u=role==="user";
  return(
    <div className="me" style={{display:"flex",flexDirection:"row",gap:10,marginBottom:18,alignItems:"flex-end",paddingLeft:u?"64px":"0",paddingRight:u?"0":"64px"}}>
      <div style={{width:34,height:34,borderRadius:"50%",flexShrink:0,display:"flex",alignItems:"center",justifyContent:"center",fontSize:13,fontWeight:700,background:u?"#16a34a":"#9FE1CB",color:"white",boxShadow:u?"0 2px 8px rgba(22,163,74,0.25)":"none"}}>{u?"🎤":"A"}</div>
      <div style={{flex:1}}>
        <div style={{fontSize:10,color:u?"#16a34a":"#888780",fontFamily:"'DM Mono',monospace",marginBottom:4,fontWeight:600,letterSpacing:"0.05em"}}>{u?"YOU SAID":"AGENT"} · {ts}</div>
        <div style={{background:u?"#f0fdf4":"white",border:u?"1.5px solid #86efac":".5px solid #D3D1C7",borderRadius:u?"4px 16px 16px 16px":"16px 4px 16px 16px",padding:"10px 16px",fontSize:14,lineHeight:1.7,color:u?"#14532d":"#2C2C2A",wordBreak:"break-word",fontWeight:u?500:400,boxShadow:u?"0 2px 12px rgba(22,163,74,0.10)":"none"}}>{text}</div>
      </div>
    </div>
  );
}
function Stat({label,value,color="#085041"}){return(<div style={{textAlign:"center",padding:"8px 4px"}}><div style={{fontSize:22,fontWeight:600,color,lineHeight:1}}>{value}</div><div style={{fontSize:10,color:"#888780",fontFamily:"'DM Mono',monospace",marginTop:3}}>{label}</div></div>);}
function Facts({facts}){const e=Object.entries(facts||{});if(!e.length)return <p style={{fontSize:12,color:"#B4B2A9",textAlign:"center",padding:"14px 0"}}>No data yet</p>;return(<div style={{display:"flex",flexDirection:"column",gap:6}}>{e.map(([k,v])=>(<div key={k} style={{display:"flex",justifyContent:"space-between",gap:8,fontSize:12,padding:"4px 0",borderBottom:".5px solid #F1EFE8"}}><span style={{color:"#888780",textTransform:"capitalize"}}>{k.replace(/_/g," ")}</span><span style={{color:"#2C2C2A",fontWeight:500,textAlign:"right"}}>{String(v)}</span></div>))}</div>);}
function App(){
  const [st,setSt]=useState({status:"idle",transcript:[],known_facts:{},is_paused:false,browser_status:"",language:null});
  const [inp,setInp]=useState("");const [conn,setConn]=useState(false);const [busy,setBusy]=useState(false);
  const txRef=useRef(null);const inpRef=useRef(null);
  const scrollBot=useCallback(()=>{if(txRef.current)txRef.current.scrollTop=txRef.current.scrollHeight;},[]);
  useEffect(()=>{
    fetch("/api/state").then(r=>r.json()).then(s=>{setSt(s);setConn(true);}).catch(()=>{});
    const sock=io(window.location.origin);
    sock.on("connect",()=>setConn(true));sock.on("disconnect",()=>setConn(false));
    sock.on("state",s=>setSt(p=>({...p,...s})));
    sock.on("transcript",e=>setSt(p=>({...p,transcript:[...(p.transcript||[]),e]})));
    sock.on("clear",()=>setSt(p=>({...p,transcript:[]})));
    const t=setInterval(()=>fetch("/api/state").then(r=>r.json()).then(s=>setSt(s)).catch(()=>setConn(false)),2500);
    return()=>{sock.disconnect();clearInterval(t);};
  },[]);
  useEffect(scrollBot,[st.transcript,scrollBot]);
  const post=async(path,body={})=>{setBusy(true);try{const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});return await r.json();}catch(e){console.error(e);}finally{setBusy(false);}};
  const inject=async()=>{const t=inp.trim();if(!t)return;setInp("");await post("/api/inject",{text:t});inpRef.current?.focus();};
  const running=!["idle","done","error"].includes(st.status);
  const selectingLang=st.status==="selecting_language";
  const tx=st.transcript||[];
  const counts={total:tx.length,user:tx.filter(m=>m.role==="user").length,agent:tx.filter(m=>m.role==="assistant").length,system:tx.filter(m=>m.role==="system").length};
  const card={background:"white",borderRadius:14,border:".5px solid #D3D1C7",padding:"16px"};
  const lbl={fontSize:10,color:"#888780",fontFamily:"'DM Mono',monospace",letterSpacing:"0.06em",marginBottom:12};
  return(
    <div style={{minHeight:"100vh",display:"flex",flexDirection:"column",maxWidth:920,margin:"0 auto",padding:"28px 20px"}}>
      <div style={{display:"flex",alignItems:"center",justifyContent:"space-between",marginBottom:22}}>
        <div style={{display:"flex",alignItems:"center",gap:14}}>
          <div style={{width:48,height:48,borderRadius:13,background:"#085041",display:"flex",alignItems:"center",justifyContent:"center",fontSize:26,flexShrink:0}}>🇷🇼</div>
          <div><h1 style={{fontSize:21,fontWeight:600,color:"#2C2C2A",lineHeight:1.15}}>Irembo Voice Agent</h1><p style={{fontSize:11,color:"#888780",fontFamily:"'DM Mono',monospace"}}>Rwanda Government Services · AI Assistant{st.language?` · ${st.language==="en"?"English":"Ikinyarwanda"}`:""}</p></div>
        </div>
        <div style={{display:"flex",alignItems:"center",gap:7}}>
          <div style={{width:7,height:7,borderRadius:"50%",background:conn?"#1D9E75":"#E24B4A",transition:"background .3s"}}/>
          <span style={{fontSize:10,color:"#888780",fontFamily:"'DM Mono',monospace",letterSpacing:"0.06em"}}>{conn?"CONNECTED":"OFFLINE"}</span>
        </div>
      </div>
      <div style={{...card,padding:"12px 18px",marginBottom:16,display:"flex",alignItems:"center",justifyContent:"space-between",flexWrap:"wrap",gap:10}}>
        <div style={{display:"flex",alignItems:"center",gap:12,flexWrap:"wrap"}}>
          <Badge status={st.status}/>
          {st.browser_status&&<span style={{fontSize:12,color:"#854F0B",fontFamily:"'DM Mono',monospace",maxWidth:300,overflow:"hidden",textOverflow:"ellipsis",whiteSpace:"nowrap"}}>{st.browser_status}</span>}
        </div>
        <Wave active={st.status==="listening"}/>
      </div>
      <div style={{display:"grid",gridTemplateColumns:"1fr 230px",gap:16,flex:1,minHeight:0,alignItems:"start"}}>
        <div style={{display:"flex",flexDirection:"column",gap:12}}>
          <div ref={txRef} style={{...card,height:460,overflowY:"auto",display:"flex",flexDirection:"column"}}>
            {tx.length===0?(
              <div style={{flex:1,display:"flex",flexDirection:"column",alignItems:"center",justifyContent:"center",gap:12}}>
                <div style={{fontSize:48}}>🎙️</div>
                <p style={{color:"#B4B2A9",fontSize:13}}>Press Start to begin your session</p>
                <p style={{color:"#D3D1C7",fontSize:11,fontFamily:"'DM Mono',monospace"}}>Voice + typed messages both work</p>
              </div>
            ):(
              <div style={{display:"flex",flexDirection:"column"}}>{tx.map((m,i)=><Msg key={i} {...m}/>)}</div>
            )}
          </div>
          {selectingLang&&(
            <div style={{display:"flex",gap:8}}>
              <button className="btn btn-g" onClick={()=>post("/api/select_language",{lang:"en"})} disabled={busy} style={{flex:1,justifyContent:"center"}}>🇬🇧 English</button>
              <button className="btn btn-g" onClick={()=>post("/api/select_language",{lang:"kin"})} disabled={busy} style={{flex:1,justifyContent:"center"}}>🇷🇼 Ikinyarwanda</button>
            </div>
          )}
          <div style={{display:"flex",gap:8}}>
            <input ref={inpRef} type="text" value={inp} style={{flex:1}}
              onChange={e=>setInp(e.target.value)}
              onKeyDown={e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();inject();}}}
              placeholder={selectingLang?"Type 'english' or 'kinyarwanda'…":(running?"Type a message (simulates voice)…":"Start a session first…")}
              disabled={!running}/>
            <button className="btn btn-g" onClick={inject} disabled={!running||!inp.trim()}>Send ↵</button>
          </div>
        </div>
        <div style={{display:"flex",flexDirection:"column",gap:12}}>
          <div style={card}>
            <div style={lbl}>CONTROLS</div>
            <div style={{display:"flex",flexDirection:"column",gap:8}}>
              <button className="btn btn-g" onClick={()=>post("/api/start",{})} disabled={running||busy} style={{width:"100%",justifyContent:"center"}}>▶ Start (choose by voice)</button>
              <button className="btn btn-p" onClick={()=>post("/api/start",{lang:"en"})} disabled={running||busy} style={{width:"100%",justifyContent:"center"}}>🇬🇧 Start in English</button>
              <button className="btn btn-p" onClick={()=>post("/api/start",{lang:"kin"})} disabled={running||busy} style={{width:"100%",justifyContent:"center"}}>🇷🇼 Tangira mu Kinyarwanda</button>
              <div style={{height:.5,background:"#F1EFE8",margin:"2px 0"}}/>
              <button className={`btn ${st.is_paused?"":"btn-a"}`} onClick={()=>post(st.is_paused?"/api/resume":"/api/pause")} disabled={!running||selectingLang||busy} style={{width:"100%",justifyContent:"center"}}>{st.is_paused?"⏵ Resume":"⏸ Pause"}</button>
              <button className="btn btn-r" onClick={()=>post("/api/stop")} disabled={!running||busy} style={{width:"100%",justifyContent:"center"}}>⏹ Stop</button>
              <div style={{height:.5,background:"#F1EFE8",margin:"4px 0"}}/>
              <button className="btn" onClick={()=>post("/api/clear")} style={{width:"100%",justifyContent:"center"}}>🗑 Clear Log</button>
            </div>
          </div>
          <div style={card}><div style={lbl}>MESSAGE COUNT</div><div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:2}}><Stat label="TOTAL" value={counts.total} color="#085041"/><Stat label="USER" value={counts.user} color="#3C3489"/><Stat label="AGENT" value={counts.agent} color="#0F6E56"/><Stat label="SYSTEM" value={counts.system} color="#888780"/></div></div>
          <div style={card}><div style={lbl}>SESSION DATA</div><Facts facts={st.known_facts}/></div>
        </div>
      </div>
      <div style={{textAlign:"center",marginTop:18,fontSize:10,color:"#D3D1C7",fontFamily:"'DM Mono',monospace",letterSpacing:"0.04em"}}>IREMBO VOICE AGENT · FLASK + SOCKET.IO + REACT</div>
    </div>
  );
}
ReactDOM.createRoot(document.getElementById("root")).render(<App/>);
</script></body></html>"""

@app.route("/")
def index():
    return Response(UI, mimetype="text/html")

@app.route("/api/state")
def api_state():
    return jsonify(_snap())

@app.route("/api/start", methods=["POST"])
def api_start():
    global _thread
    if _thread and _thread.is_alive():
        return jsonify({"ok": False, "msg": "Already running"}), 409
    data = request.get_json(silent=True) or {}
    preset_lang = data.get("lang") if data.get("lang") in ("en", "kin") else None
    _thread = threading.Thread(target=_run, args=(preset_lang,), daemon=True, name="irembo-agent")
    _thread.start()
    return jsonify({"ok": True})

@app.route("/api/select_language", methods=["POST"])
def api_select_language():
    """
    Answers the in-progress spoken language question via an on-screen
    button click, as an alternative to speaking or typing the answer.
    Only meaningful while status == "selecting_language" — harmless
    no-op otherwise (the queued item is simply never consumed).
    """
    data = request.get_json(force=True) or {}
    lang = data.get("lang")
    if lang not in ("en", "kin"):
        return jsonify({"ok": False, "msg": "lang must be 'en' or 'kin'"}), 400
    _lang_input_q.put({"lang": lang})
    return jsonify({"ok": True})

@app.route("/api/stop", methods=["POST"])
def api_stop():
    if _active_lang is None:
        return jsonify({"ok": False, "msg": "No active session"}), 409
    try:
        mod = _load(_active_lang)
        if hasattr(mod, "set_listening"): mod.set_listening(False)
        if hasattr(mod, "voice_q"):       mod.voice_q.put("exit")
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500
    return jsonify({"ok": True})

@app.route("/api/pause", methods=["POST"])
def api_pause():
    if _active_lang is None:
        return jsonify({"ok": False, "msg": "No active session"}), 409
    try:
        mod = _load(_active_lang)
        if hasattr(mod, "voice_q"): mod.voice_q.put("pause")
        update_state(is_paused=True, status="paused")
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500
    return jsonify({"ok": True})

@app.route("/api/resume", methods=["POST"])
def api_resume():
    if _active_lang is None:
        return jsonify({"ok": False, "msg": "No active session"}), 409
    try:
        mod = _load(_active_lang)
        if hasattr(mod, "voice_q"): mod.voice_q.put("resume")
        update_state(is_paused=False, status="listening")
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500
    return jsonify({"ok": True})

@app.route("/api/inject", methods=["POST"])
def api_inject():
    data = request.get_json(force=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"ok": False, "msg": "Empty"}), 400

    if _snap().get("status") == "selecting_language":
        _lang_input_q.put({"text": text})
        return jsonify({"ok": True})

    if _active_lang is None:
        return jsonify({"ok": False, "msg": "No active session"}), 409
    try:
        mod = _load(_active_lang)
        if hasattr(mod, "voice_q"): mod.voice_q.put(text)
        push_msg("user", text)
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500
    return jsonify({"ok": True})

@app.route("/api/clear", methods=["POST"])
def api_clear():
    with _LOCK: STATE["transcript"].clear()
    socketio.emit("clear")
    return jsonify({"ok": True})

@app.route("/api/facts", methods=["POST"])
def api_facts():
    data = request.get_json(force=True) or {}
    with _LOCK: STATE["known_facts"].update(data)
    socketio.emit("state", _snap())
    return jsonify({"ok": True})

@socketio.on("connect")
def on_connect():
    emit("state", _snap())

@socketio.on("inject")
def on_inject(data):
    text = (data.get("text") or "").strip()
    if not text: return
    if _snap().get("status") == "selecting_language":
        _lang_input_q.put({"text": text})
        return
    if _active_lang is None:
        emit("error", {"msg": "No active session"})
        return
    try:
        mod = _load(_active_lang)
        if hasattr(mod, "voice_q"): mod.voice_q.put(text)
        push_msg("user", text)
    except Exception as e:
        emit("error", {"msg": str(e)})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("=" * 50)
    print("  Irembo Voice Agent")
    print(f"  Open → http://localhost:{port}")
    print(f"  English agent    → {BASE_DIR / 'main.py'}")
    print(f"  Kinyarwanda agent → {BASE_DIR / 'main_kin.py'}")
    print("=" * 50)
    socketio.run(app, host="0.0.0.0", port=port, debug=False, allow_unsafe_werkzeug=True)