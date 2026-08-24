"""
login_setup.py
================
Accessible first-run login setup for the Irembo Voice Assistant.

Called from main() the moment `vault.has_credentials()` is False, instead
of just refusing to continue. Gives the user two ways to attach their
Irembo account to this device:

  1. TEXT   — a plain popup form. Type phone + password, click Save.
  2. VOICE  — a popup still appears (so a sighted helper, or the user
              themselves if partially sighted, can see progress), but the
              phone number and password are captured by voice. Each field
              is filled in as soon as that phrase is transcribed.

Design notes / limitations (read before wiring this in):

- No true per-keystroke live captioning. STT here only produces a
  transcript once the user stops talking (VAD-triggered), so "filled in
  as they speak" means "filled in right after each phrase", not
  character-by-character. True live captions would need a streaming STT
  endpoint instead of the current record→upload→transcribe flow.
- The password is deliberately NEVER read back aloud in full — only
  "got it, N characters captured" — since TTS in a shared/public space
  would otherwise announce the password out loud. The popup does let a
  sighted helper reveal it visually via a "Show password" checkbox,
  since that's a silent channel.
- The phone number IS read back digit-by-digit (spoken slowly) so a
  blind user can catch a misheard digit before saving, since getting it
  wrong just means "reset and try again" rather than a security leak.
- tkinter's mainloop must own the calling thread. Call run_login_setup()
  from your existing main thread (i.e. from main(), before your
  persistent voice loop starts) — not from inside the background voice
  worker thread.
- This module takes speak_fn / listen_fn as parameters rather than
  importing them from your main script, to avoid a circular import.
  Pass in your existing `speak` and `listen_for_answer` functions.

Usage in your main script:

    import login_setup

    def main():
        _get_tts_stream()
        if not vault.has_credentials():
            saved = login_setup.run_login_setup(speak, listen_for_answer)
            if not saved:
                speak("I still don't have a login saved, so I can't continue yet.")
                return
        ...
"""

import re
import queue
import threading
import tkinter as tk
from tkinter import ttk

import credential_vault as vault

MAX_METHOD_ATTEMPTS = 3
MAX_FIELD_ATTEMPTS  = 3
FIELD_LISTEN_TIMEOUT = 25

_WORD_DIGITS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "to": "2", "too": "2",
    "three": "3", "four": "4", "for": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "ate": "8", "nine": "9",
}


def _speech_to_digits(text: str) -> str:
    """
    Best-effort normalisation of a spoken phone number into digits.
    Handles both "0788123456" style transcripts and "zero seven eight
    eight..." style transcripts, and mixes of the two.
    """
    out = []
    for token in re.findall(r"[A-Za-z]+|\d+", text.lower()):
        if token.isdigit():
            out.append(token)
        elif token in _WORD_DIGITS:
            out.append(_WORD_DIGITS[token])
    return "".join(out)


def _spaced(digits: str) -> str:
    """'0788123456' -> '0 7 8 8 1 2 3 4 5 6' for a slow, clear read-back."""
    return " ".join(digits)


# ================================================================
# Voice capture worker (runs on a background thread; talks to the GUI
# only through a thread-safe queue that the GUI polls via root.after)
# ================================================================
class _VoiceLoginWorker:
    def __init__(self, speak_fn, listen_fn, gui_queue: "queue.Queue"):
        self._speak  = speak_fn
        self._listen = listen_fn
        self._q      = gui_queue
        self.result: dict | None = None   # {"phone": ..., "password": ...} on success
        self.cancelled = False

    def _say(self, text: str):
        self._speak(text)

    def _capture_field(self, field: str) -> str | None:
        """Capture and confirm one field ('phone' or 'password'). Returns value or None if cancelled."""
        attempts = 0
        while attempts < MAX_FIELD_ATTEMPTS:
            attempts += 1
            if field == "phone":
                self._say("Please say your Irembo phone number now, digit by digit if that's easier.")
            else:
                self._say("Please say your Irembo password now.")

            raw = self._listen(timeout=FIELD_LISTEN_TIMEOUT)
            if raw is None:
                self._say("I didn't hear anything, let's try again.")
                continue

            if any(w in raw.lower() for w in ("cancel", "stop", "never mind")):
                return None

            if field == "phone":
                value = _speech_to_digits(raw)
                if len(value) < 9:
                    self._say("That didn't sound like a full phone number, let's try again.")
                    continue
                self._q.put(("phone_update", value))
                self._say(f"I heard {_spaced(value)}. Say yes to confirm, or repeat to try again.")
            else:
                value = raw.strip()
                if len(value) < 3:
                    self._say("That seemed too short, let's try again.")
                    continue
                self._q.put(("password_update", value))
                self._say(f"Got it, {len(value)} characters captured. Say yes to confirm, or repeat to try again.")

            confirm = self._listen(timeout=15)
            if confirm and "yes" in confirm.lower():
                return value
            if confirm and any(w in confirm.lower() for w in ("cancel", "stop")):
                return None
            # anything else (including "repeat" or a timeout) loops back
            self._say("Okay, let's redo that.")
            self._q.put(("phone_update" if field == "phone" else "password_update", ""))

        self._say("I'm having trouble getting that by voice. You can switch to the typed form instead.")
        return None

    def run(self):
        self._say("Let's get your Irembo account set up.")
        phone = self._capture_field("phone")
        if phone is None:
            self._q.put(("cancelled", None))
            return
        password = self._capture_field("password")
        if password is None:
            self._q.put(("cancelled", None))
            return

        self.result = {"phone": phone, "password": password}
        self._q.put(("done", self.result))


# ================================================================
# GUI: text popup
# ================================================================
def _run_text_popup(speak_fn=None) -> bool:
    saved = {"ok": False}

    root = tk.Tk()
    root.title("Irembo Login Setup")
    root.geometry("380x220")
    root.resizable(False, False)

    frm = ttk.Frame(root, padding=20)
    frm.pack(fill="both", expand=True)

    ttk.Label(frm, text="Irembo phone number").pack(anchor="w")
    phone_var = tk.StringVar()
    phone_entry = ttk.Entry(frm, textvariable=phone_var, font=("Segoe UI", 13))
    phone_entry.pack(fill="x", pady=(0, 12))
    phone_entry.focus_set()

    ttk.Label(frm, text="Password").pack(anchor="w")
    pw_var = tk.StringVar()
    pw_entry = ttk.Entry(frm, textvariable=pw_var, show="*", font=("Segoe UI", 13))
    pw_entry.pack(fill="x")

    show_var = tk.BooleanVar(value=False)
    def _toggle_show():
        pw_entry.config(show="" if show_var.get() else "*")
    ttk.Checkbutton(frm, text="Show password", variable=show_var, command=_toggle_show).pack(anchor="w", pady=(4, 12))

    status_var = tk.StringVar(value="")
    ttk.Label(frm, textvariable=status_var, foreground="crimson").pack(anchor="w")

    def _submit():
        phone = phone_var.get().strip()
        pw    = pw_var.get()
        if not phone or not pw:
            status_var.set("Please fill in both fields.")
            return
        try:
            vault.save_credentials(phone, pw)
            saved["ok"] = True
            root.destroy()
        except vault.VaultError as e:
            status_var.set(str(e))

    def _cancel():
        root.destroy()

    btns = ttk.Frame(frm)
    btns.pack(fill="x", pady=(14, 0))
    ttk.Button(btns, text="Cancel", command=_cancel).pack(side="right", padx=(6, 0))
    ttk.Button(btns, text="Save", command=_submit).pack(side="right")

    root.bind("<Return>", lambda e: _submit())
    root.mainloop()
    return saved["ok"]


# ================================================================
# GUI: voice-driven popup (worker thread does the talking/listening,
# GUI just mirrors progress and lets a sighted helper confirm/cancel)
# ================================================================
def _run_voice_popup(speak_fn, listen_fn) -> bool:
    gui_q: "queue.Queue" = queue.Queue()
    worker = _VoiceLoginWorker(speak_fn, listen_fn, gui_q)
    saved = {"ok": False}

    root = tk.Tk()
    root.title("Irembo Login Setup — Voice")
    root.geometry("380x260")
    root.resizable(False, False)

    frm = ttk.Frame(root, padding=20)
    frm.pack(fill="both", expand=True)

    ttk.Label(frm, text="Listening for your phone number and password.",
              wraplength=340, justify="left").pack(anchor="w", pady=(0, 10))

    ttk.Label(frm, text="Phone number").pack(anchor="w")
    phone_var = tk.StringVar(value="(listening...)")
    ttk.Entry(frm, textvariable=phone_var, state="readonly",
              font=("Segoe UI", 13)).pack(fill="x", pady=(0, 12))

    ttk.Label(frm, text="Password").pack(anchor="w")
    pw_var = tk.StringVar(value="(waiting...)")
    pw_entry = ttk.Entry(frm, textvariable=pw_var, state="readonly",
                          show="*", font=("Segoe UI", 13))
    pw_entry.pack(fill="x")

    pw_raw = {"value": ""}
    show_var = tk.BooleanVar(value=False)
    def _toggle_show():
        pw_entry.config(show="" if show_var.get() else "*")
    ttk.Checkbutton(frm, text="Show password (for a sighted helper)",
                     variable=show_var, command=_toggle_show).pack(anchor="w", pady=(4, 12))

    status_var = tk.StringVar(value="In progress...")
    ttk.Label(frm, textvariable=status_var).pack(anchor="w")

    def _cancel():
        worker.cancelled = True
        root.destroy()

    ttk.Button(frm, text="Cancel", command=_cancel).pack(anchor="e", pady=(10, 0))

    def _poll():
        try:
            while True:
                kind, payload = gui_q.get_nowait()
                if kind == "phone_update":
                    phone_var.set(payload if payload else "(listening...)")
                elif kind == "password_update":
                    pw_raw["value"] = payload
                    pw_var.set(payload if payload else "(listening...)")
                elif kind == "done":
                    try:
                        vault.save_credentials(payload["phone"], payload["password"])
                        saved["ok"] = True
                        status_var.set("Saved. Closing...")
                        root.after(1200, root.destroy)
                    except vault.VaultError as e:
                        status_var.set(f"Save failed: {e}")
                elif kind == "cancelled":
                    status_var.set("Setup cancelled.")
                    root.after(1000, root.destroy)
        except queue.Empty:
            pass
        if root.winfo_exists():
            root.after(150, _poll)

    threading.Thread(target=worker.run, daemon=True, name="voice-login").start()
    root.after(150, _poll)
    root.mainloop()
    return saved["ok"]


# ================================================================
# Public entry point
# ================================================================
def run_switch_account(speak_fn, listen_fn) -> bool:
    """
    Call this when the user asks to switch/change Irembo accounts on this
    device. Deliberately does NOT clear the existing credentials first —
    save_credentials() overwrites the old entry only once a new login is
    fully captured and confirmed, so if the user cancels partway through
    (voice or text), the previous working login is untouched instead of
    leaving the device with no account at all.
    Returns True if a new login was saved, False if kept the old one.
    """
    speak_fn(
        "Are you sure you want to switch to a different Irembo account on this device? "
        "Say yes to continue."
    )
    confirm = listen_fn(timeout=15)
    if not confirm or "yes" not in confirm.lower():
        speak_fn("Okay, keeping your current account.")
        return False

    speak_fn(
        "Let's set up the new account. Your current login will only be "
        "replaced once the new one is saved."
    )
    return run_login_setup(speak_fn, listen_fn)


def run_login_setup(speak_fn, listen_fn) -> bool:
    """
    Call this once at startup when vault.has_credentials() is False.
    Asks the user (by voice) whether they want to set up their Irembo
    login by voice or by typing, then runs the matching popup.
    Returns True if credentials were saved, False if the user cancelled
    or setup failed.
    """
    speak_fn(
        "I don't have your Irembo login saved on this device yet. "
        "Would you like to set it up by voice, or by typing? "
        "Say 'voice' or 'text'."
    )

    choice = None
    for _ in range(MAX_METHOD_ATTEMPTS):
        reply = listen_fn(timeout=20)
        if reply is None:
            speak_fn("I didn't hear you. Say 'voice' or 'text'.")
            continue
        r = reply.lower()
        if "voice" in r:
            choice = "voice"
            break
        if "text" in r or "type" in r:
            choice = "text"
            break
        speak_fn("Sorry, please say 'voice' or 'text'.")

    if choice is None:
        speak_fn("I couldn't get a clear answer, so I'll show you a form to type into instead.")
        choice = "text"

    if choice == "text":
        speak_fn("A window has opened for you to type your phone number and password.")
        return _run_text_popup(speak_fn)
    else:
        return _run_voice_popup(speak_fn, listen_fn)