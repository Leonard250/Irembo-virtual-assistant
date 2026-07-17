"""
Piper TTS with live playback (speakers), not just file output.

Install extra dependency:
   pip install sounddevice numpy --break-system-packages
   (Windows: sounddevice will pull in the needed PortAudio binaries automatically)
"""

import numpy as np
import sounddevice as sd
from piper import PiperVoice

MODEL_PATH = "voices/en_US-amy-medium.onnx"


def speak(text: str):
    voice = PiperVoice.load(MODEL_PATH)
    sample_rate = voice.config.sample_rate

    # Open an output stream to your default speaker
    stream = sd.OutputStream(samplerate=sample_rate, channels=1, dtype="int16")
    stream.start()

    for audio_chunk in voice.synthesize(text):
        # audio_chunk.audio_int16_bytes is raw PCM bytes -> convert to numpy array
        pcm = np.frombuffer(audio_chunk.audio_int16_bytes, dtype=np.int16)
        stream.write(pcm)

    stream.stop()
    stream.close()


def speak_sentences(sentences: list[str]):
    """Speak sentence by sentence - mirrors streaming LLM output into TTS."""
    voice = PiperVoice.load(MODEL_PATH)
    sample_rate = voice.config.sample_rate

    stream = sd.OutputStream(samplerate=sample_rate, channels=1, dtype="int16")
    stream.start()

    for sentence in sentences:
        print(f"Speaking: {sentence!r}")
        for audio_chunk in voice.synthesize(sentence):
            pcm = np.frombuffer(audio_chunk.audio_int16_bytes, dtype=np.int16)
            stream.write(pcm)

    stream.stop()
    stream.close()


if __name__ == "__main__":
    speak("Muraho! This is Piper text to speech, speaking live through your speakers.")

    speak_sentences([
        "Welcome to Irembo.",
        "Please tell me which service you would like to access.",
        "I can help with passport applications, business registration, and more.",
    ])