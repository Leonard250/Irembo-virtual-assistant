from transformers import Wav2Vec2BertProcessor, Wav2Vec2BertForCTC
import torch
import soundfile as sf
import numpy as np
import librosa  # only needed for resampling if audio isn't already 16kHz

# load model and processor
processor = Wav2Vec2BertProcessor.from_pretrained("badrex/w2v-bert-2.0-kinyarwanda-asr-1000h")
model = Wav2Vec2BertForCTC.from_pretrained("badrex/w2v-bert-2.0-kinyarwanda-asr-1000h")

# load audio
audio_input, sample_rate = sf.read("sample.wav")  # audio_input: numpy array, shape (n_samples,) or (n_samples, n_channels)

# convert stereo to mono if needed
if audio_input.ndim > 1:
    audio_input = np.mean(audio_input, axis=1)

# resample to 16kHz if needed (most ASR models expect this)
target_sr = 16000
if sample_rate != target_sr:
    audio_input = librosa.resample(audio_input, orig_sr=sample_rate, target_sr=target_sr)
    sample_rate = target_sr

# preprocess
inputs = processor(audio_input, sampling_rate=sample_rate, return_tensors="pt")

# inference
with torch.no_grad():
    logits = model(**inputs).logits

# decode
predicted_ids = torch.argmax(logits, dim=-1)
transcription = processor.batch_decode(predicted_ids)[0]
print(transcription)