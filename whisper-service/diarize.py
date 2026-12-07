"""Who speaks when in a 16 kHz mono WAV (pcm_s16le, as convert_to_wav of whisper_api.py writes it).

Usage: python diarize.py <wav> <speakers: a number or 0 - found by the clustering>
Loads the model at once, prints {"ready": true} and waits for a line on stdin: whisper_api.py starts it together with
the decoding of the file and lets it work when the decoding is over, so the two never share the GPU. Then it prints
{"progress": 0.0-1.0} while it works and {"turns": [[start, end, speaker], ...]} at the end (seconds, the speakers
numbered from 0, no overlap: the exclusive diarization, made to be matched with the words of a transcription).

Runs as a process of its own: it can be stopped at once when the client goes away, and its GPU memory goes back to the
other models when it ends.

The model: pyannote speaker-diarization-community-1 (CC-BY-4.0): the pyannote segmentation finds the voices of every
10 s window, a WeSpeaker ResNet34 embedding tells them apart, VBx clustering joins the windows. Language-independent:
the voices are told apart, not the words. The model is gated on Hugging Face: its files are put into the volume of
docker-compose.yml by hand (see README), nothing is fetched here.
"""
import json
import os
import sys
import wave

# no usage metrics to pyannote.ai (on by default in pyannote.audio 4) and no question to the Hub: the model is local
os.environ["PYANNOTE_METRICS_ENABLED"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from pyannote.audio import Pipeline  # noqa: E402

MODEL = os.getenv("DIARIZATION_MODEL", "/opt/diarization/community-1")
DEVICE = os.getenv("DIARIZATION_DEVICE", "cuda")
# the CPU threads of torch: the work is on the GPU, the threads only feed it
THREADS = int(os.getenv("DIARIZATION_THREADS", 4))
# Without the number of the voices the clustering may make a small group of a few windows of a speaker (a laugh, a
# word said louder, another microphone). A group with less speech than this share of all the speech and less than
# MIN_VOICE_SECONDS is not taken for a speaker: it goes to the speaker whose voice is the most like it. Measured
# 2026-12-07 on 14 recordings of 2-4 people: the number found right in 11 of them instead of 7, no meeting got worse
MIN_VOICE_SHARE = float(os.getenv("DIARIZATION_MIN_VOICE_SHARE", 0.05))
MIN_VOICE_SECONDS = float(os.getenv("DIARIZATION_MIN_VOICE_SECONDS", 15))
MAX_SPEAKERS = 8
RATE = 16000
# the share of the progress of each step of the pipeline (the embeddings take most of the time)
STEPS = {"segmentation": (0.0, 0.25), "embeddings": (0.25, 0.95)}


def say(**fields):
    print(json.dumps(fields), flush=True)


def load(path):
    with wave.open(path, "rb") as audio:
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return torch.from_numpy(samples).unsqueeze(0)


def load_pipeline():
    torch.set_num_threads(THREADS)
    return Pipeline.from_pretrained(MODEL)


def diarize(pipeline, waveform, speakers, progress=None):
    """The turns [start, end, speaker] by start; speakers: the number of the voices, 0 - found by the clustering."""
    def hook(step_name, step_artifact, file=None, total=None, completed=None):
        if progress and step_name in STEPS and total:
            low, high = STEPS[step_name]
            progress(low + (high - low) * min(completed or 0, total) / total)

    options = {"num_speakers": speakers} if speakers > 0 else {"max_speakers": MAX_SPEAKERS}
    output = pipeline({"waveform": waveform, "sample_rate": RATE}, hook=hook, **options)
    turns = [[turn.start, turn.end, label]
             for turn, _, label in output.exclusive_speaker_diarization.itertracks(yield_label=True)]
    if speakers <= 0 and turns:
        labels = output.speaker_diarization.labels()
        centroids = output.speaker_embeddings
        prints = {label: centroids[i] for i, label in enumerate(labels)} if centroids is not None else {}
        turns = merge_small(turns, prints)
    numbers = {}
    for turn in sorted(turns):
        turn[2] = numbers.setdefault(turn[2], len(numbers))
    return sorted(turns)


def merge_small(turns, prints):
    """The small groups (MIN_VOICE_SHARE) given to the big speaker with the most similar voice print (cosine of the
    centroids of the clustering), or, without a usable print, turn by turn to the speaker of the nearest turn."""
    speech = {}
    for start, end, speaker in turns:
        speech[speaker] = speech.get(speaker, 0.0) + end - start
    total = sum(speech.values())
    big = [s for s, seconds in speech.items() if seconds >= MIN_VOICE_SHARE * total or seconds >= MIN_VOICE_SECONDS]
    if not big:
        big = [max(speech, key=speech.get)]
    if len(big) == len(speech):
        return turns

    def unit(vector):
        if vector is None or not np.all(np.isfinite(vector)):
            return None
        norm = np.linalg.norm(vector)
        return vector / norm if norm else None

    big_prints = {s: unit(prints.get(s)) for s in big}
    big_prints = {s: p for s, p in big_prints.items() if p is not None}
    target = {}
    for small in speech.keys() - set(big):
        own = unit(prints.get(small))
        if own is not None and big_prints:
            target[small] = max(big_prints, key=lambda s: float(big_prints[s] @ own))
    kept = [t for t in turns if t[2] in big]
    merged = []
    for start, end, speaker in turns:
        if speaker not in big:
            if speaker in target:
                speaker = target[speaker]
            else:
                middle = (start + end) / 2
                speaker = min(kept, key=lambda t: abs((t[0] + t[1]) / 2 - middle))[2]
        merged.append([start, end, speaker])
    return merged


def main():
    path, speakers = sys.argv[1], int(sys.argv[2])
    pipeline = load_pipeline()
    waveform = load(path)
    say(ready=True)
    # the decoding of the file is over (or the line never comes and the process is killed)
    if not sys.stdin.readline():
        return
    pipeline.to(torch.device(DEVICE))
    reported = [0.0]

    def progress(share):
        if share - reported[0] >= 0.02:
            reported[0] = share
            say(progress=round(share, 3))

    turns = diarize(pipeline, waveform, speakers, progress)
    say(turns=[[round(start, 3), round(end, 3), speaker] for start, end, speaker in turns])


if __name__ == "__main__":
    main()
