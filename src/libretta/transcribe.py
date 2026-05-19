import numpy as np
import librosa
from pathlib import Path
from libretta.core import NOTES

bp = None
try:
    from basic_pitch.inference import predict as bp_predict
    from basic_pitch import ICASSP_2022_MODEL_PATH
    bp = True
except:
    bp = False


def has_basic_pitch():
    return bp is True


def pyin_fallback(y, sr):
    f0, voiced, probs = librosa.pyin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=sr)
    times = librosa.times_like(f0, sr=sr)
    notes = []
    cur = None
    for i in range(len(f0)):
        if voiced[i] and not np.isnan(f0[i]):
            midi = int(round(librosa.hz_to_midi(f0[i])))
            if cur is None or cur["pitch"] != midi:
                if cur:
                    cur["end"] = round(float(times[i]), 3)
                    notes.append(cur)
                cur = {
                    "start": round(float(times[i]), 3),
                    "end": 0,
                    "pitch": midi,
                    "name": NOTES[midi % 12] + str(midi // 12 - 1),
                    "vel": round(float(probs[i]), 3),
                }
        else:
            if cur:
                cur["end"] = round(float(times[i]), 3)
                notes.append(cur)
                cur = None
    if cur:
        cur["end"] = round(float(times[-1]), 3)
        notes.append(cur)
    return notes


def transcribe_notes(path, y, sr, tag="mix"):
    midi_notes = []

    if tag == "drums":
        print(f"  {tag}: skipping pitch (its drums lol)")
        return midi_notes

    if bp:
        print(f"  {tag}: basic pitch transcription")
        try:
            _, midi_data, note_events = bp_predict(path)
            for ev in note_events:
                st, en, pitch, vel, pb = ev
                midi_notes.append({
                    "start": round(float(st), 3),
                    "end": round(float(en), 3),
                    "pitch": int(pitch),
                    "name": NOTES[int(pitch) % 12] + str(int(pitch) // 12 - 1),
                    "vel": round(float(vel), 3),
                })
            mid_path = Path(path).with_suffix(".mid")
            midi_data.write(str(mid_path))
            print(f"  {tag}: midi -> {mid_path}")
        except Exception as e:
            print(f"  {tag}: basic pitch choked ({e}), falling back to pyin")
            midi_notes = pyin_fallback(y, sr)
    else:
        print(f"  {tag}: pyin fallback")
        midi_notes = pyin_fallback(y, sr)

    return midi_notes
