import numpy as np
import librosa
from libretta.core import NOTES


CHORD_TEMPLATES = {
    "maj": [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0],
    "min": [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    "dim": [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
    "aug": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    "7":   [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
    "m7":  [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0],
    "maj7":[1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1],
}


def guess_chords_per_beat(y, sr, beat_times):
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    beat_frames = librosa.time_to_frames(beat_times, sr=sr)
    chords = []

    for i in range(len(beat_frames)):
        start = beat_frames[i]
        end = beat_frames[i + 1] if i + 1 < len(beat_frames) else chroma.shape[1]
        if start >= chroma.shape[1]:
            break
        segment = chroma[:, start:end].mean(axis=1)
        segment = segment / (segment.sum() + 1e-8)

        best_chord = "?"
        best_score = -999
        for root in range(12):
            for quality, template in CHORD_TEMPLATES.items():
                t = np.roll(template, root).astype(float)
                t = t / (t.sum() + 1e-8)
                score = np.corrcoef(segment, t)[0, 1]
                if score > best_score:
                    best_score = score
                    best_chord = f"{NOTES[root]}{quality}"

        chords.append({
            "time": round(float(beat_times[i]), 3),
            "chord": best_chord,
            "conf": round(float(best_score), 3),
        })

    return chords
