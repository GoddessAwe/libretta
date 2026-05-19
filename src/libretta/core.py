import numpy as np
import librosa
from scipy.signal import butter, sosfilt

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

maj_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
min_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def guess_key(y, sr):
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    c = chroma.mean(axis=1)
    c = c / (c.sum() + 1e-8)

    best = -999
    result = "C major"
    for name, prof in [("major", maj_profile), ("minor", min_profile)]:
        p = prof / prof.sum()
        for shift in range(12):
            corr = np.corrcoef(c, np.roll(p, shift))[0, 1]
            if corr > best:
                best = corr
                result = f"{NOTES[shift]} {name}"
    return result, best


def check_ghosts(path, rms_threshold=0.001):
    y_raw, sr_raw = librosa.load(path, sr=None, mono=True)
    nyquist = sr_raw / 2

    stem_rms = float(np.sqrt(np.mean(y_raw ** 2)))
    is_silent = stem_rms < rms_threshold

    fft = np.abs(np.fft.rfft(y_raw))
    freqs = np.fft.rfftfreq(len(y_raw), 1.0 / sr_raw)
    total_energy = np.sum(fft ** 2) + 1e-12

    sub_mask = freqs < 20
    sub_energy = np.sum(fft[sub_mask] ** 2)
    sub_pct = (sub_energy / total_energy) * 100

    ultra_mask = freqs > 18000
    ultra_energy = np.sum(fft[ultra_mask] ** 2)
    ultra_pct = (ultra_energy / total_energy) * 100

    warnings = []
    if is_silent:
        warnings.append(f"stem nearly silent (RMS {stem_rms:.6f}), ghost readings unreliable")
    else:
        if sub_pct > 0.5:
            warnings.append(f"subsonic energy below 20Hz: {sub_pct:.2f}% of total (this eats headroom)")
        if ultra_pct > 0.3 and nyquist > 18000:
            warnings.append(f"ultrasonic energy above 18kHz: {ultra_pct:.2f}% of total (limiter bait)")

    return {
        "sub_pct": round(float(sub_pct), 3),
        "ultra_pct": round(float(ultra_pct), 3),
        "native_sr": int(sr_raw),
        "stem_rms": round(float(stem_rms), 6),
        "reliable": not is_silent,
        "warnings": warnings,
    }


def clean_signal(y, sr, lo=20, hi=None):
    sos = butter(5, lo, btype="highpass", fs=sr, output="sos")
    y = sosfilt(sos, y)
    if hi and sr > hi * 2.2:
        sos_lp = butter(5, hi, btype="lowpass", fs=sr, output="sos")
        y = sosfilt(sos_lp, y)
    return y


def analyze(path, tag="mix"):
    from libretta.chords import guess_chords_per_beat
    from libretta.transcribe import transcribe_notes

    print(f"  {tag}: loading")
    y, sr = librosa.load(path, sr=22050, mono=True)
    dur = librosa.get_duration(y=y, sr=sr)

    print(f"  {tag}: checking for ghost frequencies")
    ghosts = check_ghosts(path)
    for w in ghosts["warnings"]:
        print(f"  {tag}: !! {w}")

    y = clean_signal(y, sr, lo=20)

    print(f"  {tag}: crunching numbers")

    tempo_raw, beats = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(tempo_raw[0]) if hasattr(tempo_raw, "__len__") else float(tempo_raw)
    beat_t = librosa.frames_to_time(beats, sr=sr).tolist()

    key, key_conf = guess_key(y, sr)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)

    onsets = librosa.onset.onset_detect(y=y, sr=sr)
    onset_t = librosa.frames_to_time(onsets, sr=sr).tolist()

    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).mean(axis=1)
    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]

    yh, yp = librosa.effects.hpss(y)
    h_ratio = float(np.abs(yh).sum() / (np.abs(y).sum() + 1e-8))

    print(f"  {tag}: detecting chords")
    chords = guess_chords_per_beat(y, sr, beat_t) if len(beat_t) > 1 else []

    midi_notes = transcribe_notes(path, y, sr, tag)
    midi_notes.sort(key=lambda n: n["start"])

    pitch_hist = {}
    for n in midi_notes:
        name = n["name"]
        pitch_hist[name] = pitch_hist.get(name, 0) + 1
    pitch_hist = dict(sorted(pitch_hist.items(), key=lambda x: -x[1]))

    return {
        "stem": tag,
        "dur": round(dur, 2),
        "bpm": round(tempo, 1),
        "key": key,
        "key_conf": round(float(key_conf), 3),
        "beats": len(beat_t),
        "beat_times": [round(t, 3) for t in beat_t],
        "onsets": len(onset_t),
        "chroma": {NOTES[i]: round(float(v), 4) for i, v in enumerate(chroma)},
        "chords": chords,
        "spectral_centroid": round(float(cent.mean()), 1),
        "spectral_bw": round(float(bw.mean()), 1),
        "spectral_rolloff": round(float(rolloff.mean()), 1),
        "mfcc": [round(float(v), 3) for v in mfcc],
        "rms_mean": round(float(rms.mean()), 5),
        "rms_std": round(float(rms.std()), 5),
        "dynamic_range_db": round(float(20 * np.log10((rms.max() + 1e-8) / (rms.min() + 1e-8))), 1),
        "zcr": round(float(zcr.mean()), 5),
        "harmonic_ratio": round(h_ratio, 3),
        "note_count": len(midi_notes),
        "pitch_histogram": pitch_hist,
        "notes": midi_notes,
        "ghost_frequencies": ghosts,
    }
