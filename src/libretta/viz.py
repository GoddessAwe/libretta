import os
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from libretta.core import NOTES


def render_spectrograms(path, tag, out_dir, notes=None):
    print(f"  {tag}: rendering spectrograms")
    y, sr = librosa.load(path, sr=22050, mono=True)
    dur = librosa.get_duration(y=y, sr=sr)
    os.makedirs(out_dir, exist_ok=True)

    plt.style.use("dark_background")

    # --- combined overview ---
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(4, 1, height_ratios=[2, 2, 1.5, 1], hspace=0.35)

    # mel spectrogram
    ax1 = fig.add_subplot(gs[0])
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    S_db = librosa.power_to_db(S, ref=np.max)
    img1 = librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="mel", ax=ax1, cmap="magma")
    ax1.set_title(f"{tag} - mel spectrogram", fontsize=11, pad=8)
    ax1.set_xlabel("")
    fig.colorbar(img1, ax=ax1, format="%+2.0f dB", pad=0.01)

    # chromagram
    ax2 = fig.add_subplot(gs[1])
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    img2 = librosa.display.specshow(chroma, sr=sr, x_axis="time", y_axis="chroma", ax=ax2, cmap="coolwarm")
    ax2.set_title(f"{tag} - chromagram", fontsize=11, pad=8)
    ax2.set_xlabel("")
    fig.colorbar(img2, ax=ax2, pad=0.01)

    # piano roll from detected notes
    ax3 = fig.add_subplot(gs[2])
    if notes and len(notes) > 0:
        for n in notes:
            x = n["start"]
            w = n["end"] - n["start"]
            p = n["pitch"]
            v = n.get("vel", 0.5)
            color = plt.cm.plasma(v)
            ax3.barh(p, w, left=x, height=0.8, color=color, alpha=0.85, linewidth=0)
        pitches = [n["pitch"] for n in notes]
        ax3.set_ylim(min(pitches) - 2, max(pitches) + 2)
        ax3.set_xlim(0, dur)
        yticks = range(min(pitches), max(pitches) + 1, 4)
        ax3.set_yticks(list(yticks))
        ax3.set_yticklabels([NOTES[p % 12] + str(p // 12 - 1) for p in yticks], fontsize=7)
    else:
        ax3.text(dur / 2, 60, "no notes detected", ha="center", va="center", fontsize=10, alpha=0.5)
        ax3.set_xlim(0, dur)
        ax3.set_ylim(30, 90)
    ax3.set_title(f"{tag} - piano roll (color = velocity)", fontsize=11, pad=8)
    ax3.set_xlabel("")

    # waveform
    ax4 = fig.add_subplot(gs[3])
    times = np.linspace(0, dur, len(y))
    ax4.plot(times, y, linewidth=0.3, color="#00d4ff", alpha=0.7)
    ax4.set_xlim(0, dur)
    ax4.set_title(f"{tag} - waveform", fontsize=11, pad=8)
    ax4.set_xlabel("time (s)")
    ax4.set_ylim(-1, 1)

    overview_path = os.path.join(out_dir, f"{tag}_overview.png")
    fig.savefig(overview_path, dpi=150, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    print(f"  {tag}: saved {overview_path}")

    # --- ghost frequency spectrum ---
    fig2, ax = plt.subplots(figsize=(14, 4))
    y_native, sr_native = librosa.load(path, sr=None, mono=True)
    fft = np.abs(np.fft.rfft(y_native))
    freqs = np.fft.rfftfreq(len(y_native), 1.0 / sr_native)
    fft_db = 20 * np.log10(fft + 1e-10)

    ax.plot(freqs, fft_db, linewidth=0.4, color="#ff6b6b", alpha=0.8)
    ax.axvline(20, color="#ffff00", linewidth=1, linestyle="--", alpha=0.6, label="20Hz (sub cutoff)")
    ax.axvline(18000, color="#ffff00", linewidth=1, linestyle="--", alpha=0.6, label="18kHz (ultra cutoff)")
    ax.axvspan(0, 20, alpha=0.15, color="red", label="subsonic zone")
    ax.axvspan(18000, freqs[-1], alpha=0.15, color="red", label="ultrasonic zone")
    ax.set_xscale("log")
    ax.set_xlim(5, sr_native / 2)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("magnitude (dB)")
    ax.set_title(f"{tag} - frequency spectrum (ghost frequency check)", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.15)

    spectrum_path = os.path.join(out_dir, f"{tag}_spectrum.png")
    fig2.savefig(spectrum_path, dpi=150, bbox_inches="tight", facecolor="black")
    plt.close(fig2)
    print(f"  {tag}: saved {spectrum_path}")

    return [overview_path, spectrum_path]
