import os, sys, json, argparse
from pathlib import Path
from libretta.core import analyze
from libretta.stems import separate_stems, has_demucs
from libretta.transcribe import has_basic_pitch
from libretta.viz import render_spectrograms


def print_report(results, save_to):
    lines = []
    lines.append("=" * 60)
    lines.append("LIBRETTA ANALYSIS")
    lines.append("=" * 60)

    mix = next((r for r in results if r["stem"] == "mix"), None)
    stems = [r for r in results if r["stem"] != "mix"]

    if mix:
        lines.append(f"\n  {mix['dur']}s | {mix['bpm']} BPM | {mix['key']} (conf {mix['key_conf']})")
        lines.append(f"  {mix['beats']} beats | {mix['onsets']} onsets | {mix['dynamic_range_db']}dB range")
        lines.append(f"  harmonic ratio: {mix['harmonic_ratio']} | notes found: {mix['note_count']}")
        lines.append(f"  centroid: {mix['spectral_centroid']}Hz | rolloff: {mix['spectral_rolloff']}Hz")

        gf = mix.get("ghost_frequencies", {})
        if not gf.get("reliable", True):
            lines.append(f"\n  ghost frequencies: skipped (stem too quiet to measure)")
        elif gf.get("warnings"):
            lines.append(f"\n  !! GHOST FREQUENCIES DETECTED:")
            for w in gf["warnings"]:
                lines.append(f"     {w}")
            lines.append(f"     (filtered before analysis, but your mix has this problem)")
        else:
            lines.append(f"\n  ghost frequencies: clean")

        lines.append(f"\n  chroma:")
        mx = max(mix["chroma"].values())
        for n, v in mix["chroma"].items():
            bar = "#" * int((v / mx) * 25)
            lines.append(f"    {n:>2} {bar} {v:.3f}")

        if mix.get("pitch_histogram"):
            lines.append(f"\n  top notes (by frequency):")
            top = list(mix["pitch_histogram"].items())[:12]
            for name, count in top:
                lines.append(f"    {name:>4}: {count}x")

        if mix.get("chords"):
            lines.append(f"\n  chord progression:")
            prev = None
            chord_line = "    "
            for c in mix["chords"]:
                ch = c["chord"]
                if ch != prev:
                    chord_line += f"{ch} "
                    prev = ch
            lines.append(chord_line.rstrip())

    for s in stems:
        lines.append(f"\n  -- {s['stem'].upper()} --")

        gf = s.get("ghost_frequencies", {})
        if not gf.get("reliable", True):
            lines.append(f"  (nearly silent stem, analysis may be noise)")

        lines.append(f"  {s['bpm']} BPM | {s['key']} | {s['dynamic_range_db']}dB | h_ratio {s['harmonic_ratio']}")
        lines.append(f"  centroid {s['spectral_centroid']}Hz | {s['note_count']} notes")

        if s.get("pitch_histogram"):
            top = list(s["pitch_histogram"].items())[:8]
            lines.append(f"  top notes: {', '.join(f'{n}({c}x)' for n, c in top)}")

        if s.get("chords"):
            prev = None
            chord_line = "  chords: "
            for c in s["chords"]:
                ch = c["chord"]
                if ch != prev:
                    chord_line += f"{ch} "
                    prev = ch
            lines.append(chord_line.rstrip())

        if s["notes"]:
            lines.append(f"  first notes:")
            sorted_notes = sorted(s["notes"], key=lambda n: n["start"])
            for n in sorted_notes[:8]:
                lines.append(f"    {n['name']:>4} {n['start']:.2f}-{n['end']:.2f}s  vel:{n['vel']:.2f}")

    lines.append(f"\n{'=' * 60}\n")

    txt = "\n".join(lines)
    with open(save_to, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


def main():
    parser = argparse.ArgumentParser(
        prog="libretta",
        description="audio analysis pipeline: demucs + basic pitch + librosa",
    )
    parser.add_argument("audio", help="audio file path")
    parser.add_argument("--no-stems", action="store_true", help="skip stem separation")
    parser.add_argument("--no-images", action="store_true", help="skip spectrogram rendering")
    parser.add_argument("--model", default="htdemucs", help="htdemucs / htdemucs_ft / htdemucs_6s")
    parser.add_argument("--cpu", action="store_true", help="force cpu")
    parser.add_argument("-o", "--out", default=None, help="output dir")
    args = parser.parse_args()

    path = os.path.abspath(args.audio)
    if not os.path.isfile(path):
        print(f"cant find {path}")
        sys.exit(1)

    out = args.out or f"./analysis_{Path(path).stem}"
    os.makedirs(out, exist_ok=True)

    import torch
    print(f"file: {path}")
    print(f"output: {out}")
    print(f"cuda: {'yeah' if torch.cuda.is_available() else 'nah'}")
    print(f"basic-pitch: {'yeah' if has_basic_pitch() else 'nah (pyin fallback)'}")
    print(f"demucs: {'yeah' if has_demucs() else 'nah'}")

    all_res = []
    stem_paths = None

    print("\n--- full mix ---")
    all_res.append(analyze(path, "mix"))

    if not args.no_stems and has_demucs():
        stems_dir = os.path.join(out, "stems")
        stem_paths = separate_stems(path, stems_dir, model_name=args.model, force_cpu=args.cpu)
        if stem_paths:
            for sname, spath in stem_paths.items():
                print(f"\n--- {sname} ---")
                all_res.append(analyze(spath, sname))

    with open(os.path.join(out, "analysis.json"), "w") as f:
        json.dump(all_res, f, indent=2, default=lambda x: float(x) if hasattr(x, "item") else str(x))

    if not args.no_images:
        img_dir = os.path.join(out, "images")
        print("\n--- rendering spectrograms ---")

        mix_res = next((r for r in all_res if r["stem"] == "mix"), None)
        if mix_res:
            render_spectrograms(path, "mix", img_dir, notes=mix_res.get("notes"))

        if not args.no_stems and has_demucs() and stem_paths:
            for sname, spath in stem_paths.items():
                stem_res = next((r for r in all_res if r["stem"] == sname), None)
                stem_notes = stem_res.get("notes") if stem_res else None
                render_spectrograms(spath, sname, img_dir, notes=stem_notes)

    print_report(all_res, os.path.join(out, "report.txt"))
    print(f"all done, check {out}/")


if __name__ == "__main__":
    main()
