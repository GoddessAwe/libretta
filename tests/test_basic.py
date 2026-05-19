import os
import tempfile
import numpy as np
import soundfile as sf


def make_test_wav(path, duration=3.0, sr=22050):
    # A4 (440Hz) sine wave, simple but enough to test the pipeline
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    y = 0.5 * np.sin(2 * np.pi * 440 * t)
    # add a little C5 (523Hz) on top so chord detection has something to chew on
    y += 0.3 * np.sin(2 * np.pi * 523.25 * t)
    sf.write(path, y, sr)
    return path


def test_analyze():
    from libretta.core import analyze

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        wav_path = f.name

    try:
        make_test_wav(wav_path)
        result = analyze(wav_path, tag="test")

        assert result["stem"] == "test"
        assert result["dur"] > 0
        assert result["bpm"] > 0
        assert isinstance(result["key"], str)
        assert len(result["chroma"]) == 12
        assert result["note_count"] >= 0
        assert isinstance(result["notes"], list)
        assert isinstance(result["chords"], list)
        assert "ghost_frequencies" in result

        print("all checks passed")
        print(f"  key: {result['key']} (conf {result['key_conf']})")
        print(f"  bpm: {result['bpm']}")
        print(f"  notes: {result['note_count']}")
        print(f"  chords: {len(result['chords'])}")
        print(f"  ghosts reliable: {result['ghost_frequencies']['reliable']}")

    finally:
        os.unlink(wav_path)


if __name__ == "__main__":
    test_analyze()
    print("\ntest passed, libretta works")
