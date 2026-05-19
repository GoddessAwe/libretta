import os
import time
import numpy as np
import torch
import soundfile as sf

demucs_ok = False
try:
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    import torchaudio
    demucs_ok = True
except:
    pass


def has_demucs():
    return demucs_ok


def separate_stems(audio_path, out_dir, model_name="htdemucs", force_cpu=False):
    if not demucs_ok:
        print("[stems] demucs not installed, skipping")
        return None

    print(f"\nloading {model_name}...")
    model = get_model(model_name)

    dev = "cpu"
    if not force_cpu and torch.cuda.is_available():
        dev = "cuda"
        gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"GPU: {torch.cuda.get_device_name(0)} ({gb:.1f}GB)")
    else:
        print("CPU mode (go make food, this is gonna take a while)")

    model.to(dev)

    wav, sr = torchaudio.load(audio_path)
    if sr != model.samplerate:
        print(f"resampling {sr} -> {model.samplerate}")
        wav = torchaudio.transforms.Resample(sr, model.samplerate)(wav)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)

    wav = wav.unsqueeze(0).to(dev)

    print("separating stems...")
    t0 = time.time()

    with torch.no_grad():
        try:
            src = apply_model(model, wav, device=dev, segment=7.8)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print("OOM, trying smaller chunks...")
                torch.cuda.empty_cache()
                src = apply_model(model, wav, device=dev, segment=3.9)
            else:
                raise

    print(f"done in {time.time() - t0:.1f}s")

    src = src.cpu().numpy()
    os.makedirs(out_dir, exist_ok=True)
    paths = {}

    for i, name in enumerate(model.sources):
        p = os.path.join(out_dir, f"{name}.wav")
        sf.write(p, src[0, i].T, model.samplerate)
        paths[name] = p
        print(f"  {name} -> {p}")

    return paths
