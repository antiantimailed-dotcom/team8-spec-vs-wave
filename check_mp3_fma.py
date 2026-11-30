"""Compare clean vs MP3 vs 2 kHz low-pass on FMA test clips, using the exact robustness.py code.

Run from the repo root:
    python -u check_mp3_fma.py                  # FMA 6,400
    python -u check_mp3_fma.py gtzan_filtered   # same checks on GTZAN, for comparison
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from common import GENRES, SLICE  # noqa: E402
from model import LogMel  # noqa: E402
from robustness import (SETTINGS, SPEC, WAVE, _delay, load_clean, load_models, load_runs,  # noqa: E402
                        lowpass, mp3, pick_device, predict, test_set)

LIMIT = 100   # number of test clips; use 20 for a quick first look

name = sys.argv[1] if len(sys.argv) > 1 else "fma_6400"
s = SETTINGS[name]
ids, y = test_set(s, limit=LIMIT)
clean = load_clean(s["dataset"], ids)
print(f"{name}: {len(ids)} test clips loaded", flush=True)


def as_stored(a):                      # robustness.py stores degraded audio as float16
    return a.astype(np.float16).astype(np.float32)


mp3_audio, lp_audio = [], []
for k, x in enumerate(clean):
    mp3_audio.append(as_stored(mp3(x, 64)))
    lp_audio.append(as_stored(lowpass(x, 2000)))
    if (k + 1) % 10 == 0 or k + 1 == len(clean):
        print(f"  degraded {k + 1}/{len(clean)}", flush=True)
mp3_audio, lp_audio = np.stack(mp3_audio), np.stack(lp_audio)

# ---- 1. waveform checks on the first 5 clips ----
logmel = LogMel()


def mel(a):
    with torch.no_grad():
        m = logmel(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).view(-1, SLICE))
    return m.mean().item(), 100 * (m <= -99.9).float().mean().item()


print("\nclip | peak clean/mp3 | rms ratio | leftover lag | corr | mel dB clean/mp3/lp2k | % bins at floor clean/mp3/lp2k")
for i in range(min(5, len(clean))):
    x, m3, lp = clean[i], mp3_audio[i], lp_audio[i]
    rms = np.sqrt(np.mean(m3 ** 2)) / max(np.sqrt(np.mean(x ** 2)), 1e-12)
    corr = np.corrcoef(x, m3)[0, 1]
    (mc, fc), (mm, fm), (ml, fl) = mel(x), mel(m3), mel(lp)
    print(f"{i:4d} | {np.abs(x).max():.2f}/{np.abs(m3).max():.2f} | {rms:.3f} | {_delay(x, m3):5d} | {corr:.3f} "
          f"| {mc:.1f}/{mm:.1f}/{ml:.1f} | {fc:.1f}/{fm:.1f}/{fl:.1f}", flush=True)

# ---- 2. what one model of each type predicts (does it collapse onto one genre?) ----
runs = load_runs(s["dataset"], s["split"], models=[SPEC, WAVE])
runs = runs[runs["size"] == s["size"]] if s["size"] else runs[runs["size"].isna()]
runs = runs[[(d / "best.pt").exists() for d in runs["run_dir"]]]
runs = runs.sort_values("seed").groupby("model").head(1)
if runs.empty:
    raise SystemExit(f"\nNo best.pt checkpoints found for {name}, so part 2 is skipped.")

genres = GENRES[s["dataset"]]
device = pick_device()
models = load_models(runs, len(genres), device)
print("\ngenres:", genres)
print("true counts:", np.bincount(y, minlength=len(genres)))
for _, r in runs.iterrows():
    for cond, audio in (("clean", clean), ("mp3_64k", mp3_audio), ("lowpass_2k", lp_audio)):
        p = predict(models[r["run_id"]], audio.astype(np.float16), device)
        print(f"{r['model']:16s} {cond:10s} acc {np.mean(p == y):.3f}  predicted counts {np.bincount(p, minlength=len(genres))}",
              flush=True)
