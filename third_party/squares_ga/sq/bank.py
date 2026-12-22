"""Start store: runs/starts/n{n:04d}.npy (x, y, angle in radians) and
runs/starts/index.json {n: {"L": side}}.  Filled from the living-atlas output by the notebook; the polish worker writes every
improvement back here, so the next GA visit of that puzzle starts from the improved packing."""
import json, os
import numpy as np
ROOT = os.environ.get("GA_ROOT", "/kaggle/working/run")

def load_index():
    try:
        return {int(k): v for k, v in json.load(open(os.path.join(ROOT, "runs", "starts", "index.json"))).items()}
    except Exception:  # noqa: BLE001
        return {}

def load(n):
    return np.load(os.path.join(ROOT, "runs", "starts", f"n{int(n):04d}.npy"))