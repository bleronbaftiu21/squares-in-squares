"""CPU polish worker: every GA candidate (runs/cand/*.npz) goes through the exact contact LP (sq.lp.reclose: angles fixed,
every touching pair keeps a separating axis, minimise the box side; scipy HiGHS), is checked (minimum gap >= -1e-12 in
float64, all squares inside the box) and, if it beats the current best, replaces it in runs/starts (the GA's next visit
starts there).  Every improvement is logged to runs/improvements.csv (time, n, side before, GA side, polished side,
score gain, source)."""
import csv, glob, json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sq import bank
from sq.core import min_gap, normalize, side
from sq.lp import reclose

ROOT = bank.ROOT
CAND, DONE = os.path.join(ROOT, "runs", "cand"), os.path.join(ROOT, "runs", "cand_done")
LOG = os.path.join(ROOT, "runs", "improvements.csv")
os.makedirs(DONE, exist_ok=True)
if not os.path.exists(LOG):
    with open(LOG, "w", newline="") as fh:
        csv.writer(fh).writerow(["t", "n", "L_before", "L_ga", "L_polished", "gain_score", "source"])

def legal(p):
    q = normalize(p)
    return min_gap(q) >= -1e-12, q, side(q)

while not os.path.exists(os.path.join(ROOT, "runs", "polish_stop")):
    files = sorted(glob.glob(os.path.join(CAND, "*.npz")), key=os.path.getmtime)
    for f in files:
        try:
            z = np.load(f); n = int(z["n"]); P = np.asarray(z["P"], float); src = str(z["kind"])
        except Exception:  # noqa: BLE001
            os.replace(f, os.path.join(DONE, os.path.basename(f))); continue
        idx = bank.load_index(); L_before = float(idx[n]["L"]) if n in idx else math.inf
        ok, q, L_ga = legal(P)
        best = (L_ga, q) if ok else (math.inf, None)
        try:
            r, Lr = reclose(q if ok else normalize(P), time_limit=30.0)
            ok2, q2, L2 = legal(r)
            if ok2 and L2 < best[0]:
                best = (L2, q2)
        except Exception as ex:  # noqa: BLE001
            print("polish error", n, ex, flush=True)
        if best[1] is not None and best[0] < L_before - 1e-12:
            np.save(os.path.join(ROOT, "runs", "starts", f"n{n:04d}.npy"), best[1])
            idx[n] = {"L": float(best[0]), "src": src, "t": time.time()}
            tmp = os.path.join(ROOT, "runs", "starts", "index.json.tmp")
            json.dump({str(k): v for k, v in idx.items()}, open(tmp, "w")); os.replace(tmp, os.path.join(ROOT, "runs", "starts", "index.json"))
            with open(LOG, "a", newline="") as fh:
                csv.writer(fh).writerow([f"{time.time():.1f}", n, f"{L_before:.12f}", f"{L_ga:.12f}", f"{best[0]:.12f}",
                                         f"{(L_before - best[0]) / math.sqrt(n):.3e}", src])
            print(f"n={n}: {L_before:.9f} -> {best[0]:.9f} (GA {L_ga:.9f}), gain {(L_before - best[0]) / math.sqrt(n):.2e}", flush=True)
        os.replace(f, os.path.join(DONE, os.path.basename(f)))
    time.sleep(3)