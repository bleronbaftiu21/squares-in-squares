"""Puzzle ranker: every 2 minutes, orders the puzzles by how far the current best packing trails the best known one.

  gap(n)  = (L_current(n) - L_leader(n)) / sqrt(n)            in score units; L_leader from data/leaders.csv
  order   = descending gap(n) x size(n), size = 1.5 (n < 400), 1.0 (n < 700), 0.45 (n >= 700): the GA improves smaller
            puzzles faster per GPU-hour
  skipped = gap < 1e-5 (near ties: the LP polish handles them) and 45-degree puzzles: the side sits exactly on a 45-degree
            margin (L - floor(sqrt n) = a*sqrt(2)/2 mod 1 for some a) or the current packing has >= 5 squares at 45 degrees
            (a 45-degree block) - those need a different structure than the GA's moves provide.

Writes runs/ns.txt (the GA's puzzle list), runs/top_n.txt (threshold = the gap of the RANK_TOP-th puzzle, at least 2e-5:
a GA visit leaves its puzzle once the puzzle's gap falls below it) and runs/rank.json (for the dashboard).
With RANK_SPEED=1 the weight is also divided by n / 500 (a generation takes about n times as long), which suits short runs.
A fixed list in runs/ns_fixed.txt overrides the order."""
import csv, json, math, os, sys, time
import numpy as np
ROOT = os.environ.get("GA_ROOT", "/kaggle/working/run")
TOP, RANK_TOP, SIZE_W = int(os.environ.get("RANK_LIST", 400)), int(os.environ.get("RANK_TOP", 40)), os.environ.get("RANK_SIZE", "1") == "1"   # RANK_TOP 0 = short visits, no stay

def on_45(L, n):
    f = L - math.isqrt(n)
    return any(abs((a * math.sqrt(2) / 2 - f) - round(a * math.sqrt(2) / 2 - f)) < 2e-6 for a in range(1, 60))

def n45(n):
    """number of squares at 45 degrees in the current start packing"""
    try:
        t = np.mod(np.load(os.path.join(ROOT, "runs", "starts", f"n{n:04d}.npy"))[:, 2], math.pi / 2)
        return int((np.abs(t - math.pi / 4) < 1e-4).sum())
    except Exception:  # noqa: BLE001
        return 0

SPEED_W = os.environ.get("RANK_SPEED", "0") == "1"   # short runs: also divide by the time per generation (~ n)

def szf(n):
    w = (1.5 if n < 400 else 1.0 if n < 700 else 0.45) if SIZE_W else 1.0
    return w * (500.0 / n if SPEED_W else 1.0)

lead = {int(r["n"]): float(r["L"]) for r in csv.DictReader(open(os.path.join(ROOT, "data", "leaders.csv")))}
team = {int(r["n"]): r.get("team", "") for r in csv.DictReader(open(os.path.join(ROOT, "data", "leaders.csv")))}
while not os.path.exists(os.path.join(ROOT, "runs", "polish_stop")):
    try:
        idx = {int(k): v for k, v in json.load(open(os.path.join(ROOT, "runs", "starts", "index.json"))).items()}
        rows = []
        for n, v in idx.items():
            if n in lead:
                g = (v["L"] - lead[n]) / math.sqrt(n)
                k45 = n45(n) if g >= 1e-5 else 0
                rows.append(dict(n=n, L=v["L"], leader_L=lead[n], leader=team.get(n, ""), gap=g, n45=k45,
                                 on45=on_45(v["L"], n) or k45 >= 5, src=v.get("src", "")))
        cand = sorted((r for r in rows if r["gap"] >= 1e-5 and not r["on45"]), key=lambda r: -r["gap"] * szf(r["n"]))
        fixed = os.path.join(ROOT, "runs", "ns_fixed.txt")
        ns = [int(x) for x in open(fixed).read().split()] if os.path.exists(fixed) else [r["n"] for r in cand[:TOP]]
        thr = max(2e-5, cand[min(RANK_TOP, len(cand)) - 1]["gap"]) if cand and RANK_TOP > 0 else 1.0   # RANK_TOP=0: no puzzle stays
        for name, text in (("ns.txt", "\n".join(map(str, ns)) + "\n"), ("top_n.txt", f"{thr:.6e} {RANK_TOP}\n"),
                           ("rank.json", json.dumps(dict(t=time.time(), thr=thr, order=ns[:TOP], behind=len(cand),
                                                         rows=sorted(rows, key=lambda r: -r["gap"]))))):
            p = os.path.join(ROOT, "runs", name); open(p + ".tmp", "w").write(text); os.replace(p + ".tmp", p)
    except Exception as ex:  # noqa: BLE001
        print("rank error", ex, flush=True)
    time.sleep(120)