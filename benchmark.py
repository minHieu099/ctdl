"""
Bộ thực nghiệm. Chạy:  python benchmark.py [--quick]
Kết quả: ../results/results.json

E1  Quét độ lệch Zipf alpha                -> tìm điểm crossover
E2  Các kịch bản tải (uniform, web proxy, trending, tuần tự, ...)
E3  Quét tham số của biến thể đề xuất (c) và splay ngẫu nhiên (p)
E4  Khả năng mở rộng theo kích thước n
E5  Trace thật NASA-HTTP (nếu có file data/NASA_access_log_Jul95[.gz])
"""
import json
import os
import platform
import random
import statistics
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import workloads as W
from trees import make_tree

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
DATA = ROOT / "data"

QUICK = "--quick" in sys.argv
N = 2_000 if QUICK else 10_000
M = 20_000 if QUICK else 200_000
SEEDS = [1, 2] if QUICK else [1, 2, 3]
MAIN = ["splay", "avl", "rb", "rand:0.1", "cond:1.5", "hybrid:1.5:0.05"]


def gen_trace(wl, n, m, seed):
    rng = random.Random(seed * 1_000_003 + n)
    kind = wl["kind"]
    if kind == "zipf":
        return W.zipf_trace(n, m, wl["alpha"], rng)
    if kind == "web":
        return W.web_proxy_trace(n, m, rng)
    if kind == "trending":
        return W.trending_trace(n, m, rng)
    if kind == "seq":
        return W.sequential_trace(n, m)
    if kind == "nasa":
        urls = W.load_nasa_trace(wl["path"], m)
        return urls
    raise ValueError(kind)


def run_one(task):
    exp, spec, wl, n, m, seed = task
    trace = gen_trace(wl, n, m, seed)
    keys = sorted(set(trace)) if wl["kind"] == "nasa" else list(range(n))
    rng = random.Random(seed)
    rng.shuffle(keys)                          # chèn theo thứ tự ngẫu nhiên
    t = make_tree(spec, seed)
    for k in keys:
        t.insert(k)
    t.reset_stats()
    search = t.search
    t0 = time.perf_counter()
    for k in trace:
        search(k)
    dt = time.perf_counter() - t0
    ops = len(trace)
    return {
        "exp": exp, "spec": spec, "tree": t.name, "wl": wl.get("label", wl["kind"]),
        "alpha": wl.get("alpha"), "n": len(keys), "m": ops, "seed": seed,
        "cmp": t.cmp / ops, "rot": t.rot / ops, "splays": t.splays / ops,
        "ns": dt / ops * 1e9, "height_end": t.height(),
        "entropy": W.entropy_bits(trace),
    }


def build_tasks():
    tasks = []
    # E1
    for a in [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6]:
        for s in MAIN:
            for sd in SEEDS:
                tasks.append(("E1", s, {"kind": "zipf", "alpha": a}, N, M, sd))
    # E2
    wls = [
        {"kind": "zipf", "alpha": 0.0, "label": "Đều (uniform)"},
        {"kind": "zipf", "alpha": 0.8, "label": "Zipf 0.8"},
        {"kind": "web", "label": "Web proxy mô phỏng"},
        {"kind": "trending", "label": "Xu hướng thay đổi"},
        {"kind": "seq", "label": "Quét tuần tự"},
    ]
    for wl in wls:
        for s in MAIN:
            for sd in SEEDS:
                tasks.append(("E2", s, wl, N, M, sd))
    # E3
    variants = ["splay"] + [f"cond:{c}" for c in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]] \
        + [f"rand:{p}" for p in [0.02, 0.05, 0.1, 0.25, 0.5]] \
        + [f"hybrid:{c}:{p}" for c in [1.25, 1.5, 2.0] for p in [0.02, 0.05, 0.1]]
    for a in [0.8, 1.2]:
        for s in variants:
            for sd in SEEDS:
                tasks.append(("E3", s, {"kind": "zipf", "alpha": a}, N, M, sd))
    # E4
    for n in ([500, 2_000, 8_000] if QUICK else [1_000, 4_000, 16_000, 64_000]):
        for s in MAIN:
            for sd in SEEDS:
                tasks.append(("E4", s, {"kind": "zipf", "alpha": 0.8}, n, M, sd))
    # E5
    for name in ["NASA_access_log_Jul95.gz", "NASA_access_log_Jul95"]:
        p = DATA / name
        if p.exists():
            for s in MAIN:
                for sd in SEEDS:
                    tasks.append(("E5", s, {"kind": "nasa", "path": str(p), "label": "NASA-HTTP 07/1995"},
                                  0, 1_000_000, sd))
            break
    return tasks


def aggregate(rows):
    groups = {}
    for r in rows:
        key = (r["exp"], r["spec"], r["wl"], r["alpha"], r["n"])
        groups.setdefault(key, []).append(r)
    out = []
    for (exp, spec, wl, alpha, n), rs in groups.items():
        agg = {"exp": exp, "spec": spec, "tree": rs[0]["tree"], "wl": wl, "alpha": alpha,
               "n": n, "m": rs[0]["m"], "runs": len(rs)}
        for f in ["cmp", "rot", "splays", "ns", "height_end", "entropy"]:
            vals = [r[f] for r in rs]
            agg[f] = statistics.mean(vals)
            agg[f + "_sd"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        out.append(agg)
    out.sort(key=lambda r: (r["exp"], r["wl"], r["alpha"] or 0, r["n"], r["spec"]))
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    tasks = build_tasks()
    # task nặng chạy trước để cân bằng tải
    tasks.sort(key=lambda t: (-t[3], t[2].get("alpha") or 0))
    workers = max(1, (os.cpu_count() or 2) - 2)
    print(f"{len(tasks)} lần chạy, {workers} tiến trình, N={N}, M={M}")
    t0 = time.time()
    rows = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(r)
            if i % 25 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}  ({time.time() - t0:.0f}s)", flush=True)
    meta = {
        "N": N, "M": M, "seeds": SEEDS, "quick": QUICK,
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu": platform.processor(), "workers": workers,
        "elapsed_s": round(time.time() - t0, 1),
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    json.dump({"meta": meta, "results": aggregate(rows), "raw": rows},
              open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("Đã ghi", OUT / "results.json", f"({meta['elapsed_s']}s)")
