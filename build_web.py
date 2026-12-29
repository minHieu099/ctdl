"""Nhúng kết quả thực nghiệm vào web demo: python build_web.py -> ../web/index.html"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S = json.load(open(ROOT / "results" / "summary.json", encoding="utf-8"))
r2 = lambda v: round(v, 3) if isinstance(v, float) else v
keep = ["exp", "spec", "wl", "alpha", "n", "cmp", "rot", "ns", "ns_sd", "entropy", "height_end"]
rows = [{k: r2(r[k]) for k in keep} for r in S["results"]]
data = {"meta": S["meta"], "rows": rows,
        "cross": {k: r2(v) for k, v in S["crossover_cmp"].items()},
        "crossNs": {k: r2(v) for k, v in S["crossover_ns"].items()}}
tpl = (ROOT / "web" / "template.html").read_text(encoding="utf-8")
out = tpl.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
(ROOT / "web" / "index.html").write_text(out, encoding="utf-8")
print("web/index.html", len(out) // 1024, "KB")
