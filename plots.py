"""Vẽ biểu đồ từ results/results.json -> results/figs/*.png  (python plots.py)"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figs"
FIG.mkdir(parents=True, exist_ok=True)

D = json.load(open(RES / "results.json", encoding="utf-8"))
R = D["results"]

ORDER = ["avl", "rb", "splay", "rand:0.1", "cond:1.5", "hybrid:1.5:0.05"]
LABEL = {"avl": "AVL", "rb": "Đỏ-đen (LLRB)", "splay": "Splay chuẩn",
         "rand:0.1": "RandSplay p=0.1", "cond:1.5": "CondSplay c=1.5 (đề xuất)",
         "hybrid:1.5:0.05": "HybridSplay c=1.5, p=0.05 (đề xuất)"}
COLOR = {"avl": "#9aa0a6", "rb": "#5f6368", "splay": "#e8710a", "rand:0.1": "#f6c26b",
         "cond:1.5": "#7baaf7", "hybrid:1.5:0.05": "#1a56db"}
STYLE = {"avl": "--", "rb": ":", "splay": "-", "rand:0.1": "-", "cond:1.5": "-", "hybrid:1.5:0.05": "-"}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 130})


def sel(exp, **kw):
    return [r for r in R if r["exp"] == exp and all(r.get(k) == v for k, v in kw.items())]


def crossover(spec_a, spec_b, metric="cmp"):
    """alpha nhỏ nhất mà spec_a < spec_b (nội suy tuyến tính)."""
    a = sorted(sel("E1", spec=spec_a), key=lambda r: r["alpha"])
    b = {r["alpha"]: r[metric] for r in sel("E1", spec=spec_b)}
    prev = None
    for r in a:
        diff = r[metric] - b[r["alpha"]]
        if prev and prev[1] >= 0 > diff:
            x0, d0 = prev
            return x0 + (r["alpha"] - x0) * d0 / (d0 - diff)
        prev = (r["alpha"], diff)
    return None


def fig_alpha(metric, ylabel, fname, title):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for s in ORDER:
        rows = sorted(sel("E1", spec=s), key=lambda r: r["alpha"])
        xs = [r["alpha"] for r in rows]
        ys = [r[metric] for r in rows]
        es = [r[metric + "_sd"] for r in rows]
        ax.errorbar(xs, ys, yerr=es, label=LABEL[s], color=COLOR[s], ls=STYLE[s],
                    lw=2.4 if s.startswith("hybrid") else 1.6, marker="o", ms=3, capsize=2)
    if metric == "cmp":
        rows = sorted(sel("E1", spec="avl"), key=lambda r: r["alpha"])
        ax.plot([r["alpha"] for r in rows], [r["entropy"] for r in rows], color="k", lw=1,
                ls="-.", label="Entropy H (cận dưới)")
        x = crossover("splay", "avl")
        if x:
            ax.axvline(x, color="#e8710a", lw=1, alpha=.6)
            ax.annotate(f"Splay < AVL khi α > {x:.2f}", (x, ax.get_ylim()[1] * 0.95),
                        xytext=(6, 0), textcoords="offset points", color="#e8710a")
    ax.axvspan(0.64, 0.83, color="#34a853", alpha=0.08)
    ax.text(0.735, ax.get_ylim()[1], "web thật\n(Breslau 1999)", ha="center", va="top",
            fontsize=8, color="#188038")
    ax.set_xlabel("Độ lệch Zipf α")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


def fig_tradeoff():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, a in zip(axes, [0.8, 1.2]):
        rows = sel("E3", alpha=a)
        fam = {"splay": ("Splay", "#e8710a", "s"), "cond": ("CondSplay(c)", "#7baaf7", "o"),
               "rand": ("RandSplay(p)", "#f6c26b", "^"), "hybrid": ("HybridSplay(c,p)", "#1a56db", "D")}
        for key, (lab, col, mk) in fam.items():
            rs = [r for r in rows if r["spec"].split(":")[0] == key]
            ax.scatter([r["rot"] for r in rs], [r["cmp"] for r in rs], c=col, marker=mk, label=lab,
                       s=40, edgecolors="k", linewidths=.4, zorder=3)
            for r in rs:
                ax.annotate(r["spec"].split(":", 1)[-1] if key != "splay" else "",
                            (r["rot"], r["cmp"]), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
        avl = [r for r in sel("E1", spec="avl") if r["alpha"] == a][0]
        ax.axhline(avl["cmp"], color="#9aa0a6", ls="--", lw=1)
        ax.text(ax.get_xlim()[1] * .98, avl["cmp"], "AVL", ha="right", va="bottom", color="#5f6368", fontsize=8)
        ax.set_xlabel("Số phép quay / truy cập (thấp hơn tốt hơn)")
        ax.set_ylabel("Số phép so sánh / truy cập")
        ax.set_title(f"Zipf α = {a}")
    axes[0].legend(fontsize=8)
    fig.suptitle("E3: Đánh đổi so sánh – phép quay (góc dưới-trái là tốt nhất)")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_tradeoff.png")
    plt.close(fig)


def fig_workloads():
    wls = ["Đều (uniform)", "Zipf 0.8", "Web proxy mô phỏng", "Xu hướng thay đổi", "Quét tuần tự"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    w = 0.13
    for ax, metric, yl in [(axes[0], "cmp", "So sánh / truy cập"), (axes[1], "ns", "Thời gian / truy cập (ns, CPython)")]:
        for i, s in enumerate(ORDER):
            vals = []
            for wl in wls:
                rr = [r for r in sel("E2", spec=s) if r["wl"] == wl]
                vals.append(rr[0][metric] if rr else 0)
            ax.bar([j + (i - 2.5) * w for j in range(len(wls))], vals, w, label=LABEL[s], color=COLOR[s])
        ax.set_xticks(range(len(wls)))
        ax.set_xticklabels(wls, rotation=15, fontsize=8)
        ax.set_ylabel(yl)
    axes[0].legend(fontsize=7)
    fig.suptitle("E2: So sánh theo kịch bản tải")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_workloads.png")
    plt.close(fig)


def fig_scaling():
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for s in ORDER:
        rows = sorted(sel("E4", spec=s), key=lambda r: r["n"])
        ax.plot([r["n"] for r in rows], [r["cmp"] for r in rows], marker="o", label=LABEL[s],
                color=COLOR[s], ls=STYLE[s])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Số khóa n (thang log)")
    ax.set_ylabel("So sánh / truy cập")
    ax.set_title("E4: Mở rộng theo n (Zipf α = 0.8)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_scaling.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_alpha("cmp", "Số phép so sánh / truy cập", "fig1_alpha_cmp.png",
              "E1: Số phép so sánh theo độ lệch truy cập (n = 10.000)")
    fig_alpha("rot", "Số phép quay / truy cập", "fig1b_alpha_rot.png",
              "E1: Số phép quay theo độ lệch truy cập")
    fig_alpha("ns", "Thời gian / truy cập (ns, CPython)", "fig2_alpha_time.png",
              "E1: Thời gian thực thi theo độ lệch truy cập")
    fig_tradeoff()
    fig_workloads()
    fig_scaling()
    summary = {"meta": D["meta"], "results": R,
               "crossover_cmp": {s: crossover(s, "avl") for s in ["splay", "rand:0.1", "cond:1.5", "hybrid:1.5:0.05"]},
               "crossover_ns": {s: crossover(s, "avl", "ns") for s in ["splay", "rand:0.1", "cond:1.5", "hybrid:1.5:0.05"]}}
    json.dump(summary, open(RES / "summary.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("crossover cmp:", summary["crossover_cmp"])
    print("crossover ns :", summary["crossover_ns"])
    print("Đã lưu biểu đồ vào", FIG)
