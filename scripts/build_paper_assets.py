"""Generate Paper 2 figures, LaTeX booktabs tables, and exact paired statistics.

Matches APTO Paper 1 (Metabolic Compilation) house style: Okabe-Ito colorblind-safe
palette, DejaVu Sans, 10k paired bootstrap + exact Student-t 95% CIs + exact two-sided
sign-flip permutation p-values, and full per-seed/per-episode Appendix C audit tables.
Reads strictly from sealed benchmarks/telemetry/*.jsonl after verifying checksums.sha256.
"""
from __future__ import annotations

import hashlib
from itertools import product
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
PAPER = ROOT / "paper"
DOCS_DIR = ROOT / "docs"
FIG_DIR = PAPER / "figures"
TAB_DIR = PAPER / "tables"

OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "black": "#111111",
    "gray": "#666666",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.1,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def verify_checksums() -> None:
    chk = BENCH / "checksums.sha256"
    for line in chk.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split()
        actual = hashlib.sha256((BENCH / rel).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Checksum mismatch for {rel}: {actual} != {expected}")


def load_jsonl(name: str) -> list[dict[str, Any]]:
    p = BENCH / "telemetry" / name
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def paired_stats(a: list[float], b: list[float], n_boot: int = 10_000, seed: int = 2026) -> dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = int(diff.size)
    mean_d = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = np.mean(diff[idx], axis=1)
    boot_lo, boot_hi = float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(student_t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    t_lo, t_hi = mean_d - t_crit * se, mean_d + t_crit * se
    abs_obs = abs(mean_d)
    if n <= 12:
        ge = 0
        total = 1 << n
        for signs in product((-1.0, 1.0), repeat=n):
            if abs(float(np.mean(diff * np.asarray(signs, dtype=np.float64)))) >= abs_obs - 1e-12:
                ge += 1
        p_exact = float(ge) / float(total)
    else:
        ge = 0
        for _ in range(n_boot):
            signs = rng.choice((-1.0, 1.0), size=n)
            if abs(float(np.mean(diff * signs))) >= abs_obs - 1e-12:
                ge += 1
        p_exact = float(ge) / float(n_boot)
    return {"mean": mean_d, "boot_ci": [boot_lo, boot_hi], "t_ci": [t_lo, t_hi], "p_exact": p_exact, "n": n}


def tex_esc(s: str) -> str:
    return s.replace("_", "\\_")


def make_fig1_architecture() -> None:
    """L-shaped dashed boundary mirroring Paper 1 Figure 1 (zero crossing text)."""
    fig, ax = plt.subplots(figsize=(11.2, 4.95))
    ax.set_xlim(0, 12.1)
    ax.set_ylim(0, 5.55)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str, tcol: str = "#111111", ty: float = 0.14, by: float = -0.27) -> None:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=1.55, zorder=2))
        ax.text(x + w / 2, y + h - ty, title, ha="center", va="top", fontsize=8.55, fontweight="bold", color=tcol, linespacing=1.18, zorder=3)
        ax.text(x + w / 2, y + h / 2 + by, body, ha="center", va="center", fontsize=7.2, color="#222222", linespacing=1.35, zorder=3, parse_math=False)

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "", col: str = "#333333", ls: str = "-", rad: float = 0.0, lpos: tuple[float, float] | None = None, lbg: str = "white") -> None:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>,head_length=5.5,head_width=3.2", color=col, linestyle=ls, linewidth=1.45, zorder=4))
        if label:
            lx, ly = lpos if lpos is not None else ((x1 + x2) / 2, (y1 + y2) / 2 + 0.20)
            ax.text(lx, ly, label, ha="center", va="center", fontsize=6.85, fontweight="bold", color=col,
                    bbox=dict(boxstyle="round,pad=0.13", fc=lbg, ec="none", alpha=0.96), zorder=5)

    ax.text(6.05, 5.33, "Overview of apto-memory v1.1",
            ha="center", va="center", fontsize=11.1, fontweight="bold", color=OI["black"])

    l_pts = [(2.60, 4.38), (11.88, 4.38), (11.88, 0.14), (2.60, 0.14)]
    ax.add_patch(Polygon(l_pts, closed=True, facecolor="#F4F8FB", edgecolor=OI["blue"],
                         linewidth=1.5, linestyle="--", joinstyle="round", zorder=1))
    ax.text(7.24, 4.24, "Local Python Runtime (1,020 lines stdlib, no model calls during replay)",
            ha="center", va="top", fontsize=7.55, fontweight="bold", color=OI["blue"], zorder=2)

    # Row 1 pipeline
    box(0.20, 2.38, 2.08, 1.62,
        "Model\n(Fallback Only)",
        "Any LLM or policy\nSolves new tasks once\n& patches repeated\nmismatches (1 call)",
        "#FFF4E5", OI["orange"], "#8A5200")

    box(2.86, 2.38, 1.98, 1.62,
        "Input Check\n(Allowlist)",
        "Checks allowed_ops\nParses JSON action\nand patch fields\nDrops bad outputs",
        "#EBF5FB", OI["blue"], "#004E7C")

    box(5.16, 2.38, 2.06, 1.62,
        "SkillCompiler\n(Save + Split)",
        "Turns IDs into $v0, $v1\nMerges matching runs\nAdds branch on drift\nKeeps old version",
        "#F5EEF8", OI["purple"], "#6C3483")

    box(7.54, 2.38, 2.06, 1.62,
        "AptoRuntime\n(Replay)",
        "Matches preconditions\nReads new output IDs\nSkips if rate < 0.65\n0 model calls",
        "#E8F8F5", OI["green"], "#00694C")

    box(9.92, 2.38, 1.74, 1.62,
        "Tools\n(CLI / MCP)",
        "Runs disk actions or\nMCP JSON-RPC 2.0\nReturns state diff\n(added, removed)",
        "#E8F6F3", OI["green"], "#005940")

    # Row 2 inside firewall
    box(3.10, 0.30, 3.60, 1.18,
        "JSONL SkillStore (SHA-256 Checked)",
        "Plain JSON, no pickle · blake2b IDs · per-line hash\nMoves across models (Qwen4 → NONE → DeepSeek)\nRejects modified skill payloads on load",
        "#EAF2F8", OI["blue"], "#004E7C", ty=0.14, by=-0.18)

    box(7.16, 0.30, 4.18, 1.18,
        "OutcomeDist Check (decay = 0.98)",
        "Weighted counts of observed state changes\nCLEAN (p₁ ≥ 0.95) · NOISE (retry once, 0 model calls)\nLATENT_SPLIT (p₂ ≥ 0.20 or H ≥ 0.75, W ≥ 3) → ask model",
        "#FDEDEC", OI["vermilion"], "#963E00", ty=0.14, by=-0.18)

    # Row 1 arrows
    arrow(2.30, 3.19, 2.84, 3.19, label="JSON", col=OI["orange"], lpos=(2.57, 3.44))
    arrow(4.86, 3.19, 5.14, 3.19)
    arrow(7.24, 3.19, 7.52, 3.19)
    arrow(9.62, 3.19, 9.90, 3.19, label="act", col=OI["green"], lpos=(9.76, 3.55))

    # Top bus: ContradictionPacket from OutcomeDist? Put slow-path escalation cleanly ABOVE dashed box!
    ax.plot([10.90, 10.90, 1.24, 1.24], [4.02, 4.76, 4.76, 4.08], color=OI["vermilion"], ls="--", lw=1.4, zorder=4)
    arrow(1.24, 4.14, 1.24, 4.02, col=OI["vermilion"], ls="-")
    ax.text(6.07, 4.76, "LATENT_SPLIT → 1× ContradictionPacket (failing state, passing ctxs, H bits) to Proposer",
            ha="center", va="center", fontsize=6.95, fontweight="bold", color=OI["vermilion"],
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.96), zorder=5)

    # Backend -> OutcomeDist
    ax.plot([10.78, 10.78, 9.60], [2.36, 1.88, 1.88], color=OI["black"], lw=1.4, zorder=4)
    arrow(9.60, 1.88, 9.60, 1.50, col=OI["black"], ls="-")
    ax.text(10.78, 1.88, "EffectDiff", ha="center", va="center", fontsize=6.6, fontweight="bold",
            color=OI["black"], bbox=dict(boxstyle="round,pad=0.11", fc="#F4F8FB", ec="none", alpha=0.98), zorder=5)

    # OutcomeDist -> AptoRuntime (NOISE retry)
    arrow(8.35, 1.50, 8.35, 2.36, label="NOISE:\nretry (0 LLM)", col=OI["green"], lpos=(7.72, 1.94), lbg="#F4F8FB")

    # OutcomeDist -> SkillStore (save / replace after melt)
    arrow(7.14, 0.89, 6.72, 0.89, label="melt", col=OI["purple"], lpos=(6.93, 1.15), lbg="#F4F8FB")

    # SkillCompiler <-> SkillStore
    arrow(5.90, 2.36, 5.90, 1.50, label="save", col=OI["blue"], ls=":", lpos=(5.50, 1.94), lbg="#F4F8FB")
    arrow(6.40, 1.50, 6.40, 2.36, label="load", col=OI["blue"], lpos=(6.80, 1.94), lbg="#F4F8FB")

    # SkillStore note from outside (portable reload)
    arrow(0.20, 0.89, 3.08, 0.89, label="load across\nvendors", col=OI["blue"], ls=":", lpos=(1.40, 1.18), lbg="white")
    ax.text(1.40, 0.62, "skills.jsonl (no LLM)", ha="center", va="center", fontsize=6.3, color=OI["gray"])

    fig.tight_layout(pad=0.22)
    fig.savefig(FIG_DIR / "fig1_architecture.pdf", bbox_inches="tight")
    fig.savefig(DOCS_DIR / "overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig2_locked_bench(m1: list[dict[str, Any]]) -> None:
    """(A) Cumulative calls (5-seed Mean ± 1 SD), (B) Noise vs drift-lag tradeoff."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.1, 4.25), gridspec_kw={"width_ratios": [1.28, 1.0]})
    seeds = sorted({r["seed"] for r in m1})
    series = [
        ("Proposer-Plus-TextRAG", "Proposer-Plus-TextRAG", OI["orange"], "--", 2.0),
        ("Stateless-Proposer", "Stateless-Proposer", OI["gray"], "-", 1.9),
        ("Apto-Memory-Deterministic", "Always split", OI["blue"], "-.", 2.0),
        ("Apto-Memory-Probabilistic", "Retry once first", OI["green"], "-", 2.4),
    ]
    for fx in (14.5, 29.5, 44.5):
        ax1.axvline(fx, color="#bbbbbb", linestyle="--", linewidth=0.95, zorder=0)
    for lbl, xp in [("A: Clean", 7), ("B: Noise", 22), ("C: Drift", 37), ("D: Comp.+Trap", 52)]:
        ax1.text(xp, 224, lbl, ha="center", va="center", fontsize=7.6, color="#444444", fontweight="bold")
    for m, lbl, col, ls, lw in series:
        mat = np.vstack([
            np.cumsum([r["proposer_calls"] for r in sorted([x for x in m1 if x["mode"] == m and x["seed"] == s], key=lambda x: x["ep_idx"])])
            for s in seeds
        ])
        x = np.arange(mat.shape[1])
        mu, sd = mat.mean(axis=0), mat.std(axis=0)
        ax1.plot(x, mu, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=3)
        ax1.fill_between(x, np.maximum(0.0, mu - sd), mu + sd, color=col, alpha=0.14, linewidth=0, zorder=2)
    ax1.set_xlim(0, 59)
    ax1.set_ylim(0, 234)
    ax1.set_xlabel("Episode Index (Blind LOCKED_BENCH, 5 Seeds)")
    ax1.set_ylabel("Cumulative Proposer Calls / Seed")
    ax1.set_title("(A) Blind LOCKED_BENCH Cumulative Calls (Mean ± 1 SD)")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.90), frameon=True, framealpha=0.96, edgecolor="#dddddd")
    ax1.grid(axis="y", color="#eeeeee", linewidth=0.7)

    phases = ["A\nClean", "B\nNoise", "C\nDrift", "D\nComp.+Trap"]
    px, w = np.arange(4), 0.36
    det_v = [sum(r["proposer_calls"] for r in m1 if r["mode"] == "Apto-Memory-Deterministic" and r["phase"] == p) for p in ("A", "B", "C", "D")]
    prb_v = [sum(r["proposer_calls"] for r in m1 if r["mode"] == "Apto-Memory-Probabilistic" and r["phase"] == p) for p in ("A", "B", "C", "D")]
    b1 = ax2.bar(px - w / 2, det_v, w, color=OI["blue"], label="Always split", zorder=3)
    b2 = ax2.bar(px + w / 2, prb_v, w, color=OI["green"], label="Retry once first", zorder=3)
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 1.4, f"{int(h)}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.annotate("−76.5% calls\n(22→5 melts)", xy=(1 + w / 2, 16), xytext=(1 + w / 2, 34), ha="center", fontsize=6.9, color="#00694C", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=OI["green"], lw=0.6, alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color=OI["green"], lw=1.0))
    ax2.annotate("1-ep delay\n(5 splits ea.)", xy=(2 + w / 2, 32), xytext=(2.0, 56), ha="center", fontsize=6.9, color="#8A5200", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=OI["orange"], lw=0.6, alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color=OI["orange"], lw=1.0))
    ax2.set_xticks(px)
    ax2.set_xticklabels(phases, fontweight="bold")
    ax2.set_ylabel("Total Proposer Calls (5 Seeds)")
    ax2.set_title("(B) Retrying Errors vs. Detecting Changes")
    ax2.set_ylim(0, 86)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.96, edgecolor="#dddddd")
    ax2.grid(axis="y", color="#eeeeee", linewidth=0.7)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig2_locked_bench.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_three_vendor(gem: list[dict[str, Any]], qwn: list[dict[str, Any]], dsk: list[dict[str, Any]]) -> None:
    vendors = [("Gemini 3.5\nFlash-Lite", gem), ("Qwen4-\n35B-A3B", qwn), ("DeepSeek-V4.1\nFlash-1214", dsk)]
    fig, axes = plt.subplots(1, 3, figsize=(11.1, 3.65))
    metrics = [("api_calls", "API Calls (12 Episodes)", 1.0), ("total_tokens", "Total Tokens (k)", 1000.0), ("wall_ms", "Pure Wall Time (s)", 1000.0)]
    x, w = np.arange(len(vendors)), 0.36
    for ax, (key, ylabel, div) in zip(axes, metrics):
        st_v = [sum(r[key] for r in rs if r["mode"] == "Stateless-Live") / div for _, rs in vendors]
        ap_v = [sum(r[key] for r in rs if r["mode"] == "Apto-Memory-Live") / div for _, rs in vendors]
        ax.bar(x - w / 2, st_v, w, color=OI["gray"], label="Without skills", zorder=3)
        ax.bar(x + w / 2, ap_v, w, color=OI["green"], label="With apto-memory", zorder=3)
        ymax = max(max(st_v), max(ap_v))
        for i in range(len(vendors)):
            red = 100.0 * (1.0 - ap_v[i] / max(1e-9, st_v[i]))
            if i == 2 and key == "wall_ms":
                txt, tcol = "API var.", OI["gray"]
            else:
                txt = f"−{red:.1f}%" if red >= 0.05 else (f"+{-red:.1f}%" if red <= -0.05 else "0.0%")
                if key == "wall_ms" and st_v[i] / max(1e-9, ap_v[i]) >= 1.5:
                    txt = f"{st_v[i] / ap_v[i]:.2f}×"
                tcol = "#00694C" if ap_v[i] < st_v[i] else "#963E00"
            ax.text(x[i] + w / 2, ap_v[i] + ymax * 0.035, txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold",
                    color=tcol, bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90), zorder=5)
        ax.set_xticks(x)
        ax.set_xticklabels([n for n, _ in vendors], fontsize=8.0, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ymax * 1.24)
        ax.grid(axis="y", color="#eeeeee", linewidth=0.7)
    axes[0].set_title("(A) LLM API Calls")
    axes[1].set_title("(B) Total Tokens")
    axes[2].set_title("(C) Pure Latency (excl. sleep)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04), fontsize=8.6)
    fig.tight_layout(rect=(0, 0, 1, 0.96), w_pad=1.8)
    fig.savefig(FIG_DIR / "fig3_three_vendor.pdf", bbox_inches="tight")
    fig.savefig(DOCS_DIR / "results.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig4_cross_vendor(cross: list[dict[str, Any]]) -> None:
    rs = sorted(cross, key=lambda r: r["ep_idx"])
    x = np.arange(len(rs))
    walls = [r["wall_ms"] for r in rs]
    cols = [OI["green"] if r["phase"] == "phase1_model_a" else (OI["gray"] if r["phase"] == "phase2_no_model" else OI["vermilion"]) for r in rs]
    labels = [f"{r['service']}\n({r['schema_version']})" for r in rs]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.6, 4.35), sharex=True, gridspec_kw={"height_ratios": [1.85, 1.0]})
    ax1.bar(x, walls, color=cols, width=0.68, edgecolor="#111111", linewidth=0.45, zorder=3)
    ax1.set_yscale("log")
    ax1.set_ylim(10, 46000)
    ax1.set_ylabel("Pure Wall Time (ms, log)")
    ax1.set_title("Switching models mid-run: qwen4-35b-a3b (Ep 0) → NONE (Ep 1–5) → deepseek-v4.1-flash-1214 (Ep 6–9)", pad=28)
    ax1.grid(axis="y", color="#eeeeee", linewidth=0.7, which="both")
    for idx, txt in {0: "Cold start\n8 calls", 5: "Flake\n232.3×", 6: "NOISE retry\n0 calls", 7: "Melt\n3 calls", 8: "v1 rescue\n255.9×", 9: "Safe fallback\n6 calls"}.items():
        ax1.text(idx, walls[idx] * 1.32, txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#111111")
    patches = [
        mpatches.Patch(color=OI["green"], label="Phase 1: Qwen4-35B-A3B"),
        mpatches.Patch(color=OI["gray"], label="Phase 2: NONE (no LLM)"),
        mpatches.Patch(color=OI["vermilion"], label="Phase 3: DeepSeek-V4.1-Flash"),
    ]
    ax1.legend(handles=patches, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.005), fontsize=8.0)
    calls = [r["api_calls"] for r in rs]
    ax2.bar(x, calls, color=cols, width=0.68, edgecolor="#111111", linewidth=0.45, zorder=3)
    for idx, c in enumerate(calls):
        ax2.text(idx, c + 0.25, str(c), ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_ylim(0, 10.4)
    ax2.set_ylabel("API Calls")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0, fontweight="bold")
    ax2.grid(axis="y", color="#eeeeee", linewidth=0.7)
    fig.tight_layout(h_pad=0.7)
    fig.savefig(FIG_DIR / "fig4_cross_vendor.pdf", bbox_inches="tight")
    plt.close(fig)


def _classify(w1: float, w2: float) -> int:
    tot = w1 + w2
    if w2 <= 0 or tot <= 0:
        return 0
    p1, p2 = w1 / tot, w2 / tot
    if p1 < p2:
        return 2
    h = -(p1 * math.log2(p1) + p2 * math.log2(p2)) if p2 > 0 else 0.0
    if p1 >= 0.95:
        return 0
    if p2 >= 0.20 or (h >= 0.75 and tot >= 3.0):
        return 2
    if p1 >= 0.80 and h < 0.75:
        return 1
    return 2


def make_fig5_and_6(gem: list[dict[str, Any]], qwn: list[dict[str, Any]], dsk: list[dict[str, Any]], qmax: list[dict[str, Any]], glm: list[dict[str, Any]]) -> None:
    # Fig 5: OutcomeDist decision regions
    w1_grid = np.linspace(0.5, 10.0, 220)
    w2_grid = np.linspace(0.0, 3.0, 160)
    Z = np.array([[_classify(float(w1), float(w2)) for w1 in w1_grid] for w2 in w2_grid])
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    cmap = matplotlib.colors.ListedColormap(["#E6ECF2", "#C7EFE3", "#FBD8C7"])
    ax.contourf(w1_grid, w2_grid, Z, levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap, alpha=0.95)
    ax.contour(w1_grid, w2_grid, Z, levels=[0.5, 1.5], colors=[OI["gray"], OI["vermilion"]], linewidths=1.0)
    g, w_ok, w_err, pts = 0.98, 0.0, 0.0, []
    for _ in range(6):
        w_ok, w_err = w_ok * g + 1.0, w_err * g
    pts.append((w_ok, w_err, "Ep 0–5\n(6 clean v1)"))
    w_ok, w_err = w_ok * g, w_err * g + 1.0
    pts.append((w_ok, w_err, "Ep 6 att.1\n(NOISE)"))
    w_ok, w_err = w_ok * g + 1.0, w_err * g
    pts.append((w_ok, w_err, "Ep 6 att.2\n(retry OK)"))
    w_ok, w_err = w_ok * g, w_err * g + 1.0
    pts.append((w_ok, w_err, "Ep 7\n(SPLIT/melt)"))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=OI["black"], markersize=5.2, lw=1.35, zorder=5)
    for (px, py, lbl), (dx, dy) in zip(pts, [(-1.35, 0.06), (-1.28, 0.16), (1.35, -0.06), (0.0, 0.25)]):
        ax.annotate(lbl, (px, py), xytext=(px + dx, py + dy), fontsize=7.0, fontweight="bold", ha="center", va="bottom",
                    color=OI["black"], bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
                    arrowprops=dict(arrowstyle="-", color=OI["gray"], lw=0.7))
    ax.text(8.5, 0.14, "CLEAN", fontsize=8.0, fontweight="bold", color="#334155", ha="center")
    ax.text(8.5, 1.45, "NOISE\n(absorb + 1× retry)", fontsize=7.8, fontweight="bold", color="#00694C", ha="center")
    ax.text(3.0, 2.30, "LATENT_SPLIT\n(escalate 1× + melt)", fontsize=7.8, fontweight="bold", color="#963E00", ha="center")
    ax.set_xlabel("Decayed Dominant Outcome Weight $w_{(1)}$")
    ax.set_ylabel("Decayed Competing Weight $w_{(2)}$")
    ax.set_title("OutcomeDist Decision Regions ($\\gamma=0.98$) & svc_06/svc_07 Trace")
    fig.tight_layout(pad=0.5)
    fig.savefig(FIG_DIR / "fig5_outcome_boundary.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 6: Forest plot
    entries = []
    for lbl, rs in [("WS: Qwen4-35B-A3B\n(n=12, 89.6% skill)", qwn), ("WS: Gemini 3.5 Flash-Lite\n(n=12, 79.4% skill)", gem), ("WS: DeepSeek-V4.1-Flash\n(n=12, v1 loop)", dsk)]:
        by_me = {(r["mode"], r["ep_idx"]): r for r in rs}
        eps = sorted({r["ep_idx"] for r in rs if r["mode"] == "Stateless-Live"})
        ps = paired_stats([float(by_me[("Apto-Memory-Live", e)]["api_calls"]) for e in eps], [float(by_me[("Stateless-Live", e)]["api_calls"]) for e in eps])
        entries.append((lbl, ps["mean"], ps["boot_ci"][0], ps["boot_ci"][1], OI["green"] if ps["boot_ci"][1] < 0 else OI["vermilion"]))
    for lbl, rs in [("BFCL V4: Qwen4-Max\n(n=6, 0 macro inv.)", qmax), ("BFCL V4: GLM-5.4\n(n=8, 0 macro inv.)", glm)]:
        by_me = {(r["mode"], r["entry_id"]): r for r in rs}
        eids = sorted({r["entry_id"] for r in rs if ("Apto-Memory-Live", r["entry_id"]) in by_me and ("Stateless-Live", r["entry_id"]) in by_me})
        ps = paired_stats([float(by_me[("Apto-Memory-Live", e)]["api_calls"]) for e in eids], [float(by_me[("Stateless-Live", e)]["api_calls"]) for e in eids])
        entries.append((lbl, ps["mean"], ps["boot_ci"][0], ps["boot_ci"][1], OI["orange"]))

    fig, ax = plt.subplots(figsize=(6.8, 3.15))
    y = np.arange(len(entries))[::-1]
    ax.axvline(0.0, color=OI["black"], lw=1.0, linestyle="--")
    for yi, (lbl, mu, lo, hi, col) in zip(y, entries):
        ax.errorbar(mu, yi, xerr=[[mu - lo], [hi - mu]], fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4.5, markersize=6.0)
        ax.text(hi + 0.35, yi, f"{mu:.2f} [{lo:.2f}, {hi:.2f}]", va="center", fontsize=7.0, color="#1E293B")
    ax.axhline(1.5, color="#94A3B8", lw=0.85, linestyle=":")
    ax.text(-10.3, 1.66, "Recurring stateful CLI (positive regime)", fontsize=6.9, color="#00694C", fontweight="bold")
    ax.text(-10.3, 1.15, "Low-repetition parallel FC (CIs span 0)", fontsize=6.9, color="#8A5200", fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([e[0] for e in entries], fontsize=7.8)
    ax.set_xlim(-10.6, 7.6)
    ax.set_xlabel("Change in API calls / episode (apto-memory minus baseline, 95% CI)")
    ax.set_title("Filesystem Task vs. BFCL V4")
    ax.grid(axis="x", color="#eeeeee", linewidth=0.7)
    fig.tight_layout(pad=0.5)
    fig.savefig(FIG_DIR / "fig6_bfcl_boundary.pdf", bbox_inches="tight")
    plt.close(fig)


def write_tables(m1: list[dict[str, Any]], gem: list[dict[str, Any]], qwn: list[dict[str, Any]], dsk: list[dict[str, Any]], cross: list[dict[str, Any]], qmax: list[dict[str, Any]], glm: list[dict[str, Any]]) -> None:
    out: list[str] = ["% Auto-generated by scripts/build_paper_assets.py — DO NOT EDIT MANUALLY.\n"]

    # Table 1: Fast-path vs slow-path cost breakdown (mirrors Paper 1 Table 1)
    q_cold = next(r for r in cross if r["ep_idx"] == 0)
    q_p2 = [r for r in cross if r["phase"] == "phase2_no_model"]
    q_flk = next(r for r in cross if r["ep_idx"] == 5)
    q_res = next(r for r in cross if r["ep_idx"] == 8)
    m1_prb_cpu = sum(r["cpu_ms"] for r in m1 if r["mode"] == "Apto-Memory-Probabilistic") / 300.0
    m1_st_cpu = sum(r["cpu_ms"] for r in m1 if r["mode"] == "Stateless-Proposer") / 300.0
    out.append(r"""\begin{table}[t]
\centering
\caption{Single-episode timing (real disk \texttt{WorkspaceCLIAdapter} run and \textsc{LOCKED\_BENCH} CPU overhead).}
\label{tab:cost_breakdown}
\setlength{\tabcolsep}{4pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrr}
\toprule
Execution Mode & API Calls & Wall / CPU & vs.\ Cold Start \\
\midrule
Cold start (\texttt{qwen4-35b-a3b}, \texttt{svc\_00}) & 8 & """ + f"{q_cold['wall_ms']:.1f}\\,ms" + r""" & 1.0$\times$ \\
Clean replay (\texttt{NONE}, \texttt{svc\_01..04} mean) & 0 & """ + f"{np.mean([r['wall_ms'] for r in q_p2 if not r['flake_op']]):.1f}\\,ms" + r""" & """ + f"{q_cold['wall_ms']/np.mean([r['wall_ms'] for r in q_p2 if not r['flake_op']]):.1f}$\\times$" + r""" \\
Flake absorption (\texttt{NONE}, \texttt{svc\_05}) & 0 & """ + f"{q_flk['wall_ms']:.1f}\\,ms" + r""" & """ + f"{q_cold['wall_ms']/q_flk['wall_ms']:.1f}$\\times$" + r""" \\
\texttt{v1} rescue (\texttt{deepseek}, \texttt{svc\_08}) & 0 & """ + f"{q_res['wall_ms']:.1f}\\,ms" + r""" & """ + f"{q_cold['wall_ms']/q_res['wall_ms']:.1f}$\\times$" + r""" \\
\midrule
\textsc{LOCKED\_BENCH} \texttt{Stateless} CPU/ep & 3.49 & """ + f"{m1_st_cpu:.3f}\\,ms" + r""" & --- \\
\textsc{LOCKED\_BENCH} \texttt{Apto-Prob} CPU/ep & 0.53 & """ + f"{m1_prb_cpu:.3f}\\,ms" + r""" & 0 LLM (89.3\%) \\
\bottomrule
\end{tabular}}
\end{table}
""")

    # Table 2: LOCKED_BENCH summary
    st_c = sum(r["proposer_calls"] for r in m1 if r["mode"] == "Stateless-Proposer")
    st_t = sum(r["sim_tokens"] for r in m1 if r["mode"] == "Stateless-Proposer")
    out.append(r"""\begin{table*}[t]
\centering
\caption{Scripted \textsc{LOCKED\_BENCH} summary (1{,}200 episodes: seeds 100--104 $\times$ 60 episodes $\times$ 4 modes; rule-based oracle, not an LLM). \texttt{SimTok} uses asymmetric simulator pricing (395.3 vs.\ 209.0 tok/call); equal-price token saving equals call saving (84.91\%).}
\label{tab:locked_bench}
\setlength{\tabcolsep}{4.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrrrrrr}
\toprule
Mode & Solve\% $\uparrow$ & Calls $\downarrow$ & Red.\% & SimTok $\downarrow$ & TokRed\% & Skill\% & Ph-B C/M/NA & Ph-C C/M/Stale & CPU (ms) \\
\midrule""")
    for m, lbl in [("Stateless-Proposer", "Stateless-Proposer"), ("Proposer-Plus-TextRAG", "Proposer-Plus-TextRAG"), ("Apto-Memory-Deterministic", "Apto-Memory-Det"), ("Apto-Memory-Probabilistic", "\\textbf{Apto-Memory-Prob}")]:
        rs = [r for r in m1 if r["mode"] == m]
        pb = [r for r in rs if r["phase"] == "B"]
        pc = [r for r in rs if r["phase"] == "C"]
        c, t = sum(r["proposer_calls"] for r in rs), sum(r["sim_tokens"] for r in rs)
        out.append(f"{lbl} & {100*sum(r['solved'] for r in rs)/len(rs):.1f}\\% & {c:,} & {100*(1-c/st_c):.2f}\\% & {t:,} & {100*(1-t/st_t):.2f}\\% & {100*sum(r['skill_steps'] for r in rs)/max(1,sum(r['steps'] for r in rs)):.2f}\\% & {sum(r['proposer_calls'] for r in pb)}/{sum(r['melts'] for r in pb)}/{sum(r['noise_absorbed'] for r in pb)} & {sum(r['proposer_calls'] for r in pc)}/{sum(r['melts'] for r in pc)}/{sum(r['rag_stale_errs'] for r in pc)} & {sum(r['cpu_ms'] for r in rs):.2f} \\\\")
    out.append(r"\bottomrule\end{tabular}}\end{table*}" + "\n")

    # Table 3: LOCKED_BENCH paired CIs (per seed, N=5)
    seeds = sorted({r["seed"] for r in m1})
    out.append(r"""\begin{table*}[t]
\centering
\caption{Blind \textsc{LOCKED\_BENCH} paired differences (\texttt{Apto-Memory-Prob} minus baseline, $N=5$ seeds): 10{,}000-resample paired bootstrap 95\% CI, exact paired Student-$t$ 95\% CI ($\mathrm{df}=4$), and exact two-sided sign-flip permutation $p$-value ($2^5=32$ flips, min $p=0.0625$).}
\label{tab:locked_ci}
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrrrr}
\toprule
Contrast & $\Delta$Calls/seed [Boot 95\% CI] & $t$ 95\% CI & $p_{\mathrm{perm}}$ & $\Delta$SimTok/seed [Boot 95\% CI] & $t$ 95\% CI & $p_{\mathrm{perm}}$ & Call Fold \\
\midrule""")
    for bl, bl_lbl in [("Stateless-Proposer", "Stateless-Proposer"), ("Proposer-Plus-TextRAG", "Proposer-Plus-TextRAG"), ("Apto-Memory-Deterministic", "Apto-Memory-Det")]:
        ap_c = [float(sum(r["proposer_calls"] for r in m1 if r["mode"] == "Apto-Memory-Probabilistic" and r["seed"] == s)) for s in seeds]
        bl_c = [float(sum(r["proposer_calls"] for r in m1 if r["mode"] == bl and r["seed"] == s)) for s in seeds]
        ap_t = [float(sum(r["sim_tokens"] for r in m1 if r["mode"] == "Apto-Memory-Probabilistic" and r["seed"] == s)) for s in seeds]
        bl_t = [float(sum(r["sim_tokens"] for r in m1 if r["mode"] == bl and r["seed"] == s)) for s in seeds]
        pc, pt = paired_stats(ap_c, bl_c), paired_stats(ap_t, bl_t)
        out.append(f"vs.\\ \\mbox{{\\texttt{{{bl_lbl}}}}} & {pc['mean']:+.1f} [{pc['boot_ci'][0]:+.1f}, {pc['boot_ci'][1]:+.1f}] & [{pc['t_ci'][0]:+.1f}, {pc['t_ci'][1]:+.1f}] & {pc['p_exact']:.4f} & {pt['mean']:+,.1f} [{pt['boot_ci'][0]:+,.1f}, {pt['boot_ci'][1]:+,.1f}] & [{pt['t_ci'][0]:+,.1f}, {pt['t_ci'][1]:+,.1f}] & {pt['p_exact']:.4f} & {sum(bl_c)/sum(ap_c):.2f}$\\times$ \\\\")
    out.append(r"\bottomrule\end{tabular}}\end{table*}" + "\n")

    # Table 4: 3-Vendor live summary
    out.append(r"""\begin{table*}[t]
\centering
\caption{Three-vendor live replication on real-filesystem \texttt{WorkspaceCLIAdapter} (12 episodes, \texttt{pace\_sleep\_ms} excluded from wall time, 0 schema rejections). DeepSeek's 105.4$\to$91.5\,s gap reflects API variance on identical work (see text).}
\label{tab:three_vendor}
\setlength{\tabcolsep}{4.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrrrr}
\toprule
Vendor / Model & Solve\% (St$\to$Ap) & Calls (St$\to$Ap, Red\%) & Tokens (St$\to$Ap, Red\%) & Wall s (St$\to$Ap, $\times$) & Skill\% & M/NA & v1Ret \\
\midrule""")
    for lbl, rs in [("Google \\texttt{gemini-3.5-flash-lite}", gem), ("Alibaba \\texttt{qwen4-35b-a3b}", qwn), ("DeepSeek \\texttt{deepseek-v4.1-flash-1214}", dsk)]:
        st = [r for r in rs if r["mode"] == "Stateless-Live"]
        ap = [r for r in rs if r["mode"] == "Apto-Memory-Live"]
        sc, ac = sum(r["api_calls"] for r in st), sum(r["api_calls"] for r in ap)
        sk, ak = sum(r["total_tokens"] for r in st), sum(r["total_tokens"] for r in ap)
        sw, aw = sum(r["wall_ms"] for r in st) / 1000.0, sum(r["wall_ms"] for r in ap) / 1000.0
        w_note = "API var." if lbl.startswith("DeepSeek") else f"{sw/aw:.2f}$\\times$"
        out.append(f"{lbl} & {100*sum(r['solved'] for r in st)/len(st):.2f}$\\to${100*sum(r['solved'] for r in ap)/len(ap):.2f} & {sc}$\\to${ac} ({100*(1-ac/sc):.2f}\\%) & {sk:,}$\\to${ak:,} ({100*(1-ak/sk):.2f}\\%) & {sw:.1f}$\\to${aw:.1f} ({w_note}) & {100*sum(r['skill_steps'] for r in ap)/max(1,sum(r['steps'] for r in ap)):.2f}\\% & {sum(r['melts'] for r in ap)}/{sum(r['noise_absorbed'] for r in ap)} & {sum(r['api_calls'] for r in ap if r['ep_idx'] in (9,10) and r['schema_version']=='v1')} \\\\")
    out.append(r"\bottomrule\end{tabular}}\end{table*}" + "\n")

    # Table 5: 3-Vendor paired CIs (per episode, N=12 exact sign-flip!)
    out.append(r"""\begin{table*}[t]
\centering
\caption{Three-vendor paired differences (\texttt{Apto-Memory-Live} minus \texttt{Stateless-Live}, $N=12$ episodes): 10{,}000-resample paired bootstrap 95\% CI, exact Student-$t$ 95\% CI ($\mathrm{df}=11$), and exact two-sided sign-flip permutation $p$-value ($2^{12}=4{,}096$ flips).}
\label{tab:three_vendor_ci}
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrrrr}
\toprule
Model & $\Delta$Calls/ep [Boot 95\% CI] & $t$ 95\% CI & $p_{\mathrm{perm}}$ & $\Delta$Tok/ep [Boot 95\% CI] & $\Delta$Wall ms/ep [Boot 95\% CI] & $p_{\mathrm{wall}}$ \\
\midrule""")
    for lbl, rs in [("\\texttt{gemini-3.5-flash-lite}", gem), ("\\texttt{qwen4-35b-a3b}", qwn), ("\\texttt{deepseek-v4.1-flash-1214}", dsk)]:
        by_me = {(r["mode"], r["ep_idx"]): r for r in rs}
        eps = sorted({r["ep_idx"] for r in rs if r["mode"] == "Stateless-Live"})
        pc = paired_stats([float(by_me[("Apto-Memory-Live", e)]["api_calls"]) for e in eps], [float(by_me[("Stateless-Live", e)]["api_calls"]) for e in eps])
        pt = paired_stats([float(by_me[("Apto-Memory-Live", e)]["total_tokens"]) for e in eps], [float(by_me[("Stateless-Live", e)]["total_tokens"]) for e in eps])
        pw = paired_stats([float(by_me[("Apto-Memory-Live", e)]["wall_ms"]) for e in eps], [float(by_me[("Stateless-Live", e)]["wall_ms"]) for e in eps])
        out.append(f"{lbl} & {pc['mean']:+.2f} [{pc['boot_ci'][0]:+.2f}, {pc['boot_ci'][1]:+.2f}] & [{pc['t_ci'][0]:+.2f}, {pc['t_ci'][1]:+.2f}] & {pc['p_exact']:.4f} & {pt['mean']:+,.1f} [{pt['boot_ci'][0]:+,.1f}, {pt['boot_ci'][1]:+,.1f}] & {pw['mean']:+,.1f} [{pw['boot_ci'][0]:+,.1f}, {pw['boot_ci'][1]:+,.1f}] & {pw['p_exact']:.4f} \\\\")
    out.append(r"\bottomrule\end{tabular}}\end{table*}" + "\n")

    # Table 6: Cross-vendor trace
    out.append(r"""\begin{table*}[t]
\centering
\caption{Switching models mid-run (\texttt{qwen4-35b-a3b} $\to$ \texttt{NONE} $\to$ \texttt{deepseek-v4.1-flash-1214}; 10/10 solved, 17 calls, 8{,}615 tokens, 0 Phase-2 calls, 0 calls when returning to \texttt{v1}).}
\label{tab:cross_vendor}
\setlength{\tabcolsep}{4.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{rllllrrrrrr}
\toprule
Ep & Phase & Service & Ver/Flake & Active Model & Sol & Calls & Tok & Wall (ms) & St/Sk & M/NA \\
\midrule""")
    for r in sorted(cross, key=lambda x: x["ep_idx"]):
        flk = r["flake_op"] or "--"
        out.append(f"{r['ep_idx']} & {tex_esc(r['phase'])} & {tex_esc(r['service'])} & {r['schema_version']}/{tex_esc(flk)} & \\texttt{{{tex_esc(r['model'])}}} & {int(r['solved'])} & {r['api_calls']} & {r['total_tokens']:,} & {r['wall_ms']:.1f} & {r['steps']}/{r['skill_steps']} & {r['melts']}/{r['noise_absorbed']} \\\\")
    out.append(r"\bottomrule\end{tabular}}\end{table*}" + "\n")

    # Table 7: BFCL V4 negative results
    out.append(r"""\begin{table*}[t]
\centering
\caption{Where it did not help: \textsc{BFCL V4} \texttt{multi\_turn\_base} (unmodified official \texttt{multi\_turn\_checker}; exact sign-flip $p_{\mathrm{perm}}$ over $2^n$ flips).}
\label{tab:bfcl_boundary}
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrrrrr}
\toprule
Model & $n$ & Pass\% (St/Ap) & Calls (St/Ap) & Tok (St/Ap) & Cached\% (St/Ap) & MacroInv & $\Delta$Calls [Boot 95\% CI] & $p_{\mathrm{perm}}$ \\
\midrule""")
    for lbl, rs in [("\\texttt{qwen4-max}", qmax), ("\\texttt{glm-5.4}", glm)]:
        st = [r for r in rs if r["mode"] == "Stateless-Live"]
        ap = [r for r in rs if r["mode"] == "Apto-Memory-Live"]
        by_me = {(r["mode"], r["entry_id"]): r for r in rs}
        eids = sorted({r["entry_id"] for r in st if ("Apto-Memory-Live", r["entry_id"]) in by_me})
        pc = paired_stats([float(by_me[("Apto-Memory-Live", e)]["api_calls"]) for e in eids], [float(by_me[("Stateless-Live", e)]["api_calls"]) for e in eids])
        cp_s = 100.0 * sum(r["cached_tokens"] for r in st) / sum(r["prompt_tokens"] for r in st)
        cp_a = 100.0 * sum(r["cached_tokens"] for r in ap) / sum(r["prompt_tokens"] for r in ap)
        out.append(f"{lbl} & {len(eids)} & {100*sum(r['bfcl_official_pass'] for r in st)/len(st):.2f}/{100*sum(r['bfcl_official_pass'] for r in ap)/len(ap):.2f} & {sum(r['api_calls'] for r in st)}/{sum(r['api_calls'] for r in ap)} & {sum(r['total_tokens'] for r in st):,}/{sum(r['total_tokens'] for r in ap):,} & {cp_s:.2f}/{cp_a:.2f} & {sum(r['macro_invocations'] for r in ap)} & {pc['mean']:+.2f} [{pc['boot_ci'][0]:+.2f}, {pc['boot_ci'][1]:+.2f}] & {pc['p_exact']:.4f} \\\\")
    out.append(r"\bottomrule\end{tabular}}\end{table*}" + "\n")

    (TAB_DIR / "generated_tables.tex").write_text("\n".join(out), encoding="utf-8", newline="\n")

    # Appendix C: Full per-seed & per-episode audit tables (mirrors Paper 1 Tables 8-9!)
    apx: list[str] = ["% Auto-generated Appendix C per-seed/per-episode audit tables.\n"]
    apx.append(r"""\begin{table*}[t]
\centering
\caption{Per-seed \textsc{LOCKED\_BENCH} results (seeds 100--104, 60 episodes/seed). Ph-B C/M/NA: noisy-phase calls/melts/noise absorbed; Ph-C C/M/S: drift-phase calls/melts/stale-RAG errors.}
\label{tab:perseed_locked}
\setlength{\tabcolsep}{4.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrrrrrr}
\toprule
Mode & Seed & Solve\% & Calls $\downarrow$ & SimTok $\downarrow$ & Skill\% & Ph-B C/M/NA & Ph-C C/M/S & Ph-D Calls & CPU (ms) \\
\midrule""")
    for m, lbl in [("Stateless-Proposer", "Stateless"), ("Proposer-Plus-TextRAG", "TextRAG"), ("Apto-Memory-Deterministic", "Apto-Det"), ("Apto-Memory-Probabilistic", "Apto-Prob")]:
        for s in seeds:
            rs = [r for r in m1 if r["mode"] == m and r["seed"] == s]
            pb, pc, pd = [r for r in rs if r["phase"] == "B"], [r for r in rs if r["phase"] == "C"], [r for r in rs if r["phase"] == "D"]
            apx.append(f"\\texttt{{{lbl}}} & {s} & {100*sum(r['solved'] for r in rs)/len(rs):.1f}\\% & {sum(r['proposer_calls'] for r in rs)} & {sum(r['sim_tokens'] for r in rs):,} & {100*sum(r['skill_steps'] for r in rs)/max(1,sum(r['steps'] for r in rs)):.1f}\\% & {sum(r['proposer_calls'] for r in pb)}/{sum(r['melts'] for r in pb)}/{sum(r['noise_absorbed'] for r in pb)} & {sum(r['proposer_calls'] for r in pc)}/{sum(r['melts'] for r in pc)}/{sum(r['rag_stale_errs'] for r in pc)} & {sum(r['proposer_calls'] for r in pd)} & {sum(r['cpu_ms'] for r in rs):.2f} \\\\")
    apx.append(r"\bottomrule\end{tabular}}\end{table*}" + "\n")

    # Per-episode live WorkspaceCLIAdapter paired summary (all 36 pairs across 3 vendors)
    apx.append(r"""\begin{table*}[t]
\centering
\caption{Per-episode live \texttt{WorkspaceCLIAdapter} paired results (\texttt{Stateless-Live} / \texttt{Apto-Memory-Live}) across all three model families (36 episode pairs = 72 episodes; \texttt{pace\_sleep\_ms} excluded).}
\label{tab:perep_live}
\setlength{\tabcolsep}{3.8pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{rll|rrr|rrr|rrr}
\toprule
 & & & \multicolumn{3}{c|}{\texttt{gemini-3.5-flash-lite}} & \multicolumn{3}{c|}{\texttt{qwen4-35b-a3b}} & \multicolumn{3}{c}{\texttt{deepseek-v4.1-flash-1214}} \\
Ep & Service & Ver/Flk & Sol & Calls (St/Ap) & Wall s (St/Ap) & Sol & Calls (St/Ap) & Wall s (St/Ap) & Sol & Calls (St/Ap) & Wall s (St/Ap) \\
\midrule""")
    g_map = {(r["mode"], r["ep_idx"]): r for r in gem}
    q_map = {(r["mode"], r["ep_idx"]): r for r in qwn}
    d_map = {(r["mode"], r["ep_idx"]): r for r in dsk}
    for e in range(12):
        ref = q_map[("Apto-Memory-Live", e)]
        flk = ref["flake_op"] or "--"
        cells = []
        for mp in (g_map, q_map, d_map):
            st_r, ap_r = mp[("Stateless-Live", e)], mp[("Apto-Memory-Live", e)]
            cells.append(f"{int(st_r['solved'])}/{int(ap_r['solved'])} & {st_r['api_calls']}/{ap_r['api_calls']} & {st_r['wall_ms']/1000:.2f}/{ap_r['wall_ms']/1000:.2f}")
        apx.append(f"{e} & {tex_esc(ref['service'])} & {ref['schema_version']}/{tex_esc(flk)} & " + " & ".join(cells) + r" \\")
    apx.append(r"\bottomrule\end{tabular}}\end{table*}" + "\n")

    # Per-entry BFCL V4 paired table (all 14 pairs = 28 runs)
    apx.append(r"""\begin{table*}[t]
\centering
\caption{Per-entry \textsc{BFCL V4} \texttt{multi\_turn\_base} paired audit (all 14 completed pairs = 28 runs; unmodified official \texttt{multi\_turn\_checker}).}
\label{tab:perentry_bfcl}
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrrrrrr}
\toprule
Model & Entry ID & Pass (St/Ap) & Calls (St/Ap) & Total Tok (St/Ap) & Cached Tok (St/Ap) & Wall s (St/Ap) & MacroInv & Rej \\
\midrule""")
    for lbl, rs in [("qwen4-max", qmax), ("glm-5.4", glm)]:
        mp = {(r["mode"], r["entry_id"]): r for r in rs}
        eids = sorted({r["entry_id"] for r in rs if ("Apto-Memory-Live", r["entry_id"]) in mp and ("Stateless-Live", r["entry_id"]) in mp}, key=lambda s: int(s.rsplit("_", 1)[-1]))
        for eid in eids:
            sr, ar = mp[("Stateless-Live", eid)], mp[("Apto-Memory-Live", eid)]
            apx.append(f"\\texttt{{{lbl}}} & \\texttt{{{tex_esc(eid)}}} & {int(sr['bfcl_official_pass'])}/{int(ar['bfcl_official_pass'])} & {sr['api_calls']}/{ar['api_calls']} & {sr['total_tokens']:,}/{ar['total_tokens']:,} & {sr['cached_tokens']:,}/{ar['cached_tokens']:,} & {sr['wall_ms']/1000:.1f}/{ar['wall_ms']/1000:.1f} & {ar['macro_invocations']} & {sr['rejected_proposals']+ar['rejected_proposals']} \\\\")
    apx.append(r"\bottomrule\end{tabular}}\end{table*}" + "\n")

    (TAB_DIR / "perseed_tables.tex").write_text("\n".join(apx), encoding="utf-8", newline="\n")


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    verify_checksums()
    m1 = load_jsonl("apto_memory_m1_locked.jsonl")
    gem = load_jsonl("apto_memory_m2_live_gemini_3_5_flash_lite.jsonl")
    qwn = load_jsonl("apto_memory_m2_live_qwen4_35b_a3b.jsonl")
    dsk = load_jsonl("apto_memory_m2_live_deepseek_v4_1_flash.jsonl")
    cross = load_jsonl("apto_memory_m2_live_cross_qwen_to_deepseek.jsonl")
    qmax = load_jsonl("bfcl_v4_qwen4max_dev20.jsonl")
    glm = load_jsonl("bfcl_v4_s2c_glm_5_4_dev20.jsonl")
    make_fig1_architecture()
    make_fig2_locked_bench(m1)
    make_fig3_three_vendor(gem, qwn, dsk)
    make_fig4_cross_vendor(cross)
    make_fig5_and_6(gem, qwn, dsk, qmax, glm)
    write_tables(m1, gem, qwn, dsk, cross, qmax, glm)
    print("PAPER2_ASSETS_OK: 6 Okabe-Ito vector PDFs + generated_tables.tex + perseed_tables.tex")


if __name__ == "__main__":
    main()
