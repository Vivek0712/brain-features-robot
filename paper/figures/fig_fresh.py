"""The main test, the few-shot test and the corruption test (e1, e3 and e4 in the file names). Makes nothing without --fresh, and nothing while a file is missing; the paper then shows a pending box.

    python -B fig_fresh.py --fresh
"""
import sys; sys.path.append(sys.path.pop(0))      # numbers.py here has the name of a standard module: look here last
import numpy as np
from common_paper import *

need = [RESULTS / f"e1/test-{s}.npz" for s in SETS] + [RESULTS / f"e3/test-{s}-{n}.npz" for s in SETS for n in SIZES] if FRESH else []
if not FRESH or not all(p.exists() for p in need): print("fresh: pending, no figure made"); raise SystemExit
plt = style(); fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.5, 2.2), gridspec_kw=dict(width_ratios=(1, 1.35, 1))); y = labels(200); at = np.concatenate([np.arange(100) + 200 * k for k in range(5)]); d = {s: np.load(RESULTS / f"e1/test-{s}.npz") for s in SETS}; ok = {s: d[s]["test"] == y for s in SETS}
for i, s in enumerate(("tribe", "vjepa")): lo, hi = wilson(ok[s].sum(), 1000); v = 100 * ok[s].mean(); a.plot((i, i), (lo, hi), color=COL[s]); a.plot(i, v, MARK[s], color=COL[s]); a.text(i + .12, v, f"{v:.1f}", fontsize=7, color=COL[s], va="center")
r = [100 * ok[s].mean() for s in RANDOM]; a.plot(np.linspace(1.85, 2.15, 10), r, "^", color=COL["random"], ms=3); a.set_xticks(range(3), ["TRIBE v2\nmini", "V-JEPA 2", "random\nweights"]); a.set_xlim(-.4, 2.5); a.set_ylabel("accuracy (%), 1,000 rooms"); a.set_title("a  Tuned linear classifier")
few = lambda s: [100 * np.load(RESULTS / f"e3/test-{s}-{n}.npz")["right"].mean() for n in SIZES]; q = np.array([few(s) for s in RANDOM]); b.fill_between(SIZES, q.min(0), q.max(0), color=COL["random"], alpha=.2, lw=0); b.plot(SIZES, q.mean(0), color=COL["random"], ls=DASH["random"], marker="^", label=NAME["random"])
for s in ("tribe", "vjepa"): b.plot(SIZES, few(s), color=COL[s], marker=MARK[s], label=NAME[s])
b.set_xscale("log"); b.set_xticks([1, 5, 20, 100, 300], ["1", "5", "20", "100", "300"]); b.minorticks_off(); b.set_xlabel("training rooms per class"); b.set_title("b  Few-shot test"); b.legend(frameon=False, fontsize=7, loc="lower right", handlelength=1.8)
for s in ("tribe", "vjepa", *RANDOM): k = "random" if s in RANDOM else s; v = (100 * ok[s][at].mean(), 100 * (d[s]["corrupt"] == labels(100)).mean()); c.plot((0, 1), v, color=COL[k], marker=MARK[k], ls=DASH[k], lw=.6 if k == "random" else 1.4, ms=2.5 if k == "random" else 4.5, alpha=.6 if k == "random" else 1)
c.set_xticks((0, 1), ["clean", "corrupted"]); c.set_xlim(-.25, 1.25); c.set_title("c  Corruption, 500 rooms"); fig.tight_layout(w_pad=.8); save(fig, "fresh")
