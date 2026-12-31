"""Shifted development rooms only: accuracy against the number of training rooms, with C chosen on these same rooms."""
import sys; sys.path.append(sys.path.pop(0))      # numbers.py here has the name of a standard module: look here last
import numpy as np
from common_paper import *

plt = style(); fig, a = plt.subplots(figsize=(3.6, 2.3)); get = lambda s: [100 * max(js(RESULTS / f"e3/choose-{s}-{n}.json")["shift"]) for n in SIZES]
r = np.array([get(s) for s in RANDOM]); a.fill_between(SIZES, r.min(0), r.max(0), color=COL["random"], alpha=.2, lw=0); a.plot(SIZES, r.mean(0), color=COL["random"], marker="^", ls=DASH["random"])
for s in ("tribe", "vjepa"): a.plot(SIZES, get(s), color=COL[s], marker=MARK[s])
a.axhline(20, color="#999999", lw=.8, ls=(0, (2, 2))); a.text(300, 21.5, "chance", fontsize=7, color="#555555", ha="right"); a.set_xscale("log"); a.set_xticks(SIZES, [str(n) for n in SIZES]); a.minorticks_off(); a.set_ylim(15, 101); a.set_xlabel("training rooms per class"); a.set_ylabel("accuracy (%), 300 rooms")
a.text(9, 81, "V-JEPA 2", color=COL["vjepa"], fontsize=7, ha="right"); a.annotate("random weights", (50, 86), (60, 52), color="#555555", fontsize=7, arrowprops=dict(arrowstyle="-", color="#888888", lw=.6)); a.text(12, 56, "TRIBE v2 mini", color=COL["tribe"], fontsize=7, ha="left"); fig.tight_layout(); save(fig, "fewdev")
