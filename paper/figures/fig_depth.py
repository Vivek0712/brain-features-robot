"""Development rooms only: accuracy of the tuned linear classifier after every stage of the trained and the ten random networks."""
import sys; sys.path.append(sys.path.pop(0))      # numbers.py here has the name of a standard module: look here last
import numpy as np
from common_paper import *

plt = style(); fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.2), sharey=True); x = np.arange(len(STAGES))
for a, p, title in ((ax[0], "dev", "a  Development, training appearance"), (ax[1], "shift", "b  Development, shifted appearance")):
    r = 100 * np.array([[describe(f"layers-{n}-{s}")[p] for s in STAGES] for n in RANDOM]); a.fill_between(x, r.min(0), r.max(0), color=COL["random"], alpha=.2, lw=0); a.plot(x, r.mean(0), color=COL["random"], marker=MARK["random"], ls=DASH["random"], ms=3.5)
    t = [100 * describe(f"layers-tribe-{s}")[p] for s in STAGES]; a.plot(x, t, color=COL["tribe"], marker="o", ms=3.8); v = 100 * dev_right("vjepa", p).mean(); a.axhline(v, color=COL["vjepa"], lw=1.2)
    a.set_xticks(x, ["proj.", *range(1, 9), "out"]); a.set_xlabel("network stage (blocks 1 to 8)"); a.set_title(title)
    if p == "shift": a.text(9.3, v + .35, "V-JEPA 2 (the input)", color=COL["vjepa"], fontsize=7, ha="right", va="bottom"); a.text(9.2, 90.3, "random weights: mean and range of 10", color="#555555", fontsize=7, ha="right", va="bottom"); a.text(9.3, 86.6, "TRIBE v2 mini", color=COL["tribe"], fontsize=7, ha="right", va="top")
ax[0].set_ylabel("accuracy (%), 300 rooms"); ax[0].set_ylim(83, 100); fig.tight_layout(w_pad=1); save(fig, "depth")
