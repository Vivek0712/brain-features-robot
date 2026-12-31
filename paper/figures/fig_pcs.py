"""Development rooms only: accuracy when each feature set is cut to the same number of principal components."""
import sys; sys.path.append(sys.path.pop(0))      # numbers.py here has the name of a standard module: look here last
import numpy as np
from common_paper import *

plt = style(); fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.2), sharey=True)
for a, p, title in ((ax[0], "dev", "a  Development, training appearance"), (ax[1], "shift", "b  Development, shifted appearance")):
    for s, k in (("tribe", "tribe"), ("vjepa", "vjepa"), ("random0", "random")): a.plot(DIMS, [100 * describe(f"pcs-{s}-{d}")[p] for d in DIMS], color=COL[k], marker=MARK[k], ls=DASH[k])
    a.set_xscale("log", base=2); a.set_xticks([2, 8, 32, 128, 512], ["2", "8", "32", "128", "512"]); a.minorticks_off(); a.set_xlabel("principal components kept"); a.set_title(title)
ax[0].set_ylabel("accuracy (%), 300 rooms"); ax[0].set_ylim(40, 101)
for v, x, y in (("vjepa", 7, 87), ("random", 180, 73.5), ("tribe", 20, 62.5)): ax[1].text(x, y, NAME[v], color=COL[v], fontsize=7, ha="right" if v == "vjepa" else "left")
fig.tight_layout(w_pad=1); save(fig, "pcs")
