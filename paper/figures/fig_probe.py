"""Development rooms only: the same features under three classifier configurations, on training and on shifted appearance."""
import sys; sys.path.append(sys.path.pop(0))      # numbers.py here has the name of a standard module: look here last
import numpy as np
from common_paper import *

plt = style(); ch = js(RESULTS / "choices-e2.json"); fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.2), sharey=True); short = dict(tribe="tribe", vjepa="vjepa", random0="random")
for a, part, title in ((ax[0], "dev", "a  Development, training appearance"), (ax[1], "shift", "b  Development, shifted appearance")):
    ends = []
    for s, k in short.items():
        b = ch[s]["cells"][ch[s]["best"]]; v = [100 * np.mean([r[part] for r in choose(s, "standard", "short", 3e-4)]), 100 * np.mean([r[part] for r in choose(s, b["input"], b["length"], b["rate"])]), 100 * dev_right(s, part).mean()]
        a.plot(range(3), v, color=COL[k], marker=MARK[k], ls=DASH[k], lw=1); ends.append([v[2], k])
    ends.sort(); last = -9
    for v, k in ends: last = max(v, last + 1.6); a.text(2.1, last, NAME[k] + f", {v:.1f}", color=COL[k], va="center", fontsize=7)
    a.set_xticks(range(3), ["pilot\nMLP", "tuned\nMLP", "tuned\nlinear"]); a.set_xlim(-.2, 3.35); a.set_title(title)
ax[0].set_ylabel("accuracy (%), 300 rooms"); ax[0].set_ylim(78, 100.5); fig.tight_layout(w_pad=1); save(fig, "probe")
