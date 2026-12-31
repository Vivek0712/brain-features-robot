"""The first experiment, unchanged: accuracy by classifier, and the paired differences against the criterion of the analysis plan."""
import sys; sys.path.append(sys.path.pop(0))      # numbers.py here has the name of a standard module: look here last
import numpy as np
from common_paper import *

plt = style(); t = first("test-1"); n = t["rooms"]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.1), gridspec_kw=dict(width_ratios=(1.25, 1)))
y = 0; ticks = []
for how, name in (("sparrow", "MLP"), ("nearest", "kNN")):
    for k in ("tribe", "vjepa", "random"):
        o = t[k][how]; v = 100 * o["right"]
        if how == "sparrow": a.plot([100 * s for s in o["starts"]], [y] * 5, "|", color=COL[k], ms=7, mew=1)
        else: a.plot(wilson(round(v / 100 * n), n), [y, y], color=COL[k], lw=1.4)
        a.plot(v, y, MARK[k], color=COL[k]); a.text(max(100 * max(o.get("starts", [0])), wilson(round(v / 100 * n), n)[1] if how == "nearest" else 0) + 3, y, f"{v:.1f}", ha="left", va="center", fontsize=7, color=COL[k]); ticks.append((y, f"{name}, {NAME[k]}")); y += 1
    y += .5
for v, s in ((100 * t["always_walk"], "always\nwalk"), (100 * t["rule"], "detector\nheuristic")): a.axvline(v, color="#999999", lw=.8, ls=(0, (2, 2)), zorder=0); a.text(v - 1, 1, s, fontsize=6.8, color="#555555", va="center", ha="right")
a.set_yticks([q[0] for q in ticks], [q[1] for q in ticks]); a.set_ylim(y - .2, -.8); a.set_xlim(0, 112); a.set_xticks(range(0, 101, 20)); a.set_xlabel("accuracy (%), 500 rooms"); a.grid(False); a.set_title("a  Accuracy")
y = 0; ticks = []
for how in ("sparrow", "nearest"):
    for k in ("vjepa", "random"): d = t["difference"][f"{how}: tribe - {k}"]; b.plot((d["low"], d["high"]), (y, y), color=COL["tribe"]); b.plot(d["points"], y, "o", color=COL["tribe"]); b.text(d["points"] - (2 if -2 < d["points"] < 2 else 0), y - .16, f"{d['points']:+.1f}".replace("-", "\N{MINUS SIGN}"), ha="center", va="bottom", fontsize=7); ticks.append((y, "minus V-JEPA 2" if k == "vjepa" else "minus random")); y += 1
    y += .4
b.axvline(0, color="#444444", lw=.7); b.axvline(3, color="#009E73", lw=1, ls=(0, (4, 2))); b.text(3.6, 1.7, "+3: criterion\nfor a benefit", fontsize=6.8, color="#00714F", va="center")
b.text(-24, .5, "MLP", rotation=90, va="center", fontsize=7); b.text(-24, 2.9, "kNN", rotation=90, va="center", fontsize=7)
b.set_yticks([q[0] for q in ticks], [q[1] for q in ticks]); b.set_ylim(y - .1, -.7); b.set_xlim(-25, 13); b.set_xlabel("TRIBE v2 mini minus control (points)"); b.grid(False); b.set_title("b  Paired differences, 95% intervals"); fig.tight_layout(w_pad=1); save(fig, "first")
