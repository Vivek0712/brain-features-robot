"""The difference under each classifier, in order of time: which comparisons were planned, and what the selection of the normalization does. Makes nothing without --fresh.

    python -B fig_readers.py --fresh
"""
import sys; sys.path.append(sys.path.pop(0))      # numbers.py here has the name of a standard module: look here last
from common_paper import *

if not FRESH: print("readers: pending, no figure made"); raise SystemExit
plt = style(); one, two, dev, t1 = js(RESULTS / "summary.json"), js(RESULTS / "e5/summary.json"), js(PAPER / "posthoc.json")["development"], first("test-1")
V, R = "tribe_minus_vjepa", "tribe_minus_random"
groups = [("Pilot experiment, 500 rooms", [("MLP, fixed configuration", "planned", 1, t1["difference"]["sparrow: tribe - vjepa"], None)]),
    ("Main test, 1,000 rooms", [("MLP, fixed configuration", "planned", 1, one["E2"]["original"], None), ("Linear, standardized for all", "planned, primary", 1, one["E1"], one["E1 random"]), ("MLP, tuned per feature set", "planned", 1, one["E2"]["tuned"], None)]),
    ("Shifted development, 300 rooms", [("Linear, whitened for all", "post hoc", 0, dev["tribe - vjepa, both whitened"], None)]),
    ("Follow-up test, 1,000 rooms", [("Linear, standardized for all", "descriptive", 0, two["standardised"][V], two["standardised"][R]), ("Linear, selected per feature set", "planned, primary", 1, two["chosen"][V], two["chosen"][R]), ("Linear, whitened for all", "descriptive", 0, two["white"][V], two["white"][R])])]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.3), sharey=True, gridspec_kw=dict(width_ratios=(1.75, 1))); y = 0; ticks = []
for head, rows in groups:
    a.text(-.02, y, head, transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, fontweight="bold"); y += 1
    for name, plan, filled, d, r in rows:
        main = plan.endswith("primary")
        for ax, i, c in ((a, d, COL["tribe"]), (b, r, "#444444")):
            if i is None: continue
            ax.plot((i["low"], i["high"]), (y, y), color=c, lw=2 if main else 1.2); ax.plot(i["points"], y, "o", color=c, mfc=c if filled else "white", ms=6 if main else 4.5)
            left = i["high"] > -3; ax.text(i["low"] - .6 if left else i["high"] + .6, y, f"{i['points']:+.1f}".replace("-", "\N{MINUS SIGN}").replace("+0.0", "0.0"), va="center", ha="right" if left else "left", fontsize=7, color=c, fontweight="bold" if main else "normal")
        a.text(8.2, y, plan, va="center", fontsize=7, color="#333333", fontweight="bold" if main else "normal"); ticks.append((y, name)); y += 1
    y += .35
for ax in (a, b): ax.axvspan(-3, 3, color="#009E73", alpha=.12, lw=0); ax.axvline(0, color="#444444", lw=.7); ax.grid(False)
a.set_yticks([q[0] for q in ticks], [q[1] for q in ticks]); a.set_ylim(y - .4, -.6); a.set_xlim(-22.5, 18.5); a.set_xticks((-20, -15, -10, -5, 0, 5)); b.set_xlim(-10, 4.5); b.set_xticks((-9, -6, -3, 0, 3)); b.tick_params(axis="y", length=0); b.spines["left"].set_visible(False)
a.set_title("a  TRIBE v2 mini minus V-JEPA 2"); b.set_title("b  Minus mean of 10 random networks"); a.set_xlabel("points (95% interval)"); b.set_xlabel("points (95% interval)"); fig.tight_layout(w_pad=.8); save(fig, "readers")
