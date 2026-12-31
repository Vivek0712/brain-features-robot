"""The comparison: one clip, three feature vectors, the same type of classifier."""
import sys; sys.path.append(sys.path.pop(0))      # numbers.py here has the name of a standard module: look here last
import numpy as np
from common_paper import *

import io
from PIL import Image
need(DATA / "rooms/shift-ball-000.npz"); plt = style(); from matplotlib.patches import FancyBboxPatch
d = np.load(DATA / "rooms/shift-ball-000.npz", allow_pickle=True); img = np.asarray(Image.open(io.BytesIO(d["thumb"][0].tobytes() if hasattr(d["thumb"][0], "tobytes") else d["thumb"][0])))
fig = plt.figure(figsize=(6.5, 2.35)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 130); ax.set_ylim(0, 47); ax.axis("off")
def box(x, y, w, h, t, c="#444444", fill="#F6F6F6", dash="-", size=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", ec=c, fc=fill, lw=1, ls=dash)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=size, linespacing=1.25, weight="bold" if bold else "normal")
def go(pts, c="#444444", dash="-"):
    for a, b in zip(pts[:-2], pts[1:-1]): ax.plot(*zip(a, b), color=c, lw=1.1, ls=dash, solid_capstyle="round")
    ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=8, ls=dash))
ax.imshow(img, extent=(1, 18, 15, 32), aspect="auto", zorder=2); ax.text(9.5, 34.2, "head camera", ha="center", fontsize=7.2); ax.text(9.5, 12.2, "16 frames, 4 s", ha="center", fontsize=7.2)
box(23, 16.5, 17, 14, "V-JEPA 2 ViT-L\nfrozen, block 16\nof 24, mean over\ntokens"); go([(18.5, 23.5), (22.7, 23.5)])
box(52, 19, 33, 9, "used directly", COL["vjepa"], "#EAF3F9"); box(52, 34, 33, 11, "TRIBE v2 mini, trained on fMRI:\nprojection to 384, then 8 blocks", COL["tribe"], "#FCEFE6"); box(52, 2, 33, 11, "the same network with random\nweights, 10 draws", COL["random"], "#F1F1F1", (0, (4, 2)))
ax.plot([40.3, 47], [23.5, 23.5], color="#444444", lw=1.1); ax.text(43.8, 25, r"$x$", ha="center", fontsize=8.5); go([(47, 23.5), (51.7, 23.5)], COL["vjepa"]); go([(47, 23.5), (47, 39.5), (51.7, 39.5)], COL["tribe"]); go([(47, 23.5), (47, 7.5), (51.7, 7.5)], COL["random"])
ax.text(45.7, 33, "repeated for\n8 steps", ha="right", va="center", fontsize=7); ax.text(45.7, 13, "repeated for\n8 steps", ha="right", va="center", fontsize=7)
for y, k, t in ((39.5, "tribe", r"$h$: 1,152 dimensions"), (23.5, "vjepa", r"$x$: 1,024 dimensions"), (7.5, "random", r"$r$: 1,152 dimensions")):
    go([(85.3, y), (106.5, y)] if y == 23.5 else [(85.3, y), (104, y), (104, 26.5 if y > 23.5 else 20.5), (106.5, 26.5 if y > 23.5 else 20.5)], COL[k]); ax.text(86.3, y + 1.2, t, fontsize=6.9, color=COL[k])
box(107, 13.5, 22, 20, "same type of\nclassifier, tuned for\neach feature set\n\nkick, pick up, turn,\nwait or walk", size=6.9)
save(fig, "pipeline")
