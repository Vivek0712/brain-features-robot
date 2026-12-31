"""The two pictures on which the corruption level was fixed: clean, and at the level used."""
import sys; sys.path.append(sys.path.pop(0))      # numbers.py here has the name of a standard module: look here last
import numpy as np
from common_paper import *

from PIL import Image
need(DATA / "corrupt-levels.png"); plt = style(); p = np.asarray(Image.open(DATA / "corrupt-levels.png")); cut = lambda i, j: p[260 * j:260 * j + 256, 260 * i:260 * i + 256]
fig, ax = plt.subplots(1, 4, figsize=(6.5, 1.8))
for a, (i, j, t) in zip(ax, ((0, 0, "ball, clean"), (2, 0, "ball, corrupted"), (0, 1, "toy, clean"), (2, 1, "toy, corrupted"))): a.imshow(cut(i, j)); a.set_title(t, loc="center"); a.set_xticks([]); a.set_yticks([]); a.grid(False); [s.set_visible(False) for s in a.spines.values()]
fig.subplots_adjust(wspace=.04, left=0, right=1, top=.9, bottom=0); fig.savefig(OUT / "corrupt.pdf", dpi=300, bbox_inches="tight", pad_inches=.02); print("corrupt")
