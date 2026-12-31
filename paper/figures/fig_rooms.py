"""One room of each kind, training appearance above and shifted appearance below: the first seed of each part, not selected."""
import sys; sys.path.append(sys.path.pop(0))      # numbers.py here has the name of a standard module: look here last
import numpy as np
from common_paper import *

import io
from PIL import Image
need(LAB / "data/train.npz", *(DATA / f"rooms/shift-{k}-000.npz" for k in KINDS)); plt = style(); t = np.load(LAB / "data/train.npz", allow_pickle=True)
pic = lambda b: np.asarray(Image.open(io.BytesIO(b if isinstance(b, bytes) else b.tobytes()))); at = 0
fig, ax = plt.subplots(2, 5, figsize=(6.5, 2.72)); skill = dict(ball="kick", toy="pick up", wall="turn", duck="wait", clear="walk on")
for j, k in enumerate(KINDS):
    for i, b in enumerate((t["thumb"][300 * j + at], np.load(DATA / f"rooms/shift-{k}-000.npz", allow_pickle=True)["thumb"][at])): a = ax[i, j]; a.imshow(pic(b)); a.set_xticks([]); a.set_yticks([]); a.grid(False); [s.set_visible(False) for s in a.spines.values()]
    ax[0, j].set_title(f"{'second robot' if k == 'duck' else 'clear floor' if k == 'clear' else k}: {skill[k]}", loc="center")
ax[0, 0].set_ylabel("training"); ax[1, 0].set_ylabel("shifted"); fig.subplots_adjust(wspace=.04, hspace=.04, left=.03, right=1, top=.93, bottom=0); fig.savefig(OUT / "rooms.pdf", dpi=300, bbox_inches="tight", pad_inches=.02); print("rooms")
