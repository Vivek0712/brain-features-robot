"""Paths, loading and plot style shared by numbers.py and the figure scripts. Reads files only; writes nothing outside brain/paper/.

Nothing here opens a fresh-test file unless the caller passes --fresh. Without it every fresh number and figure stays pending.
"""
import json, os, pathlib, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PAPER = HERE.parent
RESULTS = pathlib.Path(os.environ.get("BRAIN_RESULTS", PAPER.parent / "results"))
LAB = pathlib.Path(os.environ.get("BRAIN_LAB", PAPER.parents[2] / "brain-lab"))
DATA = PAPER.parent / "data"
OUT = pathlib.Path(os.environ.get("PAPER_OUT", HERE))
FRESH = "--fresh" in sys.argv

KINDS = ("ball", "toy", "wall", "duck", "clear")
RANDOM = [f"random{i}" for i in range(10)]
SETS = ["tribe", "vjepa", *RANDOM]
SIZES = (1, 2, 5, 10, 20, 50, 100, 300)
STAGES = ["projection", *(f"block{i}" for i in range(1, 9)), "output"]
DIMS = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1000)

def need(*paths):
    """Room pictures are not in the repository. Without them the committed figure stays as it is."""
    gone = [p for p in map(pathlib.Path, paths) if not p.exists()]
    if gone: print(f"{gone[0].name} is missing, committed figure kept (docs/reproduce.md says how to make it)"); raise SystemExit

def js(p): return json.loads(pathlib.Path(p).read_text())
def first(name): return js(LAB / "docs/results" / f"{name}.json")
def describe(name): return js(RESULTS / "describe" / f"{name}.json")
def labels(per_kind): return np.repeat(np.arange(5), per_kind)

def dev_right(name, part):
    """Right or wrong per development room for the tuned linear classifier. part: dev, devmac or shift."""
    return np.load(RESULTS / f"e1/dev-{name}.npz")[part] == labels(60)

def choose(name, how, length, rate):
    """The two starts of one MLP configuration on development rooms."""
    return [js(RESULTS / f"e2/choose-{name}-{how}-{length}-{rate:g}-s{i}.json") for i in (100, 101)]

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; m = (p + z * z / 2 / n) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return 100 * (m - h), 100 * (m + h)

# ---- style: Okabe-Ito colors, and a marker and dash of its own for each feature set, so that gray print also works
COL = dict(tribe="#D55E00", vjepa="#0072B2", random="#6B6B6B")
MARK = dict(tribe="o", vjepa="s", random="^")
DASH = dict(tribe="-", vjepa="-", random=(0, (4, 1.5)))
NAME = dict(tribe="TRIBE v2 mini", vjepa="V-JEPA 2", random="random weights")

def style():
    import matplotlib; matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
        "lines.linewidth": 1.4, "lines.markersize": 4.5, "pdf.fonttype": 42, "axes.titlelocation": "left", "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E3E3E3", "grid.linewidth": .5, "axes.axisbelow": True})
    return plt

def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=.02, metadata=dict(Creator=None, Producer=None, CreationDate=None)); print(name)
