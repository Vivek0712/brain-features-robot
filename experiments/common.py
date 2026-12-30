"""Shared paths, data, features, the linear reader and the bootstrap. Not run by itself.

Every script here runs with brain-lab's own Python, which already holds torch, transformers and scikit-learn:
    export QUACK_REPO=$HOME/c2microduck/quack-the-microduck; PY=$HOME/c2microduck/brain-lab/.venv/bin/python
    $PY -B <script>.py ...
Order (finished cells are skipped, W is the number of processes):
    make_rooms.py check | shift 3 | devmac 3 | truth W;  features.py train dev devmac shift;  describe.py stages;  describe.py run W
    e1.py fit W;  e1.py dev;  e2.py choose W;  e3.py choose W;  analyse.py                                      then commit results/
    make_rooms.py test 3 --fresh-test;  features.py test corrupt;  e1.py test --fresh-test;  e2.py test W --fresh-test;  e3.py test W --fresh-test;  analyse.py
brain-lab is only imported and read. Rooms and features go to brain/data/ (not in git), results to brain/results/;
BRAIN_DATA and BRAIN_RESULTS send them elsewhere for a trial.
"""
import os
for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import json, multiprocessing as mp, pathlib, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
np.seterr(divide="ignore", over="ignore", invalid="ignore")        # numpy on Apple's BLAS warns about products that are fine; the fits check for finite numbers themselves

HERE = pathlib.Path(__file__).resolve().parent; BRAIN = HERE.parent; DATA, OUT = (pathlib.Path(os.environ.get(k, BRAIN / d)) for k, d in (("BRAIN_DATA", "data"), ("BRAIN_RESULTS", "results")))
LAB = pathlib.Path(os.environ.get("BRAIN_LAB", HERE.parents[2] / "brain-lab")); sys.dont_write_bytecode = True; sys.path.insert(0, str(LAB / "lab"))
KINDS = ("ball", "toy", "wall", "duck", "clear")
# part: split of the generator, first seed, rooms per kind. train and dev are the old cached rooms; devmac is dev recorded again on this Mac, to see what the change of machine does.
PARTS = dict(train=("train", 10_000, 300), dev=("train", 40_000, 60), devmac=("train", 40_000, 60), shift=("test", 100_000, 60), test=("test", 110_000, 200))
CORRUPT_PER_KIND = 100
RANDOM = [f"random{i}" for i in range(10)]          # draw 0 is the one the first experiment used
SETS = ["tribe", "vjepa", *RANDOM]
CS = [float(c) for c in np.logspace(-4, 4, 9)]


# ---- files
def write(path, **arrays):
    """Save whole or not at all, so that a finished file always means a finished cell."""
    path.parent.mkdir(parents=True, exist_ok=True); part = path.with_name("." + path.name + f".{os.getpid()}")
    with open(part, "wb") as f: np.savez(f, **arrays)
    part.rename(path)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True); part = path.with_name("." + path.name + f".{os.getpid()}"); part.write_text(json.dumps(value, indent=1)); part.rename(path)


def read_json(path): return json.loads(path.read_text())


def labels(part): return np.repeat(np.arange(5), CORRUPT_PER_KIND if part == "corrupt" else PARTS[part][2])


def seeds(part):
    _, first, n = PARTS["test" if part == "corrupt" else part]; return np.tile(np.arange(first, first + n)[:CORRUPT_PER_KIND if part == "corrupt" else n], 5)


def features(name, part):
    """The numbers of one feature set for one part, one row per room, rooms ordered by kind and then seed."""
    p = DATA / "features" / f"{part}-{name}.npy"
    if not p.exists(): raise SystemExit(f"{p.name} is missing: run features.py {part}")
    x = np.load(p).astype(np.float64); assert len(x) == len(labels(part)) and np.isfinite(x).all(), (p, x.shape); return x      # a nan would be read as the first kind


def need_choices():
    """The fresh test may be built and scored only after every development choice and E1's fitted readers are on disk."""
    p = [OUT / f"choices-{e}.json" for e in ("e2", "e3")]; miss = [q.name for q in [*p, *(OUT / f"e1/fit-{s}.npz" for s in SETS)] if not q.exists()]
    if miss: raise SystemExit(f"Make the development choices first, missing: {', '.join(miss)}")
    c = [read_json(q) for q in p]
    if any(x.get("smoke") for x in c): raise SystemExit("The choices on disk are from a smoke run. Delete them and choose again.")
    return c


def smoke_apart(smoke):
    """Finished cells are skipped, so a short trial must never leave cells where the real run looks for them."""
    if smoke and "BRAIN_RESULTS" not in os.environ: raise SystemExit("--smoke needs BRAIN_RESULTS set to a folder of its own.")


# ---- the linear reader
class Linear:
    """Standardise, then multinomial logistic regression with an L2 penalty (scikit-learn's C). Run to convergence.
    The solution of an L2 problem lies in the span of the rows, so the fit runs in at most n - 1 rotated numbers. This changes nothing but speed."""

    def __init__(self, x, y, scale=True):
        self.y = y; self.mid = x.mean(0); s = x.std(0); self.spread = np.where(s > 1e-9 * (np.abs(self.mid) + 1e-12), s, np.inf) if scale else np.ones(x.shape[1])
        z = (x - self.mid) / self.spread; u, s, v = np.linalg.svd(z, full_matrices=False); keep = s > s[0] * 1e-10; self.v, self.z = v[keep].T, u[:, keep] * s[keep]; self.w, self.s, self.h = None, s[keep], .16

    def fit(self, C, tol=1e-3, most=50_000):
        """Warm-started from the last C, so call it with C going up. The problem is strongly convex, so the start does not change the answer, and
        |gradient| x C x n bounds the distance to the exact weights. Stop when that bound is below `tol` of the weights' own length; `gap` keeps it.
        The search runs in weights rescaled by a guess of the curvature along each direction (from the last fit): fewer steps, same answer."""
        from scipy.optimize import minimize
        n, d = self.z.shape; k = 5; hot = np.eye(k)[self.y]; z = self.z; last = {}; h = self.h; D = np.append(np.repeat(1 / np.sqrt(h * self.s ** 2 / n + 1 / (C * n)), k), np.full(k, h ** -.5))
        def f(t):
            t = t * D; w, b = t[:d * k].reshape(d, k), t[d * k:]; a = z @ w + b; a -= a.max(1, keepdims=True); e = np.exp(a); s = e.sum(1); g = e / s[:, None] - hot
            last["g"] = np.concatenate([(w / (C * n) + z.T @ g / n).ravel(), g.mean(0)]); last["w"] = np.linalg.norm(w); last["h"] = max(-(g * (g + 2 * hot - 1)).mean(), 1e-9); return (w * w).sum() / 2 / (C * n) + (np.log(s) - (a * hot).sum(1)).mean(), last["g"] * D
        def gap(): return float(np.linalg.norm(last["g"]) * C * n / max(last["w"], 1e-12))
        def enough(intermediate_result):
            if gap() < tol: raise StopIteration
        t = self.w = np.zeros((d + 1) * k) if self.w is None else self.w / D; f(t); self.steps = 0
        if gap() >= tol: r = minimize(f, t, jac=True, method="L-BFGS-B", callback=enough, options=dict(maxiter=most, maxfun=2 * most, gtol=0, ftol=0, maxcor=50)); t = r.x; self.steps = int(r.nit); f(t)
        self.w = t * D; self.gap, self.h = gap(), last["h"]; self.coef, self.bias = self.v @ self.w[:d * k].reshape(d, k), self.w[d * k:]; assert np.isfinite(self.coef).all(); return self

    def __call__(self, x): return ((x - self.mid) / self.spread @ self.coef + self.bias).argmax(1)


def folds(y, k=5, seed=0):
    """Stratified: every fold holds the same number of each kind."""
    r = np.random.default_rng(seed); f = np.empty(len(y), int)
    for c in range(5): i = np.flatnonzero(y == c); f[r.permutation(i)] = np.arange(len(i)) % k
    return f


def tuned(x, y, scale=True, grid=CS):
    """E1's reader: C by 5-fold cross-validation inside these rooms (ties go to the smaller C, so whole rooms are counted: means of shares differ in the last bit), then one fit on all of them."""
    f = folds(y); right = np.zeros((5, len(grid)), int)
    for j in range(5):
        m = Linear(x[f != j], y[f != j], scale)
        for i, C in enumerate(grid): right[j, i] = (m.fit(C)(x[f == j]) == y[f == j]).sum()
    right = right.sum(0); best = int(right.argmax()); m = Linear(x, y, scale)
    for C in grid[:best + 1]: m.fit(C)
    return m, dict(C=grid[best], cv=(right / len(y)).tolist(), at_edge=best in (0, len(grid) - 1), steps=m.steps, gap=m.gap)


# ---- statistics
def interval(d, draws=10_000, seed=0, groups=None):
    """Mean and 95% percentile interval in points. d is [rooms] or [rooms, k]: with k columns the columns are resampled too, and then averaged.
    groups: resample whole groups of rooms instead of single rooms."""
    d = np.asarray(d, float); r = np.random.default_rng(seed); d = d[:, None] if d.ndim == 1 else d; n, k = d.shape; m = np.empty(draws)
    if groups is not None: u, groups = np.unique(groups, return_inverse=True); d = np.stack([d[groups == g].mean(0) for g in range(len(u))]); n = len(d)
    for i in range(draws):
        rows = np.bincount(r.integers(n, size=n), minlength=n); cols = np.bincount(r.integers(k, size=k), minlength=k) if k > 1 else np.ones(1); m[i] = rows @ d @ cols / n / k
    return dict(points=float(d.mean() * 100), low=float(np.percentile(m, 2.5) * 100), high=float(np.percentile(m, 97.5) * 100))


def verdict(i):
    """The words fixed in RULE.md for E1, checked in the order the rule lists them."""
    if i["low"] > 0 and i["points"] >= 3: return "helps"
    if i["high"] < 0 and i["points"] <= -3: return "hurts"
    if i["low"] >= -3 and i["high"] <= 3: return "practically equal"
    return "a small difference" if i["low"] > 0 or i["high"] < 0 else "undecided"


def run(jobs, work, workers):
    """jobs: {path: arguments}. Runs work(path, *arguments) for each path that does not exist yet."""
    todo = [(p, a) for p, a in jobs.items() if not p.exists()]; t = time.time(); print(f"{len(jobs) - len(todo)} cells done before, {len(todo)} to do", flush=True)
    if workers <= 1:
        for i, (p, a) in enumerate(todo): work(p, *a); print(i + 1, "/", len(todo), p.stem, f"{time.time() - t:.0f} s", flush=True)
        return
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        f = {pool.submit(work, p, *a): p for p, a in todo}
        for i, j in enumerate(as_completed(f)): j.result(); print(i + 1, "/", len(todo), f[j].stem, f"{time.time() - t:.0f} s", flush=True)
