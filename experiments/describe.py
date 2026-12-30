"""The descriptive part of the rule: development rooms only, no test. Fit on the 1,500 training rooms, read on old and shifted development.

    $PY -B describe.py stages                     GPU, one process: what TRIBE and its 10 random twins hold at every depth, and TRIBE's predicted cortex -> data/stages/ (1.2 GB)
    $PY -B describe.py run [workers]              -> results/describe/layers-*, pcs-*, rank-*, ridge-*.json

layers: E1's reader (C by cross-validation in train) on every stage. pcs: TRIBE, V-JEPA 2 and random0 cut to the same number of principal components of the standardised training rooms.
rank: five measures of effective rank, raw and standardised, on all training rooms. ridge: distance ahead, sideways offset and apparent size of ball and toy.
"""
import sys, time
import common as c
import numpy as np

PARTS, NETS = ("train", "dev", "shift"), ["tribe", *c.RANDOM]
STAGES = ["projection", *(f"block {i}" for i in range(1, 9)), "output"]; DIMS = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1000)
KEYS = ("distance", "offset", "size")


def stage(net, name, part): return np.load(c.DATA / "stages" / f"{net}-{name.replace(' ', '')}.npz")[part].astype(np.float64)


def build():
    import features
    looks = {p: features.held(p) for p in PARTS}
    for net in NETS:
        names = STAGES + ["cortex"] * (net == "tribe"); files = {n: c.DATA / "stages" / f"{net}-{n.replace(' ', '')}.npz" for n in names}; t = time.time()
        if all(p.exists() for p in files.values()): continue
        b = features.brain(net); got = {p: features.stages(b, x, net == "tribe") for p, x in looks.items()}; off = np.abs(got["dev"]["output"] - c.features(net, "dev")).max(); assert off < 1e-4, off      # the end is the published feature
        for n, p in files.items(): c.write(p, **{k: v[n].astype(np.float32) for k, v in got.items()})
        print(net, f"{time.time() - t:.0f} s", flush=True)


def read(x, scale=True):
    m, info = c.tuned(x["train"], c.labels("train"), scale); return dict(info, numbers=x["train"].shape[1], **{p: float((m(x[p]) == c.labels(p)).mean()) for p in ("dev", "shift")})


def layer(path, net, name): c.write_json(path, dict(net=net, stage=name, **read({p: stage(net, name, p) for p in PARTS})))


def pcs(path, name, d):
    """The components are kept at their own size, so with all of them this is E1's reader again."""
    x = {p: c.features(name, p) for p in PARTS}; mid, s = x["train"].mean(0), x["train"].std(0) + 1e-12; z = {p: (v - mid) / s for p, v in x.items()}; v = np.linalg.svd(z["train"], full_matrices=False)[2][:d].T
    c.write_json(path, dict(set=name, d=d, **read({p: a @ v for p, a in z.items()}, False)))


def rank(path, name):
    x = c.features(name, "train"); out = dict(set=name, share_of_variance_around_the_mean=float(((x - x.mean(0)) ** 2).sum() / (x ** 2).sum()))
    for how, z in (("raw", x - x.mean(0)), ("standardised", (x - x.mean(0)) / (x.std(0) + 1e-12))):
        s = np.linalg.svd(z, compute_uv=False); e = s ** 2 / (s ** 2).sum(); p = s / s.sum(); h = lambda q: float(np.exp(-(q[q > 0] * np.log(q[q > 0])).sum())); more = lambda a: int(np.searchsorted(np.cumsum(e), a) + 1)
        out[how] = dict(participation_ratio=float(1 / (e ** 2).sum()), directions_90=more(.9), directions_99=more(.99), entropy_rank_variance=h(e), entropy_rank_singular=h(p), stable_rank=float(1 / e[0]))
    c.write_json(path, out)


def ridge(path, name):
    """One reader per kind and target, penalty by 5-fold cross-validation in train. size: log2 of its pixels in the last tall picture, before the generator cuts it to the middle square, so that a near ball is not small; rooms with 0 pixels are left out of size."""
    import features
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold, cross_val_predict
    grid = np.logspace(-2, 6, 17); out = dict(set=name); r2 = lambda y, p: float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    for kind in (0, 1):
        x, y = {}, {}
        for p in PARTS: at = c.labels(p) == kind; t = features.truth(p)[at]; x[p] = c.features(name, p)[at]; y[p] = np.column_stack([t[:, 0], t[:, 1], np.log2(np.where(t[:, 4] > 0, t[:, 4], np.nan))])
        for k, key in enumerate(KEYS):
            ok = {p: np.isfinite(y[p][:, k]) for p in PARTS}; a, b = x["train"][ok["train"]], y["train"][ok["train"], k]; mid, s = a.mean(0), a.std(0) + 1e-12; a = (a - mid) / s; cv = [r2(b, cross_val_predict(Ridge(alpha=g), a, b, cv=KFold(5, shuffle=True, random_state=0))) for g in grid]; m = Ridge(alpha=grid[int(np.argmax(cv))]).fit(a, b)
            out[f"{c.KINDS[kind]} {key}"] = dict(cv=max(cv), alpha=float(m.alpha), left_out=int(sum((~v).sum() for v in ok.values())), **{p: r2(y[p][ok[p], k], m.predict((x[p][ok[p]] - mid) / s)) for p in ("dev", "shift")})
    c.write_json(path, out)


def cell(path, what, *a): dict(layer=layer, pcs=pcs, rank=rank, ridge=ridge)[what](path, *a)


if __name__ == "__main__":
    if sys.argv[1] == "stages": build()
    else:
        d = c.OUT / "describe"; jobs = {d / "layers-tribe-cortex.json": ("layer", "tribe", "cortex")}
        jobs |= {d / f"layers-{n}-{s.replace(' ', '')}.json": ("layer", n, s) for n in NETS for s in STAGES}
        jobs |= {d / f"pcs-{s}-{k}.json": ("pcs", s, k) for s in ("tribe", "vjepa", "random0") for k in DIMS}
        jobs |= {d / f"rank-{s}.json": ("rank", s) for s in c.SETS} | {d / f"ridge-{s}.json": ("ridge", s) for s in c.SETS}
        c.run(jobs, cell, int(sys.argv[2]) if len(sys.argv) > 2 else 3)
