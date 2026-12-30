"""Checks added after the fresh test was scored. None is in RULE.md, and none scores the fresh rooms with a new reader.

    $PY -B posthoc.py             -> ../paper/posthoc.json

development: a linear reader on whitened features, read on development rooms only. The whitening is E2's. It is computed inside each fold of the cross-validation ("inside"),
             or once on all 1,500 training rooms as E2 does ("once"). In the second form the held-out fold takes part in the whitening, and this misleads the choice of C.
fresh:       extra differences between answers that were stored when the fresh test was scored.
"""
import common as c
import numpy as np


def white(x):
    mid, s = x.mean(0), x.std(0) + 1e-6; u, e, v = np.linalg.svd((x - mid) / s, full_matrices=False); keep = e ** 2 > 1e-6 * e[0] ** 2; turn = v[keep].T / e[keep] * np.sqrt(len(x)); return lambda a: (a - mid) / s @ turn


def inside(x, y):
    """-> right answers in cross-validation per C"""
    f = c.folds(y); right = np.zeros(len(c.CS), int)
    for j in range(5):
        w = white(x[f != j]); m = c.Linear(w(x[f != j]), y[f != j], False); held = w(x[f == j]); right += [int((m.fit(C)(held) == y[f == j]).sum()) for C in c.CS]
    return right


def development():
    y = c.labels("train"); out, ok = {}, {}
    for s in c.SETS:
        x = c.features(s, "train"); w = white(x); z = w(x); d = np.load(c.OUT / f"e1/dev-{s}.npz"); plain = float(np.load(c.OUT / f"e1/fit-{s}.npz")["cv"].max()); row = dict(standardised=dict(cv=plain, shift=float((d["shift"] == c.labels("shift")).mean())))
        for how in ("inside", "once"):
            cv = inside(x, y) / len(y) if how == "inside" else np.array(c.tuned(z, y, False)[1]["cv"]); b = int(cv.argmax()); m = c.Linear(z, y, False); [m.fit(C) for C in c.CS[:b + 1]]; got = {p: m(w(c.features(s, p))) == c.labels(p) for p in ("dev", "shift")}
            row[how] = dict(C=c.CS[b], cv=float(cv[b]), **{p: float(v.mean()) for p, v in got.items()}); ok[s, how] = got["shift"]
        ok[s, "standardised"] = d["shift"] == c.labels("shift"); row["better"] = "inside" if row["inside"]["cv"] > plain else "standardised"; out[s] = row; print(s, row, flush=True)
    diff = lambda a, b: c.interval(a.astype(float) - b)
    out["tribe - vjepa, both whitened"] = diff(ok["tribe", "inside"], ok["vjepa", "inside"]); out["tribe - vjepa, better scaling of each"] = diff(ok["tribe", out["tribe"]["better"]], ok["vjepa", out["vjepa"]["better"]]); return out


def fresh():
    y = c.labels("test"); mlp = lambda n: np.mean([np.load(c.OUT / f"e2/test-{n}-s{i}.npz")["test"] == y for i in range(5)], 0); starts = [np.load(c.OUT / f"e2/test-random0-white-short-s{i}.npz") for i in range(5)]
    d = {s: np.load(c.OUT / f"e1/test-{s}.npz") for s in c.SETS}; at = np.flatnonzero(c.seeds("test") < c.PARTS["test"][1] + c.CORRUPT_PER_KIND); ok = {s: (d[s]["test"] == y).astype(float) for s in c.SETS}; drop = {s: ok[s][at] - (d[s]["corrupt"] == y[at]) for s in c.SETS}
    out = {"E2, tribe tuned - random0 chosen": c.interval(mlp("tribe-white-long") - mlp("random0-white-short")), "E2, tribe tuned - random0 standard long": c.interval(mlp("tribe-white-long") - mlp("random0-standard-long")),
        "E2, tribe tuned - vjepa first": c.interval(mlp("tribe-white-long") - mlp("vjepa-original")), "E4, drop of tribe - mean drop of random": c.interval(drop["tribe"][:, None] - np.column_stack([drop[s] for s in c.RANDOM])),
        "random0 starts": [float((q["test"] == y).mean()) for q in starts], "random0 steps": [int(q["best_step"]) for q in starts]}
    t = {p: np.concatenate([np.load(f, allow_pickle=True)["truth"] for k in ("ball", "toy") for f in sorted((c.DATA / "rooms").glob(f"{p}-{k}-*.npz"))]) for p in ("shift", "test")}; n = len(t["test"]) // 2; r = np.abs(t["test"][:, 1] / t["test"][:, 0])
    out["rooms"] = dict(ball_outside=int((t["test"][:n, 3] == 0).sum()), toy_outside=int((t["test"][n:, 3] == 0).sum()), shift_toy_outside=int((t["shift"][60:, 3] == 0).sum()), train_toy_outside=int((np.load(c.DATA / "truth-train.npy")[300:600, 3] == 0).sum()), nearest=float(t["test"][:, 0].min()), farthest=float(t["test"][:, 0].max()), widest=float(r.max()), wider_than_setting=float((r > .13).mean()))
    print(out); return out


if __name__ == "__main__": c.write_json(c.BRAIN / "paper/posthoc.json", dict(development=development(), fresh=fresh()))
