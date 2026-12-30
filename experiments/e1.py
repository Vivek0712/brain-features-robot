"""E1, the tuned linear reader, and E4, the same readers on corrupted rooms.

    $PY -B e1.py fit [workers]                    C by 5-fold cross-validation in the 1,500 training rooms, then one fit   -> results/e1/fit-<set>.npz
    $PY -B e1.py dev                              descriptive: old, re-recorded and shifted development                     -> results/e1/dev-<set>.npz
    $PY -B e1.py test --fresh-test                once: the fresh test (E1) and the corrupted copy (E4)                      -> results/e1/test-<set>.npz
"""
import sys
import common as c
import numpy as np


def fit(path, name):
    m, info = c.tuned(c.features(name, "train"), c.labels("train")); c.write(path, coef=m.coef, bias=m.bias, mid=m.mid, spread=m.spread, **info)


def answers(name, part):
    d = np.load(c.OUT / f"e1/fit-{name}.npz"); return (((c.features(name, part) - d["mid"]) / d["spread"]) @ d["coef"] + d["bias"]).argmax(1)


def score(phase, parts):
    for name in c.SETS:
        p = c.OUT / f"e1/{phase}-{name}.npz"
        if not p.exists(): c.write(p, **{k: answers(name, k) for k in parts})


if __name__ == "__main__":
    phase, workers = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 3
    if phase == "fit": c.run({c.OUT / f"e1/fit-{s}.npz": (s,) for s in c.SETS}, fit, workers)
    elif phase == "dev": score("dev", ("dev", "devmac", "shift"))
    elif phase == "test":
        c.need_choices()
        if "--fresh-test" not in sys.argv: raise SystemExit("This scores the fresh test. Commit the choices and the fits, then add --fresh-test.")
        score("test", ("test", "corrupt"))
