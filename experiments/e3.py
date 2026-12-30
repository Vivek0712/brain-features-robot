"""E3, few examples: 1 to 300 training rooms per kind, 50 draws, the same rooms for every feature set, linear reader.

    $PY -B e3.py choose [workers]                 C for each feature set and size, on shifted development with 20 other draws -> results/e3/choose-*.json, results/choices-e3.json
    $PY -B e3.py test [workers] --fresh-test      -> results/e3/test-<set>-<size>.npz, right or wrong as [draw, room]

The reader is E1's, and it standardises with the drawn examples only, because someone with five examples has nothing else. 300 per kind is all there is, so that size has one draw. --smoke uses 2 draws and sizes up to 10, and needs BRAIN_RESULTS set to a folder of its own.
"""
import sys
import common as c
import numpy as np

SIZES, DRAWS, CHOOSE_DRAWS = (1, 2, 5, 10, 20, 50, 100, 300), 50, 20


def draws(size, many, use):
    """use: 0 for the test, 1 for choosing C. Same rows for every feature set."""
    y = c.labels("train"); many = 1 if size == 300 else many
    return [np.concatenate([np.random.default_rng([30, use, size, i, k]).choice(np.flatnonzero(y == k), size, False) for k in range(5)]) for i in range(many)]


def choose(path, name, size, many):
    x, y, v, w = c.features(name, "train"), c.labels("train"), c.features(name, "shift"), c.labels("shift"); right = []
    for d in draws(size, many, 1): m = c.Linear(x[d], y[d]); right.append([(m.fit(C)(v) == w).sum() for C in c.CS])      # whole rooms, so that ties are exact and go to the smaller C
    right = np.array(right); total = right.sum(0); c.write_json(path, dict(set=name, size=size, shift=(total / len(right) / len(w)).tolist(), C=c.CS[int(total.argmax())], draws=len(right)))


def test(path, name, size, C):
    x, y, v, w = c.features(name, "train"), c.labels("train"), c.features(name, "test"), c.labels("test"); right, gap = [], []
    for d in draws(size, DRAWS, 0):
        m = c.Linear(x[d], y[d])
        for g in c.CS[:c.CS.index(C) + 1]: m.fit(g)
        right.append(m(v) == w); gap.append(m.gap)
    c.write(path, right=np.array(right), C=C, gap=np.array(gap))


if __name__ == "__main__":
    phase, workers, smoke = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 3, "--smoke" in sys.argv; big = lambda jobs: dict(sorted(jobs.items(), key=lambda j: -j[1][1]))
    if phase == "choose":
        c.smoke_apart(smoke)
        if (c.OUT / "choices-e3.json").exists(): raise SystemExit("The choices are made already.")
        sizes = SIZES[:4] if smoke else SIZES; c.run(big({c.OUT / f"e3/choose-{s}-{n}.json": (s, n, 2 if smoke else CHOOSE_DRAWS) for s in c.SETS for n in sizes}), choose, workers)
        c.write_json(c.OUT / "choices-e3.json", dict(smoke=smoke, **{s: {n: c.read_json(c.OUT / f"e3/choose-{s}-{n}.json")["C"] for n in sizes} for s in c.SETS}))
    elif phase == "test":
        ch = c.need_choices()[1]
        if "--fresh-test" not in sys.argv: raise SystemExit("This scores the fresh test. Commit the choices, then add --fresh-test.")
        c.run(big({c.OUT / f"e3/test-{s}-{n}.npz": (s, n, ch[s][str(n)]) for s in c.SETS for n in SIZES}), test, workers)
