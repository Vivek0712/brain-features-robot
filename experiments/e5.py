"""RULE-2.md: the linear reader with its scaling chosen inside the training rooms.

    $PY -B e5.py fit                      -> results/e5/fit-<set>.npz, choices.json      (commit before the next step)
    $PY -B e5.py rooms [workers]          1,000 new rooms, then their features
    $PY -B e5.py test                     once -> results/e5/test-<set>.npz, summary.json
"""
import subprocess, sys, time
import common as c, posthoc
import numpy as np
c.PARTS["test2"] = ("test", 120_000, 200)
HOW = ("standardised", "white")


def fit():
    y = c.labels("train"); table = {}
    for s in c.SETS:
        p = c.OUT / f"e5/fit-{s}.npz"
        if not p.exists():
            x = c.features(s, "train"); w = posthoc.white(x); right = posthoc.inside(x, y); b = int(right.argmax()); m = c.Linear(w(x), y, False); [m.fit(C) for C in c.CS[:b + 1]]
            origin = w(np.zeros((1, x.shape[1])))[0]; turn = w(np.eye(x.shape[1])) - origin            # the whitening as one affine map
            old = np.load(c.OUT / f"e1/fit-{s}.npz"); plain = np.round(np.array(old["cv"]) * len(y)).astype(int)
            c.write(p, coef=turn @ m.coef, bias=origin @ m.coef + m.bias, C=c.CS[b], right_white=right, right_standardised=plain)
            assert ((x @ (turn @ m.coef) + origin @ m.coef + m.bias).argmax(1) == m(w(x))).all()
        d = np.load(p); a, b = int(d["right_standardised"].max()), int(d["right_white"].max()); table[s] = dict(chosen=HOW[b > a], right_standardised=a, right_white=b, of=len(y), C_white=float(d["C"])); print(s, table[s], flush=True)
    c.write_json(c.OUT / "e5/choices.json", table)


def need_commit():
    if subprocess.run(["git", "status", "--porcelain", "--", str(c.OUT / "e5"), str(c.BRAIN / "RULE-2.md"), str(c.HERE)], capture_output=True, text=True, cwd=c.BRAIN).stdout.strip(): raise SystemExit("commit the rule, the code and the fits first")


def rooms(workers):
    import features as f, make_rooms, score
    need_commit(); make_rooms.record("test2", workers); look = f.held("test2")
    for s in c.SETS:
        q = c.DATA / "features" / f"test2-{s}.npy"
        if not q.exists(): np.save(q, score.numbers(dict(many=look[:, None]), "vjepa" if s == "vjepa" else "tribe", "held", {} if s == "vjepa" else dict(tribe=f.brain(s)))); print(s, flush=True)


def word(i):
    m, lo, hi = i["points"], i["low"], i["high"]
    return "helps" if lo > 0 and m >= 3 else "hurts" if hi < 0 and m <= -3 else "practically equal" if lo >= -3 and hi <= 3 else "a small difference" if lo > 0 or hi < 0 else "undecided"


def test():
    import e1
    y = c.labels("test2"); pick = c.read_json(c.OUT / "e5/choices.json"); ok = {h: {} for h in (*HOW, "chosen")}
    for s in c.SETS:
        p = c.OUT / f"e5/test-{s}.npz"
        if not p.exists(): d = np.load(c.OUT / f"e5/fit-{s}.npz"); c.write(p, white=(c.features(s, "test2") @ d["coef"] + d["bias"]).argmax(1), standardised=e1.answers(s, "test2"))
        d = np.load(p)
        for h in HOW: ok[h][s] = (d[h] == y).astype(float)
        ok["chosen"][s] = ok[pick[s]["chosen"]][s]
    out = {}
    for h, o in ok.items():
        a = c.interval(o["tribe"] - o["vjepa"]); b = c.interval(o["tribe"][:, None] - np.column_stack([o[s] for s in c.RANDOM]))
        out[h] = dict(right={s: float(o[s].mean()) for s in c.SETS}, kinds={s: [float(o[s][y == k].mean()) for k in range(5)] for s in ("tribe", "vjepa")}, tribe_minus_vjepa=a, word=word(a), tribe_minus_random=b); print(h, out[h], "\n")
    c.write_json(c.OUT / "e5/summary.json", out)


if __name__ == "__main__":
    t = time.time(); dict(fit=fit, rooms=lambda: rooms(int(sys.argv[2]) if len(sys.argv) > 2 else 3), test=test)[sys.argv[1]](); print(f"{time.time() - t:.0f} s")
