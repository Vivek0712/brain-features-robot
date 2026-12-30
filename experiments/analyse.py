"""Every estimand in RULE.md, as tables, from the files in results/. Missing cells are named, never filled in.

    $PY -B analyse.py             everything there is -> also results/summary.json
    $PY -B analyse.py demo        checks the statistics on made-up answers with a known gap
"""
import sys
import common as c
import numpy as np
import e2, e3, describe

T, OUT = {}, c.OUT
pc = lambda v: f"{100 * v:5.1f}"
line = lambda i: f"{i['points']:+.1f} points, 95% interval {i['low']:+.1f} to {i['high']:+.1f}"


def table(title, head, rows):
    print(f"\n{title}"); head = [str(h) for h in head]; rows = [[str(v) for v in r] for r in rows]; w = [max(len(r[i]) for r in [head, *rows]) for i in range(len(head))]
    for r in [head, ["-" * n for n in w], *rows]: print("  " + "  ".join(v.ljust(n) if i == 0 else v.rjust(n) for i, (v, n) in enumerate(zip(r, w))))


def have(*paths):
    miss = [p for p in paths if not p.exists()]
    if miss: print(f"\nNot there yet: {miss[0].parent.name}/{miss[0].name}" + (f" and {len(miss) - 1} more" if len(miss) > 1 else ""))
    return not miss


def few(a, b): return np.mean([a[n].astype(float) - b[n] for n in (1, 2, 5)], 0).T                # [room, draw], the three sizes averaged


def share(orig, tuned, draws=10_000, seed=0):
    """orig, tuned: TRIBE minus V-JEPA 2 per room. -> the part of the original gap that is left, with its interval."""
    r = np.random.default_rng(seed); n = len(orig); a = np.array([(orig[i].mean(), tuned[i].mean()) for i in (r.integers(n, size=n) for _ in range(draws))]); lo, hi = np.percentile(a[:, 1] / np.where(a[:, 0] == 0, np.nan, a[:, 0]), [2.5, 97.5]) if (a[:, 0] != 0).all() else (np.nan, np.nan)
    return dict(share=float(tuned.mean() / orig.mean()) if orig.mean() else None, low=float(lo), high=float(hi), original_gap_can_be_zero=bool((a[:, 0] >= 0).any() and (a[:, 0] <= 0).any()))


def machine():
    """The training rooms were recorded on a rented Linux machine, the new rooms on this Mac: how far apart are the same 300 development rooms?"""
    if not have(*(c.DATA / "features" / f"{p}-{s}.npy" for p in ("train", "dev", "devmac") for s in c.SETS)): return
    rows = []
    for s in ("tribe", "vjepa", "random0"): t, a, b = (c.features(s, p) for p in ("train", "dev", "devmac")); m, k = t.mean(0), t.std(0) + 1e-12; rows.append([s, f"{np.sqrt((((a - b) / k) ** 2).mean() / (((a - m) / k) ** 2).mean()):.3f}"])
    table("The 300 old development rooms recorded again on this Mac: size of the change, as a share of the spread between rooms", ["set", "share"], rows)


def rooms():
    """What happened in the rooms recorded on this Mac. Every room is scored, also one where the duck fell or the thing is outside the picture."""
    rows = []
    for part in ("devmac", "shift", "test"):
        d = [np.load(p, allow_pickle=True) for p in sorted((c.DATA / "rooms").glob(f"{part}-*.npz"))]
        if d: t = np.concatenate([x["truth"] for x in d]); rows.append([part, sum(len(x["seed"]) for x in d), int(sum(x["fell"].sum() for x in d)), int((t[:, 3] == 0).sum())])
    if rows: table("Rooms recorded on this Mac, all of them scored", ["part", "rooms", "duck fell", "ball or toy outside the last picture"], rows); T["rooms"] = {r[0]: dict(rooms=r[1], fell=r[2], outside=r[3]) for r in rows}


def linear():
    if have(*(OUT / f"e1/dev-{s}.npz" for s in c.SETS)):
        rows = []
        for s in c.SETS: f, d = np.load(OUT / f"e1/fit-{s}.npz"), np.load(OUT / f"e1/dev-{s}.npz"); rows.append([s, f"{float(f['C']):g}", pc(f["cv"].max()), "yes" if f["at_edge"] else "", f"{float(f['gap']):.1e}", *(pc((d[p] == c.labels(p)).mean()) for p in ("dev", "devmac", "shift"))])
        table("E1 readers on development (descriptive), % right", ["set", "C", "CV", "edge of grid", "distance left", "old dev", "old dev, this Mac", "shifted dev"], rows)
    if not have(*(OUT / f"e1/test-{s}.npz" for s in c.SETS)): return
    y, g = c.labels("test"), c.seeds("test"); d = {s: np.load(OUT / f"e1/test-{s}.npz") for s in c.SETS}; ok = {s: (d[s]["test"] == y).astype(float) for s in c.SETS}
    table("E1 on the fresh test, % right", ["set", "all", *c.KINDS], [[s, pc(v.mean()), *(pc(v[y == k].mean()) for k in range(5))] for s, v in ok.items()])
    main = c.interval(ok["tribe"] - ok["vjepa"]); T["E1"] = dict(main, verdict=c.verdict(main), by_seed_group=c.interval(ok["tribe"] - ok["vjepa"], groups=g)); print(f"\nE1 MAIN  TRIBE - V-JEPA 2: {line(main)}. Verdict: {c.verdict(main)}. Resampling seed groups: {line(T['E1']['by_seed_group'])}")
    ten = c.interval(ok["tribe"][:, None] - np.column_stack([ok[r] for r in c.RANDOM])); T["E1 random"] = ten; print(f"E1 SECOND  TRIBE - mean of 10 random draws: {line(ten)}")
    at = np.flatnonzero(g < c.PARTS["test"][1] + c.CORRUPT_PER_KIND); assert (y[at] == c.labels("corrupt")).all() and (g[at] == c.seeds("corrupt")).all()
    bad = {s: (d[s]["corrupt"] == y[at]).astype(float) for s in c.SETS}; drop = {s: ok[s][at] - bad[s] for s in c.SETS}
    table("E4 corruption, the same 500 rooms, % right", ["set", "clean", "corrupted", "drop"], [[s, pc(ok[s][at].mean()), pc(bad[s].mean()), pc(drop[s].mean())] for s in c.SETS])
    r = c.interval(drop["tribe"] - drop["vjepa"]); T["E4"] = dict(r, verdict="more robust" if r["high"] < 0 else "less robust" if r["low"] > 0 else "no clear difference"); print(f"\nE4 MAIN  drop of TRIBE - drop of V-JEPA 2: {line(r)}. TRIBE is: {T['E4']['verdict']}")


def mlp():
    p = OUT / "choices-e2.json"
    if not have(p): return
    ch = c.read_json(p); cells = [f"{h} {l}" for h in e2.INPUTS for l in e2.LENGTHS]
    if ch.get("smoke"): print("\nE2 choices come from a SMOKE run and mean nothing")
    table("E2 choices on shifted development: % right (learning rate), * = chosen", ["set", *cells], [[s, *(f"{pc(ch[s]['cells'][k]['shift'])} ({ch[s]['cells'][k]['rate']:g}){'*' if k == ch[s]['best'] else ''}" for k in cells)] for s in e2.SETS])
    names = ["original", *(k.replace(" ", "-") for k in cells)]; files = {(s, n): [OUT / f"e2/test-{s}-{n}-s{i}.npz" for i in range(5)] for s in e2.SETS for n in names}
    if not have(*(q for f in files.values() for q in f)): return
    y = c.labels("test"); ok = {k: np.mean([np.load(q)["test"] == y for q in f], 0) for k, f in files.items()}; best = {s: ok[s, ch[s]["best"].replace(" ", "-")] for s in e2.SETS}
    table("E2 on the fresh test, mean of 5 starts, % right", ["set", *names, "chosen recipe"], [[s, *(pc(ok[s, n].mean()) for n in names), pc(best[s].mean())] for s in e2.SETS])
    a, b = ok["tribe", "original"] - ok["vjepa", "original"], best["tribe"] - best["vjepa"]; T["E2"] = dict(original=c.interval(a), tuned=c.interval(b), change=c.interval(b - a), left=share(a, b)); f = T["E2"]["left"]
    print(f"\nE2  TRIBE - V-JEPA 2, original recipe: {line(T['E2']['original'])}\n    tuned recipe: {line(T['E2']['tuned'])}\n    tuned - original: {line(T['E2']['change'])}")
    print("E2 MAIN  the original gap is zero, so no share can be given" if f["share"] is None else f"E2 MAIN  share of the original gap that is left: {f['share']:.2f}, 95% interval {f['low']:.2f} to {f['high']:.2f}" + (" (the original gap can be zero, so this share is unstable)" if f["original_gap_can_be_zero"] else ""))


def examples():
    p = OUT / "choices-e3.json"
    if not have(p): return
    ch = c.read_json(p)
    if ch.get("smoke"): print("\nE3 choices come from a SMOKE run and mean nothing")
    sizes = [n for n in e3.SIZES if str(n) in ch["tribe"]]; table("E3 on shifted development, % right (C)", ["set", *sizes], [[s, *(f"{pc(max(j['shift']))} ({j['C']:g})" for j in (c.read_json(OUT / f"e3/choose-{s}-{n}.json") for n in sizes))] for s in c.SETS])
    if not have(*(OUT / f"e3/test-{s}-{n}.npz" for s in c.SETS for n in e3.SIZES)): return
    ok = {s: {n: np.load(OUT / f"e3/test-{s}-{n}.npz")["right"] for n in e3.SIZES} for s in c.SETS}; worst = max(np.load(OUT / f"e3/test-{s}-{n}.npz")["gap"].max() for s in c.SETS for n in e3.SIZES); print(f"\nE3 fits: the farthest is within {worst:.1e} of its exact weights (aim: 1e-3)"); table("E3 on the fresh test, mean over draws, % right", ["set", *e3.SIZES], [[s, *(pc(ok[s][n].mean()) for n in e3.SIZES)] for s in c.SETS])
    r = c.interval(few(ok["tribe"], ok["vjepa"])); T["E3"] = dict(r, verdict="helps with few examples" if r["low"] > 0 else "does not help with few examples"); print(f"\nE3 MAIN  TRIBE - V-JEPA 2 over 1, 2 and 5 examples, rooms and draws resampled: {line(r)}. TRIBE {T['E3']['verdict']}")
    for n in e3.SIZES: T[f"E3 at {n}"] = q = c.interval((ok["tribe"][n].astype(float) - ok["vjepa"][n]).T); print(f"    {n:>3} per kind (descriptive): {line(q)}")
    r = c.interval(np.mean([few(ok["tribe"], ok[s]) for s in c.RANDOM], 0)); T["E3 random"] = r; print(f"    TRIBE - mean of the random draws over 1, 2 and 5 (descriptive): {line(r)}")


def descriptive():
    d = OUT / "describe"; key = lambda s: s.replace(" ", ""); f = lambda n, s: d / f"layers-{n}-{key(s)}.json"
    if have(*(f(n, s) for n in describe.NETS for s in describe.STAGES), f("tribe", "cortex")):
        rows = []
        for s in [*describe.STAGES, "cortex"]:
            t = c.read_json(f("tribe", s)); r = [c.read_json(f(n, s)) for n in c.RANDOM] if s != "cortex" else None; rows.append([s, pc(t["dev"]), pc(t["shift"]), *((f"{pc(np.mean([v[p] for v in r]))} ({pc(min(v[p] for v in r)).strip()}-{pc(max(v[p] for v in r)).strip()})" if r else "") for p in ("dev", "shift"))])
        table("Descriptive, by depth, tuned linear reader, % right", ["stage", "TRIBE, dev", "TRIBE, shifted", "random, dev (range of 10)", "random, shifted (range of 10)"], rows)
    names = ("tribe", "vjepa", "random0"); f = lambda s, k: d / f"pcs-{s}-{k}.json"
    if have(*(f(s, k) for s in names for k in describe.DIMS)):
        for p in ("dev", "shift"): table(f"Descriptive, cut to the same number of principal components, {p}, % right", ["set", *describe.DIMS], [[s, *(pc(c.read_json(f(s, k))[p]) for k in describe.DIMS)] for s in names])
    f = lambda s: d / f"rank-{s}.json"
    if have(*(f(s) for s in c.SETS)):
        for how in ("raw", "standardised"): r = {s: c.read_json(f(s))[how] for s in c.SETS}; table(f"Descriptive, effective rank of the 1,500 training rooms, {how}", ["set", *r["tribe"]], [[s, *(v if isinstance(v, int) else f"{v:.1f}" for v in r[s].values())] for s in c.SETS])
    f = lambda s: d / f"ridge-{s}.json"
    if have(*(f(s) for s in c.SETS)):
        r = {s: c.read_json(f(s)) for s in c.SETS}; cols = [f"{k} {t}" for k in ("ball", "toy") for t in describe.KEYS]
        for p, n in (("cv", "5-fold in train"), ("dev", "old development"), ("shift", "shifted development")): table(f"Descriptive, ridge regression, R2, {n}", ["set", *cols], [[s, *(f"{r[s][k][p]:.2f}" for k in cols)] for s in c.SETS])


def demo():
    r = np.random.default_rng(0); n = 1000; right = lambda p, *s: r.random((n, *s)) < p
    a, b = right(.90).astype(float), right(.95).astype(float); print("5 points apart:", line(c.interval(a - b)), c.verdict(c.interval(a - b)))
    a = b.copy(); a[:10] = 1 - a[:10]; print("almost the same:", c.verdict(c.interval(a - b))); print("ten draws:", line(c.interval(b[:, None] - right(.95, 10))))
    A, B = ({k: r.random((50, n)) < p for k in (1, 2, 5)} for p in (.45, .40)); print("few, 5 points apart:", line(c.interval(few(A, B)))); o = right(.80) - right(.98).astype(float); t = right(.95) - right(.98).astype(float); print("share left, truth 0.17:", share(o, t))
    for i, w in (((4, 1, 7), "helps"), ((-4, -7, -1), "hurts"), ((-1, -2, -.1), "practically equal"), ((2, .5, 3.5), "a small difference"), ((2, -1, 5), "undecided")): assert c.verdict(dict(zip(("points", "low", "high"), i))) == w
    print("verdict words ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["demo"]: demo()
    else: machine(); rooms(); linear(); mlp(); examples(); descriptive(); T and c.write_json(OUT / "summary.json", T)
