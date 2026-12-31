"""Every number of the paper that comes from data -> ../numbers.tex, as LaTeX macros.

    python -B numbers.py            the first experiment and the development results; fresh-test numbers print as pending
    python -B numbers.py --fresh    also the fresh test, once it is finished; whatever is still missing prints as pending
"""
import sys; sys.path.append(sys.path.pop(0))      # this file has the name of a standard module: look here last
import numpy as np
from common_paper import *

M, WAIT = {}, []
WORD = {0: "Zero", 1: "One", 2: "Two", 5: "Five", 10: "Ten", 20: "Twenty", 50: "Fifty", 100: "Hundred", 300: "All", 4: "Four", 8: "Eight", 16: "Sixteen", 32: "ThirtyTwo", 64: "SixtyFour", 128: "OneTwentyEight", 256: "TwoFiftySix", 512: "FiveTwelve", 1000: "Thousand"}
S = dict(tribe="Tribe", vjepa="Vjepa", random0="RandomZero", random="Random")

def put(k, v): assert k.isalpha() and k not in M, k; M[k] = str(v)
def one(v): return f"{v:.1f}"
def pc(v): return one(100 * v)
def sign(v): return "$" + f"{v:+.1f}".replace("+-", "-") + "$"
def ci(d, scale=1): return f"[{sign(d['low'] * scale)}, {sign(d['high'] * scale)}]"
def to(d): return f"${d['low']:.1f}$ to ${d['high']:.1f}$".replace("$-0.0$", "$0.0$")
def wait(k): put(k, r"\pend"); WAIT.append(k)


def first_experiment():
    t, s, e, l = first("test-1"), first("settings-1"), first("extra-1"), first("live-1"); n = t["rooms"]; put("FirstRooms", n)
    for a in ("tribe", "vjepa", "random"):
        A = S[a]; o = t[a]; m = o["sparrow"]; put(f"First{A}Mlp", pc(m["right"])); put(f"First{A}MlpLow", pc(min(m["starts"]))); put(f"First{A}MlpHigh", pc(max(m["starts"])))
        k = round(o["nearest"]["right"] * n); put(f"First{A}Near", pc(k / n)); put(f"First{A}NearCount", k); lo, hi = wilson(k, n); put(f"First{A}NearCi", f"{one(lo)} to {one(hi)}")
        for j, kind in enumerate(KINDS): put(f"First{A}Mlp{kind.title()}", pc(m["kinds"][j]))
        for q in ("1", "5", "10"): put(f"First{A}Few{WORD[int(q)]}", pc(o["few"][q]))
        put(f"First{A}Full", pc(o["full"])); put(f"First{A}Answers", pc(m["answers"])); put(f"First{A}Sure", pc(m["right_when_sure"])); put(f"First{A}Weights", f"{m['weights']:,}")
        put(f"First{A}Dev", pc(s[a]["sparrow"]["dev"])); st = s[a]["sparrow"]["steps"]; put(f"First{A}StepLow", f"{min(st):,}"); put(f"First{A}StepHigh", f"{max(st):,}")
        put(f"Longer{A}Short", pc(e[a]["1500"]["right"])); put(f"Longer{A}Long", pc(e[a]["7500"]["right"]))
        for how, w in (("sparrow", "Mlp"), ("nearest", "Near")): r = l[f"{a}, {how}"]; put(f"Live{A}{w}Chose", r["chose_right"]); put(f"Live{A}{w}Worked", r["worked"])
    for a, w in (("told the right move", "Told"), ("always walks", "Walk")): put(f"Live{w}Chose", l[a]["chose_right"]); put(f"Live{w}Worked", l[a]["worked"])
    assert "25 of 40, not 29" in (LAB / "docs/REPORT.md").read_text(); put("LiveStrictKicks", 25); put("LiveLooseKicks", l["told the right move"]["kinds"]["ball"][1])
    put("LiveRooms", l["rooms"]); put("LiveFalls", sum(v["fell"] for v in l.values() if isinstance(v, dict)))
    for how, w in (("sparrow", "Mlp"), ("nearest", "Near")):
        for b, B in (("vjepa", "Vjepa"), ("random", "Random")): d = t["difference"][f"{how}: tribe - {b}"]; put(f"First{w}Minus{B}", sign(d["points"])); put(f"First{w}Minus{B}Ci", ci(d))
    put("FirstDetector", pc(t["rule"])); put("FirstWalk", pc(t["always_walk"])); put("LongerGapShort", one(100 * (e["vjepa"]["1500"]["right"] - e["tribe"]["1500"]["right"]))); put("LongerGapLong", one(100 * (e["vjepa"]["7500"]["right"] - e["tribe"]["7500"]["right"])))


def development():
    acc = {}
    for part, P in (("dev", "Same"), ("devmac", "Mac"), ("shift", "Shift")):
        for a in SETS: acc[a, part] = dev_right(a, part).mean()
        for a in ("tribe", "vjepa", "random0"): v = dev_right(a, part); put(f"Lin{P}{S[a]}", pc(v.mean())); lo, hi = wilson(v.sum(), len(v)); put(f"Lin{P}{S[a]}Ci", f"{one(lo)} to {one(hi)}")
        r = [acc[a, part] for a in RANDOM]; put(f"Lin{P}Random", pc(np.mean(r))); put(f"Lin{P}RandomRange", f"{pc(min(r))} to {pc(max(r))}"); put(f"Lin{P}Gap", one(100 * (acc["vjepa", part] - acc["tribe", part])))
        put(f"Lin{P}GapRandom", one(100 * (np.mean(r) - acc["tribe", part])))
        for j, kind in enumerate(KINDS):
            for a in ("tribe", "vjepa"): put(f"Lin{P}{S[a]}{kind.title()}", int(dev_right(a, part)[labels(60) == j].sum()))
    for a in ("tribe", "vjepa", "random0"): f = np.load(RESULTS / f"e1/fit-{a}.npz"); put(f"LinC{S[a]}", f"{float(f['C']):g}"); put(f"LinCv{S[a]}", pc(f["cv"].max()))
    c = [float(np.load(RESULTS / f"e1/fit-{a}.npz")["C"]) for a in RANDOM]; put("LinCRandomLow", f"{min(c):g}"); put("LinCRandomHigh", f"{max(c):,g}")
    put("LinWorstGap", f"{max(float(np.load(RESULTS / f'e1/fit-{a}.npz')['gap']) for a in SETS) * 1e3:.2f}")
    ch = js(RESULTS / "choices-e2.json"); pretty = {"standard": "standardised", "white": "whitened", "short": "1,500 steps", "long": "up to 30,000 steps"}
    for a in ("tribe", "vjepa", "random0"):
        o = choose(a, "standard", "short", 3e-4); put(f"Orig{S[a]}Shift", pc(np.mean([v["shift"] for v in o]))); put(f"Orig{S[a]}Same", pc(np.mean([v["dev"] for v in o])))
        for k, v in ch[a]["cells"].items(): w = "".join(q.title() for q in k.split()); put(f"Tune{S[a]}{w}", pc(v["shift"])); put(f"Tune{S[a]}{w}Rate", r"$%g\times10^{-4}$" % (v["rate"] * 1e4))
        b = ch[a]["best"]; put(f"Tune{S[a]}Best", pc(ch[a]["cells"][b]["shift"])); put(f"Tune{S[a]}Recipe", ", ".join(pretty[q] for q in b.split()))
    for st in [*STAGES, "cortex"]:
        n = "Depth" + {"projection": "Projection", "output": "Output", "cortex": "Cortex"}.get(st, "Block" + ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight"][int(st[-1])] if st.startswith("block") else ""); t = describe(f"layers-tribe-{st}")
        for p, P in (("dev", "Same"), ("shift", "Shift")):
            put(f"{n}Tribe{P}", pc(t[p]))
            if st != "cortex": r = [describe(f"layers-{a}-{st}")[p] for a in RANDOM]; put(f"{n}Random{P}", pc(np.mean(r))); put(f"{n}Random{P}Range", f"{pc(min(r))} to {pc(max(r))}")
    b = [describe(f"layers-tribe-block{i}") for i in range(1, 9)]
    for p, P in (("dev", "Same"), ("shift", "Shift")): put(f"DepthBlocks{P}Low", pc(min(v[p] for v in b))); put(f"DepthBlocks{P}High", pc(max(v[p] for v in b)))
    for a in ("tribe", "vjepa", "random0"):
        for d in DIMS: v = describe(f"pcs-{a}-{d}"); put(f"Pc{S[a]}{WORD[d]}Shift", pc(v["shift"])); put(f"Pc{S[a]}{WORD[d]}Same", pc(v["dev"]))
    for how, H in (("raw", "Raw"), ("standardised", "Std")):
        for a in (*SETS[:2], "random"):
            r = [describe(f"rank-{q}")[how] for q in (RANDOM if a == "random" else [a])]
            for key, K, form in (("participation_ratio", "Pr", "{:.1f}"), ("directions_90", "Ninety", "{:.0f}"), ("directions_99", "NinetyNine", "{:.0f}"), ("entropy_rank_variance", "Entropy", "{:.1f}"), ("entropy_rank_singular", "RankMe", "{:.0f}"), ("stable_rank", "Stable", "{:.1f}")):
                v = [q[key] for q in r]; lo, hi = form.format(min(v)), form.format(max(v)); put(f"Rank{H}{S[a]}{K}", lo if lo == hi else f"{lo} to {hi}")
    for a in (*SETS[:2], "random"): v = [100 * describe(f"rank-{q}")["share_of_variance_around_the_mean"] for q in (RANDOM if a == "random" else [a])]; lo, hi = f"{min(v):.2f}", f"{max(v):.2f}"; put(f"RankShare{S[a]}", lo if lo == hi else f"{lo} to {hi}")
    neg = lambda v: "$" + f"{v:.2f}".replace("-0.00", "0.00") + "$"
    for k in ("ball", "toy"):
        for t in ("distance", "offset", "size"):
            for p, P in (("cv", "Cv"), ("dev", "Same"), ("shift", "Shift")):
                for a in ("tribe", "vjepa"): put(f"Ridge{S[a]}{k.title()}{t.title()}{P}", neg(describe(f"ridge-{a}")[f"{k} {t}"][p]))
                put(f"RidgeRandom{k.title()}{t.title()}{P}", neg(np.median([describe(f"ridge-{a}")[f"{k} {t}"][p] for a in RANDOM])))
    few = {(a, n): max(js(RESULTS / f"e3/choose-{a}-{n}.json")["shift"]) for a in SETS for n in SIZES}; c = js(RESULTS / "choices-e3.json")
    for n in SIZES:
        for a in ("tribe", "vjepa"): put(f"FewDev{S[a]}{WORD[n]}", pc(few[a, n])); put(f"FewC{S[a]}{WORD[n]}", f"$10^{{{round(np.log10(c[a][str(n)]))}}}$")
        r = [few[a, n] for a in RANDOM]; put(f"FewDevRandom{WORD[n]}", pc(np.mean(r))); put(f"FewDevRandom{WORD[n]}Range", f"{pc(min(r))} to {pc(max(r))}")
    s = js(RESULTS / "check-same.json"); put("MachineRooms", len(s["rooms"])); put("MachineVjepa", pc(s["vjepa"]["as_share_of_the_spread_between_rooms"])); put("MachineTribe", pc(s["tribe"]["as_share_of_the_spread_between_rooms"]))
    m = js(RESULTS / "summary.json").get("rooms", {}); put("ShiftOutside", m["shift"]["outside"]); put("ShiftFell", m["shift"]["fell"])


def fresh():
    """The names are the same with and without the data, so the text compiles either way."""
    T = js(RESULTS / "summary.json") if FRESH else {}; ok = lambda *p: FRESH and all((RESULTS / q).exists() for q in p)
    for k, name in (("E1", "FreshMain"), ("E1 random", "FreshRandom"), ("E3", "FreshFew"), ("E3 random", "FreshFewRandom"), ("E4", "FreshDrop")):
        if k in T: put(name, sign(T[k]["points"])); put(name + "Size", one(abs(T[k]["points"]))); put(name + "Ci", ci(T[k])); put(name + "To", to(T[k]))
        else: wait(name); wait(name + "Size"); wait(name + "Ci"); wait(name + "To")
    for n in SIZES:
        k, name = f"E3 at {n}", f"FreshFewAt{WORD[n]}"
        if k in T: put(name, sign(T[k]["points"])); put(name + "Size", one(abs(T[k]["points"]))); put(name + "Ci", ci(T[k]))
        else: wait(name); wait(name + "Size"); wait(name + "Ci")
    for k, name in (("E1", "FreshMainVerdict"), ("E3", "FreshFewVerdict"), ("E4", "FreshDropVerdict")): put(name, T[k]["verdict"]) if k in T else wait(name)
    put("FreshMainSeedCi", ci(T["E1"]["by_seed_group"])) if "E1" in T else wait("FreshMainSeedCi")
    for k, name in (("original", "FreshOrigGap"), ("tuned", "FreshTunedGap"), ("change", "FreshGapChange")):
        if "E2" in T: put(name, sign(T["E2"][k]["points"])); put(name + "Size", one(abs(T["E2"][k]["points"]))); put(name + "Ci", ci(T["E2"][k])); put(name + "To", to(T["E2"][k]))
        else: wait(name); wait(name + "Size"); wait(name + "Ci"); wait(name + "To")
    e = T.get("E2", {}).get("left", {}); put("FreshShare", f"{e['share']:.2f}") if e.get("share") is not None else wait("FreshShare"); put("FreshShareCi", f"[{e['low']:.2f}, {e['high']:.2f}]") if e.get("share") is not None else wait("FreshShareCi")
    r = T.get("rooms", {}).get("test"); put("FreshOutside", r["outside"]) if r else wait("FreshOutside"); put("FreshFell", r["fell"]) if r else wait("FreshFell")
    names = [f"Lin{a}{x}" for a in ("Tribe", "Vjepa", "Random") for x in ("", "Ci", *(k.title() for k in KINDS), "Clean", "Corrupt", "Loss")]
    if ok(*(f"e1/test-{a}.npz" for a in SETS)):
        y = labels(200); at = np.concatenate([np.arange(100) + 200 * k for k in range(5)]); d = {a: np.load(RESULTS / f"e1/test-{a}.npz") for a in SETS}; good = {a: d[a]["test"] == y for a in SETS}; bad = {a: d[a]["corrupt"] == labels(100) for a in SETS}
        for a, A in (("tribe", "Tribe"), ("vjepa", "Vjepa"), ("random", "Random")):
            q = RANDOM if a == "random" else [a]; G, B = np.mean([good[i] for i in q], 0), np.mean([bad[i] for i in q], 0); put(f"FreshLin{A}", pc(G.mean()))
            if a == "random": v = [good[i].mean() for i in q]; put("FreshLinRandomCi", f"{pc(min(v))} to {pc(max(v))}")
            else: lo, hi = wilson(G.sum(), len(G)); put(f"FreshLin{A}Ci", f"{one(lo)} to {one(hi)}")
            for j, k in enumerate(KINDS): put(f"FreshLin{A}{k.title()}", pc(G[y == j].mean()))
            put(f"FreshLin{A}Clean", pc(G[at].mean())); put(f"FreshLin{A}Corrupt", pc(B.mean())); put(f"FreshLin{A}Loss", one(100 * (G[at].mean() - B.mean())))
        v = [100 * bad[i].mean() for i in RANDOM]; put("FreshLinRandomCorruptRange", f"{one(min(v))} to {one(max(v))}"); v = [100 * (good[i][at].mean() - bad[i].mean()) for i in RANDOM]; put("FreshLinRandomLossRange", f"{one(min(v))} to {one(max(v))}")
        v = [100 * (good[i].mean() - good["tribe"].mean()) for i in RANDOM]; put("FreshRandomNearest", one(min(v))); put("FreshRandomFarthest", one(max(v))); put("FreshRoom", one(100 - 100 * good["vjepa"].mean()))
        put("FreshWallRobotMost", one(max(abs(100 * (good["tribe"][y == j].mean() - good["vjepa"][y == j].mean())) for j in (2, 3))))
    else: [wait("Fresh" + n) for n in (*names, "LinRandomCorruptRange", "LinRandomLossRange", "RandomNearest", "RandomFarthest", "Room", "WallRobotMost")]
    cells = ("original", "standard-short", "standard-long", "white-short", "white-long"); ch = js(RESULTS / "choices-e2.json")
    for a in ("tribe", "vjepa", "random0"):
        got = {}
        for c in cells:
            p = [f"e2/test-{a}-{c}-s{i}.npz" for i in range(5)]; n = f"FreshMlp{S[a]}{''.join(q.title() for q in c.split('-'))}"
            if ok(*p): got[c] = np.mean([np.load(RESULTS / q)["test"] == labels(200) for q in p]); put(n, pc(got[c]))
            else: wait(n)
        b = ch[a]["best"].replace(" ", "-"); put(f"FreshMlp{S[a]}Best", pc(got[b])) if b in got else wait(f"FreshMlp{S[a]}Best")
        if b in got and a != "random0": put(f"FreshMlp{S[a]}Move", one(abs(100 * (got[b] - got["original"]))))
        elif a != "random0": wait(f"FreshMlp{S[a]}Move")
    for n in SIZES:
        for a in ("tribe", "vjepa", "random"):
            p = [f"e3/test-{q}-{n}.npz" for q in (RANDOM if a == "random" else [a])]; k = f"FreshFew{S[a]}{WORD[n]}"; put(k, pc(np.mean([np.load(RESULTS / q)["right"].mean() for q in p]))) if ok(*p) else wait(k)


def second():
    """RULE-2.md: the second fresh test (E5). Reads results/e5, scores nothing."""
    ch = js(RESULTS / "e5/choices.json"); assert ch["vjepa"]["chosen"] == "standardised" and all(ch[a]["chosen"] == "white" for a in SETS if a != "vjepa")
    P = js(PAPER / "posthoc.json")["development"]; assert all(abs(ch[a]["right_white"] / 1500 - P[a]["inside"]["cv"]) < 1e-9 and abs(ch[a]["right_standardised"] / 1500 - P[a]["standardised"]["cv"]) < 1e-9 for a in SETS)      # the check already held these scores
    put("SecEndOfGrid", {8: "eight"}[sum(ch[a]["C_white"] == 1e-4 for a in RANDOM)]); d = sorted(ch[a]["right_white"] - ch[a]["right_standardised"] for a in RANDOM); put("SecLeastRooms", {1: "one"}[d[0]])
    path = RESULTS / "e5/summary.json"; T = js(path) if FRESH and path.exists() else None; got = {}
    for how, H in (("standardised", "Std"), ("chosen", "Own"), ("white", "White")):
        o = T[how] if T else None
        for a, A in (("tribe", "Tribe"), ("vjepa", "Vjepa")):
            for x, v in (("", o and pc(o["right"][a])), ("Ci", o and "{:.1f} to {:.1f}".format(*wilson(round(1000 * o["right"][a]), 1000))), *((k.title(), o and pc(o["kinds"][a][j])) for j, k in enumerate(KINDS))): put(f"Sec{H}{A}{x}", v) if o else wait(f"Sec{H}{A}{x}")
        v = [o["right"][a] for a in RANDOM] if o else None
        for x, w in (("", v and pc(np.mean(v))), ("Range", v and f"{pc(min(v))} to {pc(max(v))}")): put(f"Sec{H}Random{x}", w) if o else wait(f"Sec{H}Random{x}")
        for k, n in (("tribe_minus_vjepa", "Gap"), ("tribe_minus_random", "RandomGap")):
            i = o and o[k]
            for x, w in (("", i and sign(i["points"])), ("Size", i and one(abs(i["points"]))), ("Ci", i and ci(i)), ("To", i and to(i))): put(f"Sec{H}{n}{x}", w) if o else wait(f"Sec{H}{n}{x}")
        put(f"Sec{H}Word", o["word"]) if o else wait(f"Sec{H}Word")
    more = ("SecTribeRise", "SecRandomRise", "SecRandomAbove", "SecRandomOverVjepa", "SecRoom", "SecTribeFall", "SecVjepaFall", "SecVjepaWhiteLoss")
    if not T: [wait(k) for k in (*more, "SecOwnGapSeedCi")]; return
    ok = lambda a, k: (np.load(RESULTS / f"e5/test-{a}.npz")[k] == labels(200)).astype(float); g = (ok("tribe", "white") - ok("vjepa", "standardised")).reshape(5, 200).mean(0)      # stored answers, one row per kind, seeds in the same order
    i = np.random.default_rng(0).integers(200, size=(10_000, 200)); lo, hi = np.percentile(g[i].mean(1), (2.5, 97.5)) * 100; put("SecOwnGapSeedCi", ci(dict(low=lo, high=hi)))
    s, c = T["standardised"]["right"], T["chosen"]["right"]; n = {3: "three", 7: "seven"}
    for k, v in zip(more, (one(100 * (c["tribe"] - s["tribe"])), one(100 * np.mean([c[a] - s[a] for a in RANDOM])), n[sum(c[a] > c["tribe"] for a in RANDOM)], n[sum(c[a] > c["vjepa"] for a in RANDOM)], one(100 - 100 * c["vjepa"]),
        one(100 * (ch["tribe"]["right_white"] / 1500 - c["tribe"])), one(100 * (ch["vjepa"]["right_standardised"] / 1500 - c["vjepa"])), one(100 * (s["vjepa"] - T["white"]["right"]["vjepa"])))): put(k, v)


def posthoc():
    """Checks made after the fresh test, written by experiments/posthoc.py. The part on development rooms is always shown, the part on stored fresh answers only with --fresh."""
    P = js(PAPER / "posthoc.json"); D, F = P["development"], P["fresh"]; plain = lambda i, k: (put(k, one(abs(i["points"]))), put(k + "Diff", sign(i["points"]).replace("+0.0", "0.0")), put(k + "Ci", ci(i)), put(k + "To", to(i)))
    for how, H in (("inside", "White"), ("once", "Once")):
        for a, A in (("tribe", "Tribe"), ("vjepa", "Vjepa")): put(f"Post{H}{A}Cv", pc(D[a][how]["cv"])); put(f"Post{H}{A}Shift", pc(D[a][how]["shift"])); put(f"Post{H}{A}C", f"$10^{{{round(np.log10(D[a][how]['C']))}}}$")
        for q, Q in (("cv", "Cv"), ("shift", "Shift")): v = [D[a][how][q] for a in RANDOM]; put(f"Post{H}Random{Q}", pc(np.mean(v))); put(f"Post{H}Random{Q}Range", f"{pc(min(v))} to {pc(max(v))}")
    for a, A in (("tribe", "Tribe"), ("vjepa", "Vjepa")): put(f"PostPlain{A}Cv", pc(D[a]["standardised"]["cv"]))
    v = [D[a]["standardised"]["cv"] for a in RANDOM]; put("PostPlainRandomCv", pc(np.mean(v))); put("PostPlainRandomCvRange", f"{pc(min(v))} to {pc(max(v))}")
    assert D["tribe"]["better"] == "inside" and D["vjepa"]["better"] == "standardised"; plain(D["tribe - vjepa, both whitened"], "PostBoth"); plain(D["tribe - vjepa, better scaling of each"], "PostBetter")
    for k, n in (("E2, tribe tuned - random0 chosen", "PostRandomChosen"), ("E2, tribe tuned - random0 standard long", "PostRandomLong"), ("E2, tribe tuned - vjepa first", "PostVjepaFirst"), ("E4, drop of tribe - mean drop of random", "PostDropRandom")):
        if FRESH: plain(F[k], n)
        else: [wait(n + x) for x in ("", "Diff", "Ci", "To")]
    for i, v in enumerate(F["random0 starts"]): put("PostStart" + ["One", "Two", "Three", "Four", "Five"][i], pc(v)) if FRESH else wait("PostStart" + ["One", "Two", "Three", "Four", "Five"][i])
    o = F["rooms"]; put("RoomsBallOut", o["ball_outside"]); put("RoomsToyOut", o["toy_outside"]); put("RoomsTrainToyOut", o["train_toy_outside"]); put("RoomsNearest", f"{o['nearest']:.2f}"); put("RoomsFarthest", f"{o['farthest']:.2f}"); put("RoomsWidest", f"{o['widest']:.2f}"); put("RoomsWider", f"{100 * o['wider_than_setting']:.0f}")


first_experiment(); development(); fresh(); second(); posthoc()
out = (OUT / "numbers.tex") if OUT != HERE else PAPER / "numbers.tex"
out.write_text("% Written by figures/numbers.py. Do not edit by hand.\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()))
print(len(M), "numbers,", len(WAIT), "pending ->", out)
