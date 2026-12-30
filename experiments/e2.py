"""E2, the first MLP reader, trained fairly.

    $PY -B e2.py choose [workers]                 16 recipes x 2 starts per feature set on shifted development -> results/e2/choose-*.json, results/choices-e2.json
    $PY -B e2.py test [workers] --fresh-test      the original recipe and the best learning rate of each of the 4 input x length cells, 5 starts -> results/e2/test-*.npz

The network and the loss are brain-lab/lab/score.py's own; `train` is its loop with the learning rate, the length and the patience set free. The old development rooms pick the checkpoint, as they did
there; the shifted development rooms only pick the recipe. Feature sets: tribe, vjepa and random0. --smoke cuts the long runs to 3,000 steps and marks the choices as not usable; it needs BRAIN_RESULTS set to a folder of its own.
"""
import itertools, sys
import common as c
import numpy as np

SETS, INPUTS, LENGTHS, RATES = ("tribe", "vjepa", "random0"), ("standard", "white"), dict(short=(1500, None), long=(30_000, 3_000)), (1e-4, 3e-4, 1e-3, 3e-3)
ORIGINAL = ("standard", "short", 3e-4)


def train(x, y, dx, dy, seed, rate=3e-4, steps=1500, patience=None, device="cpu"):
    """score.train, step for step (same draws for the same seed and device), plus rate and patience. -> network, best step, steps run"""
    import score, torch
    torch.set_num_threads(1); torch.manual_seed(seed); x, y, dx, dy = (torch.as_tensor(v, device=device) for v in (x, y, dx, dy)); net = score.Sparrow(x.shape[1]).to(device); net.mid[:], net.spread[:] = x.mean(0), x.std(0) + 1e-6
    opt = torch.optim.AdamW(net.parameters(), rate, weight_decay=.05); best = (float("inf"), None, 0); loss = torch.nn.functional.cross_entropy
    for i in range(steps):
        net.train(); j = torch.randint(len(x), (128,), device=device); l = loss(net(x[j]), y[j], label_smoothing=.05); opt.zero_grad(); l.backward(); opt.step()
        if i % 25 == 24:
            net.eval()
            with torch.no_grad(): v = float(loss(net(dx), dy))
            if v < best[0]: best = (v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}, i + 1)
            if patience and i + 1 - best[2] >= patience: break
    if best[1] is None: raise RuntimeError("the loss was never a number")
    net.load_state_dict(best[1]); return net.eval(), best[2], i + 1


def inputs(name, how, parts):
    """standard: as it is, the network standardises. white: standardised, then rotated and scaled so that every direction of the training rooms has variance 1. Directions with less than 1e-6 of the largest variance are left out."""
    x = {p: c.features(name, p) for p in ("train", *parts)}
    if how == "white":
        mid, s = x["train"].mean(0), x["train"].std(0) + 1e-6; z = (x["train"] - mid) / s; u, e, v = np.linalg.svd(z, full_matrices=False); keep = e ** 2 > 1e-6 * e[0] ** 2; turn = v[keep].T / e[keep] * np.sqrt(len(z)); x = {p: (a - mid) / s @ turn for p, a in x.items()}
    return {p: a.astype(np.float32) for p, a in x.items()}


def fit(name, how, length, rate, seed, parts, smoke=False):
    import torch
    x = inputs(name, how, {"dev", *parts}); steps, patience = LENGTHS[length]
    if smoke: steps, patience = min(steps, 3000), patience and 500
    net, at, ran = train(x["train"], c.labels("train"), x["dev"], c.labels("dev"), seed, rate, steps, patience)
    with torch.no_grad(): return {p: net(torch.as_tensor(x[p])).double().numpy() for p in {"dev", *parts}}, at, ran


def choose(path, name, how, length, rate, seed, smoke):
    out, at, ran = fit(name, how, length, rate, seed, ["shift"], smoke); y = c.labels("shift"); a = out["shift"]; a = a - a.max(1, keepdims=True); p = a - np.log(np.exp(a).sum(1, keepdims=True))
    c.write_json(path, dict(set=name, input=how, length=length, rate=rate, seed=seed, shift=float((a.argmax(1) == y).mean()), shift_loss=float(-p[np.arange(len(y)), y].mean()), dev=float((out["dev"].argmax(1) == c.labels("dev")).mean()), best_step=at, steps_run=ran))


def decide(smoke):
    """Per feature set: the best rate in each cell and the best cell, by mean accuracy on shifted development; ties go to the lower loss."""
    out = dict(smoke=smoke)
    for s in SETS:
        cells = {}
        for how, length in itertools.product(INPUTS, LENGTHS):
            rows = []
            for r in RATES: g = [c.read_json(c.OUT / f"e2/choose-{s}-{how}-{length}-{r:g}-s{i}.json") for i in (100, 101)]; rows.append((round(np.mean([v["shift"] for v in g]), 9), -np.mean([v["shift_loss"] for v in g]), r))
            best = max(rows); cells[f"{how} {length}"] = dict(input=how, length=length, rate=best[2], shift=float(best[0]), shift_loss=float(-best[1]))
        out[s] = dict(cells=cells, best=max(cells, key=lambda k: (cells[k]["shift"], -cells[k]["shift_loss"])))
        print(s, out[s]["best"], cells[out[s]["best"]])
    c.write_json(c.OUT / "choices-e2.json", out)


def test(path, name, how, length, rate, seed):
    out, at, ran = fit(name, how, length, rate, seed, ["test"]); c.write(path, test=out["test"].argmax(1), dev=out["dev"].argmax(1), best_step=at, steps_run=ran, rate=rate)


if __name__ == "__main__":
    phase, workers, smoke = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 3, "--smoke" in sys.argv
    if phase == "choose":
        c.smoke_apart(smoke)
        if (c.OUT / "choices-e2.json").exists(): raise SystemExit("The choices are made already.")
        c.run({c.OUT / f"e2/choose-{s}-{h}-{l}-{r:g}-s{i}.json": (s, h, l, r, i, smoke) for l in LENGTHS for s in SETS for h in INPUTS for r in RATES for i in (100, 101)}, choose, workers); decide(smoke)
    elif phase == "test":
        ch = c.need_choices()[0]
        if "--fresh-test" not in sys.argv: raise SystemExit("This scores the fresh test. Commit the choices, then add --fresh-test.")
        jobs = {c.OUT / f"e2/test-{s}-original-s{i}.npz": (s, *ORIGINAL, i) for s in SETS for i in range(5)}
        for s in SETS:
            for v in ch[s]["cells"].values(): jobs |= {c.OUT / f"e2/test-{s}-{v['input']}-{v['length']}-s{i}.npz": (s, v["input"], v["length"], v["rate"], i) for i in range(5)}
        c.run(jobs, test, workers)
