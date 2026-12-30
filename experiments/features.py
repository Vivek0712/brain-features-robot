"""Held looks -> the feature sets: vjepa, tribe, random0 to random9 (TRIBE's shape, library default weights, seeds 0 to 9; 0 is the first experiment's).

    $PY -B features.py train dev devmac shift       before the choices
    $PY -B features.py test corrupt                 after make_rooms.py test

One process on the GPU. Writes data/features/<part>-<set>.npy and skips what exists. TRIBE and its random twins run through brain-lab's own score.numbers.
"""
import sys, time
import common as c
import numpy as np


def held(part):
    if part in ("train", "dev"):
        d = np.load(c.LAB / f"data/{part}.npz"); assert (d["kind"] == c.labels(part)).all() and (d["seed"] == c.seeds(part)).all(); return d["many"][:, -1]
    base = "test" if part == "corrupt" else part; n = c.CORRUPT_PER_KIND if part == "corrupt" else c.PARTS[part][2]; d = [np.load(c.DATA / "rooms" / f"{base}-{k}-{b:03d}.npz", allow_pickle=True) for k in c.KINDS for b in range(0, n, 20)]
    assert (np.concatenate([x["seed"] for x in d]) == c.seeds(part)).all() and len({tuple(x["levels"]) for x in d}) == 1; return np.concatenate([x["corrupt" if part == "corrupt" else "held"] for x in d])


def truth(part):
    """The columns of make_rooms.room's truth; nan where the room has no ball or toy."""
    return np.load(c.DATA / f"truth-{part}.npy")


def brain(name):
    import eyes; return eyes.Brain(random=name != "tribe", seed=0 if name == "tribe" else int(name[6:]))


def stages(net, look, cortex=False):
    """What TRIBE holds after its input projection, after each of its 8 blocks (attention and feed-forward), and at the end (after the last norm): last of the 8 identical steps."""
    import torch
    out = {}
    with torch.inference_mode():
        for i in range(0, len(look), 64):
            n = net.net; x = torch.as_tensor(np.repeat(look[i:i + 64, None], 8, 1), dtype=torch.float32, device=net.device); v = n.projectors["video"](x); none = torch.zeros_like(v)
            h = n.combiner(torch.cat([v if k == "video" else none for k in n.feature_dims], -1)); h = h + n.time_pos_embed[:, :8]; end, mid = n.encoder(h, return_hiddens=True); assert len(mid.layer_hiddens) == 17
            got = {"projection": v, **{f"block {b}": mid.layer_hiddens[2 * b] for b in range(1, 9)}, "output": end}
            for k, t in got.items(): out.setdefault(k, []).append(t[:, -1].cpu().numpy())
            if cortex: out.setdefault("cortex", []).append(net.think(np.repeat(look[i:i + 64, None], 8, 1), True)[1])
    return {k: np.concatenate(v).astype(np.float64) for k, v in out.items()}


if __name__ == "__main__":
    import score
    (c.DATA / "features").mkdir(parents=True, exist_ok=True); looks = {p: held(p) for p in sys.argv[1:]}
    for name in c.SETS:
        t = time.time(); todo = [p for p in looks if not (c.DATA / "features" / f"{p}-{name}.npy").exists()]
        if not todo: continue
        brains = {} if name == "vjepa" else dict(tribe=brain(name))
        for p in todo:
            x = score.numbers(dict(many=looks[p][:, None]), "vjepa" if name == "vjepa" else "tribe", "held", brains); q = c.DATA / "features" / f".{p}-{name}.npy"; np.save(q, x); q.rename(q.with_name(q.name[1:]))
        print(name, todo, f"{time.time() - t:.0f} s", flush=True)
