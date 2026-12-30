"""Record rooms exactly as brain-lab/lab/record.py did, and keep the held look only (16 frames over the last 4 s).

    $PY -B make_rooms.py check [n]            n old development rooms per kind, compared with the cached arrays
    $PY -B make_rooms.py pictures             two example rooms at several corruption levels -> data/corrupt-levels.png
    $PY -B make_rooms.py truth [workers]      distance, offset and size of the train, dev and shift balls and toys (the same physics again, no film)
    $PY -B make_rooms.py devmac [workers]     all 300 old development rooms once more on this machine
    $PY -B make_rooms.py shift [workers]      shifted development, 300 rooms
    $PY -B make_rooms.py test [workers] --fresh-test     the fresh test, 1,000 rooms, and the corrupted copy of 500 of them

One file per 20 rooms in data/rooms/; finished files are skipped. `workers` render, one more process runs V-JEPA 2 on the GPU.
"""
import io, sys, time
import common as c
import numpy as np

BLUR, NOISE = 2.5, 40.              # The corrupted copy. Chosen by eye on two example pictures, before any score: see `corrupt`
BLOCK = 20


def corrupt(raw, gain, seed, kind, blur=BLUR, noise=NOISE):
    """raw: the generator's frames after its own slight mix with the frame before, still without gain and noise. Then blur in the picture (Gaussian, sigma in pixels), and the generator's own order: gain, pixel noise (sd in grey levels; the generator uses up to 6), clip."""
    from scipy.ndimage import gaussian_filter
    r = np.random.default_rng([seed, c.KINDS.index(kind), 77]); x = gaussian_filter(raw.astype(np.float32), (0, blur, blur, 0)) * gain
    return np.clip(x + r.normal(0, noise, x.shape), 0, 255).astype(np.uint8)


def room(job):
    """-> 16 frames, the same 16 corrupted or None, thumbnail, fell, truth. truth: metres ahead, metres to the left (both in the duck's own frame), metres from the camera, visible pixels, pixels in the whole tall picture (the camera sees 456 rows and the generator keeps the middle 256, so near things are often cut off)."""
    import mujoco, world as W
    from PIL import Image
    kind, seed, split, film, raws = job              # raws: None, or (blur, noise) for a corrupted copy

    if not hasattr(mujoco.Renderer, "raw"):        # the generator's renderer, but it remembers its last picture
        class Keep(mujoco.Renderer):
            raw = None
            def render(self, *a, **k): self.raw = super().render(*a, **k); return self.raw
        mujoco.Renderer = Keep
    w = W.World(kind, seed, split); keep = []; see = w.see
    def watch(): f = see(); keep.append(w.last); return f          # `see` makes a new array each time, so no copy is needed
    if raws: w.see = watch
    if not film: w.see = lambda: np.zeros(1)
    f = w.first_look(); w.see = see; truth = np.full(5, np.nan)
    if kind in ("ball", "toy"):
        at = w.duck.data.geom_xpos[w.thing]; x, y, h = w.pose(); dx, dy = at[0] - x, at[1] - y
        if not film: w.see()                       # makes the renderer
        w.renderer.enable_segmentation_rendering(); w.last = None; w.see(); s = w.renderer.raw; seen = (s[..., 0] == w.thing) & (s[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        truth = np.array([np.cos(h) * dx + np.sin(h) * dy, -np.sin(h) * dx + np.cos(h) * dy, np.linalg.norm(at - w.eye()[0]), seen[100:100 + W.SIZE].sum(), seen.sum()], float)
    fell, gain = w.fell, w.gain; w.close()
    if not film: return None, None, b"", fell, truth, gain
    b = io.BytesIO(); Image.fromarray(f[-8]).save(b, "JPEG", quality=80); pick = np.linspace(0, 64, 17)[1:].round().astype(int) - 1
    return f[pick], corrupt(np.stack(keep)[pick], gain, seed, kind, *raws) if raws else None, b.getvalue(), fell, truth, gain


def record(part, workers, limit=None):
    import multiprocessing as mp, eyes
    from concurrent.futures import ProcessPoolExecutor
    split, first, n = c.PARTS[part]; E = eyes.Eyes(); t0 = time.time(); done = 0; look = 0.
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        plan = []
        for kind in c.KINDS:
            for b in range(0, n if limit is None else limit, BLOCK):
                p = c.DATA / "rooms" / f"{part}-{kind}-{b:03d}.npz"; twice = part == "test" and b < c.CORRUPT_PER_KIND
                if not p.exists(): plan.append((p, kind, [first + i for i in range(b, min(b + BLOCK, n))], twice))
        jobs = [(kind, s, split, True, (BLUR, NOISE) if twice else None) for _, kind, ss, twice in plan for s in ss]; ahead = {}; sent = 0
        def get(i):                                # keep only a few rooms waiting, so that the pictures do not fill the memory
            nonlocal sent
            while sent < min(len(jobs), i + 3 * workers): ahead[sent] = pool.submit(room, jobs[sent]); sent += 1
            return ahead.pop(i).result()
        i = 0
        for p, kind, ss, twice in plan:
            held, bad, thumb, fell, truth = [], [], [], [], []
            for s in ss:
                f, worse, th, fe, tr, _ = get(i); i += 1; t = time.time(); held.append(E.look(f[None])[0])
                if twice: bad.append(E.look(worse[None])[0])
                assert np.isfinite(held[-1]).all() and (not twice or np.isfinite(bad[-1]).all()), (kind, s); look += time.time() - t; thumb.append(th); fell.append(fe); truth.append(tr)
            c.write(p, held=np.stack(held), corrupt=np.array(bad, np.float32), thumb=np.array([np.frombuffer(x, np.uint8) for x in thumb], object), fell=np.array(fell), truth=np.stack(truth), seed=np.array(ss), levels=np.array([BLUR, NOISE]))
            done += len(ss); print(p.stem, f"{done}/{len(jobs)} rooms, {time.time() - t0:.0f} s, V-JEPA {look:.0f} s", flush=True)


def truth(workers):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    for part in ("dev", "shift", "train"):
        p = c.DATA / f"truth-{part}.npy"; split, first, n = c.PARTS[part]; t = time.time()
        if p.exists(): continue
        out = np.full((5 * n, 5), np.nan)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            for k in range(2): out[k * n:(k + 1) * n] = [r[4] for r in pool.map(room, [(c.KINDS[k], first + i, split, False, None) for i in range(n)], chunksize=4)]
        p.parent.mkdir(exist_ok=True); np.save(p, out); print(p.name, f"{time.time() - t:.0f} s", flush=True)


def check(n):
    """Same picture, same numbers? The cached rooms were made on a rented Linux machine with an RTX 3090, these on this Mac."""
    import eyes, score
    from PIL import Image
    old = np.load(c.LAB / "data/dev.npz", allow_pickle=True); train = np.load(c.LAB / "data/train.npz")["many"][:, -1]; E = eyes.Eyes(); rows = []; new = []; at = []; times = []
    for k, kind in enumerate(c.KINDS):
        for i in range(n):
            j = k * 60 + i; t = time.time(); f, _, th, fell, tr, _ = room((kind, 40_000 + i, "train", True, None)); t1 = time.time(); x = E.look(f[None])[0]; times.append((t1 - t, time.time() - t1))
            a, b = (np.asarray(Image.open(io.BytesIO(v)), float) for v in (old["thumb"][j], th)); new.append(x); at.append(j)
            rows.append(dict(room=f"{kind} {40_000 + i}", same_jpeg=bool(old["thumb"][j] == th), picture_mean_abs=round(float(np.abs(a - b).mean()), 3)))
    new, was = np.stack(new), old["many"][at, -1]; brain = eyes.Brain(); T = lambda v: score.numbers(dict(many=v[:, None]), "tribe", "held", dict(tribe=brain)); out = dict(rooms=rows)
    for name, a, b, ref in (("vjepa", was, new, train), ("tribe", T(was), T(new), T(train))):
        s = ref.std(0) + 1e-6; e, d = (a - b) / s, (a - ref.mean(0)) / s
        out[name] = dict(standardised_rms_difference=float(np.sqrt((e ** 2).mean())), as_share_of_the_spread_between_rooms=float(np.sqrt((e ** 2).mean() / (d ** 2).mean())), worst_room=float(np.sqrt((e ** 2).mean(1)).max()), lowest_correlation=float(min(np.corrcoef(p, q)[0, 1] for p, q in zip(d, d - e))))
    out["seconds"] = dict(render=float(np.mean([t[0] for t in times])), vjepa=float(np.mean([t[1] for t in times[1:]]))); c.write(c.DATA / "check.npz", new=new, at=np.array(at)); c.write_json(c.OUT / "check-same.json", out)
    for r in rows: print(r)
    for k in ("vjepa", "tribe", "seconds"): print(k, out[k])


def pictures():
    from PIL import Image
    levels = [(1.5, 20), (2.5, 40), (4., 60)]; page = Image.new("RGB", (260 * (len(levels) + 1), 520))
    for j, (kind, seed) in enumerate((("ball", 100_000), ("toy", 100_001))):
        for i, x in enumerate([room((kind, seed, "test", True, None))[0], *(room((kind, seed, "test", True, v))[1] for v in levels)]): page.paste(Image.fromarray(x[-1]), (260 * i, 260 * j))
    c.DATA.mkdir(exist_ok=True); page.save(c.DATA / "corrupt-levels.png"); print("clean, then blur and noise", levels)


if __name__ == "__main__":
    a = [v for v in sys.argv[1:] if not v.startswith("-")]; number = lambda d: int(a[1]) if len(a) > 1 else d
    if a[0] == "check": check(number(3))
    elif a[0] == "pictures": pictures()
    elif a[0] == "truth": truth(number(6))
    elif a[0] in ("shift", "devmac"): record(a[0], number(4))
    elif a[0] == "test":
        c.need_choices()
        if "--fresh-test" not in sys.argv: raise SystemExit("This builds the fresh test. Commit the choices, then add --fresh-test.")
        record("test", number(4))
