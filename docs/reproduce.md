# Reproduce

Names follow the files. The [README](../README.md) maps them to the names in the paper.

## Versions and hardware

| What | Version |
|---|---|
| TRIBE v2 mini | `facebook/tribev2-mini`, revision `f3463fd` |
| V-JEPA 2 ViT-L | `facebook/vjepa2-vitl-fpc64-256`, revision `b3c1679` |
| Walking policy and skills | `pollen-robotics/microduck-policies`, revision `9a27b7a` |
| Object detector (pilot only) | `pollen-robotics/microduck-object-detector`, main branch; the revision was not recorded |
| Quack | `cagataycali/quack-the-microduck`, commit `583ab98` |
| Software | Python 3.12, PyTorch 2.6.0, transformers 4.57.6, x-transformers 1.27.20, NumPy 2.2.6, MuJoCo 4.2.0, scikit-learn for the ridge regressions |

The pilot ran on one rented RTX 3090. Everything else ran on one laptop with an M4 Pro chip and 24 GB of memory. Training rooms come from the pilot, so they were rendered on the rented Linux machine, and the main and follow-up rooms on the laptop. `make_rooms.py devmac` renders the 300 development rooms again on the second machine to see what that changes.

## Seeds

| Rooms | First seed | Rooms per class |
|---|---|---|
| Training | 10,000 | 300 |
| Development | 40,000 | 60 |
| Pilot test | 50,000 | 100 |
| Pilot, runs with action | 60,000 | 40 |
| Shifted development | 100,000 | 60 |
| Main test | 110,000 | 200 |
| Follow-up test | 120,000 | 200 |

Random networks use seeds 0 to 9. MLP training runs use 0 to 4 for final fits, and 100 and 101 for choosing configurations.

## Paper only

`sh paper/make.sh --fresh` writes `paper/numbers.tex`, the figures and `paper/main.pdf` from the stored results. Without `--fresh`, no file of the main or follow-up test is opened and their numbers print as pending.

| Variable | Meaning |
|---|---|
| `BRAIN_LAB` | checkout of microduck-brain-lab (pilot code and results) |
| `PY` | Python with NumPy, Matplotlib and Pillow |

Three figures need room pictures: `corrupt.pdf` needs `make_rooms.py pictures`, `pipeline.pdf` and `rooms.pdf` need `make_rooms.py shift`, and `rooms.pdf` also needs the training rooms of the pilot. If they are missing, the committed figure is kept. `probe.pdf` and `fewdev.pdf` are drawn too but are not in the paper.

## Full run

The feature files and room pictures are too large for this repository (about 1.4 GB), so a full run makes them again. It needs the models from the table above, set up as microduck-brain-lab's `start.sh` does, and a Quack checkout.

```sh
export BRAIN_LAB=/path/to/microduck-brain-lab
export QUACK_REPO=/path/to/quack-the-microduck
PY=$BRAIN_LAB/.venv/bin/python

# training and development rooms of the pilot -> $BRAIN_LAB/data/
(cd "$BRAIN_LAB" && $PY lab/record.py train && $PY lab/record.py dev)

cd experiments
# before any test room: rooms, features, choices, fits
$PY -B make_rooms.py shift 3
$PY -B make_rooms.py devmac 3
$PY -B make_rooms.py truth 3
$PY -B make_rooms.py pictures
$PY -B features.py train dev devmac shift
$PY -B describe.py stages
$PY -B describe.py run 3
$PY -B e1.py fit 3
$PY -B e1.py dev
$PY -B e2.py choose 3
$PY -B e3.py choose 3
$PY -B analyse.py

# main test and secondary tests, once
$PY -B make_rooms.py test 3 --fresh-test
$PY -B features.py test corrupt
$PY -B e1.py test --fresh-test
$PY -B e2.py test 3 --fresh-test
$PY -B e3.py test 3 --fresh-test
$PY -B analyse.py
$PY -B posthoc.py

# follow-up test: fit, commit, then rooms and the one scoring
$PY -B e5.py fit
$PY -B e5.py rooms 3
$PY -B e5.py test
```

Finished files are skipped, so with the stored `results/` in place these commands compute nothing new. To recompute, set `BRAIN_RESULTS` and `BRAIN_DATA` to empty folders. The number after a command is the number of worker processes. We have not repeated the full run from a clean checkout.

## Guards

- `e1.py`, `e2.py`, `e3.py` and `make_rooms.py` refuse to touch the main test without `--fresh-test`, and the rooms are not made while a choice or a fitted linear classifier is missing.
- `e5.py rooms` stops while the second analysis plan, the code or the fits have uncommitted changes.

## Order of the work in the commit history

Commit titles, oldest first. They use the file names.

| Commit title | What it fixes |
|---|---|
| Research notes, audits and the rules for the new experiments, before any result | first analysis plan |
| Experiment code, reviewed, before any scoring | code, fitted linear classifiers and their development scores |
| Brain experiments: all choices made on development rooms, before the fresh test exists | MLP configurations and few-shot penalties |
| Fresh brain test scored once; ... | main and secondary tests |
| Brain paper reviewed and revised; rule 2 with its fitted readers, before any of its rooms exist | post hoc analysis, second analysis plan, code and fits of the follow-up test |
| Rule 2: fresh rooms scored once | follow-up test |

The times are those of a local repository.
