# Do brain-predictive video features help a robot choose what to do?

Code, analysis plans, stored answers and paper source for the study by Vivek Raja P S. Everything here is simulated.

TRIBE v2 is a public model by Meta that predicts human brain responses (fMRI) to video, sound and language. Its reduced version, TRIBE v2 mini, takes in features from the video model V-JEPA 2 and turns them into its own. We ask whether those features help a small simulated biped, MicroDuck, choose one of five skills (kick, pick up, turn, wait, walk) from a 4 s clip recorded by its head camera. Two controls go with it: the V-JEPA 2 features that the model takes in, and the same network with random weights.

**Paper:** [paper/main.pdf](paper/main.pdf). **Interactive pilot:** [open the demonstration](https://vivek0712.github.io/microduck-brain-lab/) ([code](https://github.com/Vivek0712/microduck-brain-lab)).

## Main results

Percent correct of 1,000 new rooms per test, linear classifier. Differences are paired, in points, with 95% bootstrap intervals over rooms.

| Test | Normalization of the features | TRIBE v2 mini | V-JEPA 2 | Random weights, mean of 10 | TRIBE minus V-JEPA 2 | TRIBE minus random |
|---|---|---|---|---|---|---|
| Main test | standardized for all | 88.3 | 97.8 | 93.8 | -9.5 [-11.4, -7.7] | -5.5 [-7.3, -3.7] |
| Follow-up test, same classifiers (descriptive) | standardized for all | 86.6 | 96.2 | 93.2 | -9.6 [-11.6, -7.7] | -6.6 [-8.4, -4.8] |
| **Follow-up test (planned)** | selected for each feature set | 95.2 | 96.2 | 95.7 | **-1.0 [-2.3, +0.3]** | -0.5 [-2.0, +0.9] |

- The large loss came mostly from how the features were normalized for the classifier. With the normalization selected inside the training rooms, the two feature sets are practically equal under the analysis plan's margin of 3 points.
- With this classifier we find no evidence of a benefit or of a loss from the brain-predictive training.
- One gap is not explained: small nonlinear networks tuned for each feature set give -3.0 points [-4.0, -2.0].
- Losses with few examples (-3.0 [-4.2, -1.7]) and under blur and noise (accuracy falls by 14.8 points more, [+9.6, +20.0]) were measured with standardized features only, and may also come from the normalization.

**Read these with care.** The second analysis plan was written after the main result and after a check on development rooms that suggested its outcome. V-JEPA 2 is close to the ceiling, so a gain of 3 points was out of reach in practice. The results cover the reduced model, video only, eight identical time steps, simulated pictures and five easily separated situations. The paper lists the other limits.

## Layout

| Path | Content |
|---|---|
| `RULE.md` | first analysis plan: main test and the three secondary tests, as committed before any of their test rooms existed |
| `RULE-2.md` | second analysis plan: follow-up test, as committed before any of its rooms existed |
| `experiments/` | rooms, features, classifiers, tests and analysis |
| `results/` | choices, fitted linear classifiers, stored answers for every test room, summaries |
| `paper/` | LaTeX source, and the scripts that write every number and figure from `results/` |
| `docs/reproduce.md` | versions, hardware, seeds and all commands |
| `docs/corrections.md` | what the code settled beyond the analysis plans, corrections, and what was added after a test |
| `docs/more-results.md` | tables that are not in the paper |

The two analysis plans are word for word and are not edited. They were not deposited in an external registry; the commit history is the only record of their order.

## Names in the paper and in the files

| Paper | Files and analysis plans |
|---|---|
| pilot experiment | "the first experiment"; code, analysis plan (`docs/RULE-1.md`) and results are in [microduck-brain-lab](https://github.com/Vivek0712/microduck-brain-lab) |
| first analysis plan | `RULE.md` |
| main test | E1: `e1.py`, `results/e1/` |
| tuned-MLP test | E2: `e2.py`, `results/e2/`, `results/choices-e2.json` |
| few-shot test | E3: `e3.py`, `results/e3/`, `results/choices-e3.json` |
| corruption test | E4: part of `e1.py`; the `corrupt` answers in `results/e1/test-*.npz` |
| second analysis plan | `RULE-2.md` |
| follow-up test with selected normalization | E5: `e5.py`, `results/e5/` |
| post hoc analysis on whitened features | `posthoc.py`, `paper/posthoc.json` |
| main-test rooms, follow-up rooms | parts `test` ("fresh test") and `test2` |
| random networks | `random0` to `random9`; the pilot and the tuned-MLP test use `random0` only |
| second robot, clear floor | kinds `duck` and `clear` |
| classifier, linear classifier, kNN | "reader", "linear reader", "nearest" |
| normalization, standardized, whitened | "scaling", `standardised` or `standard`, `white` |
| class, training or shifted appearance, repeated clip | "kind", training or test "looks", one look "held" |

`microduck-brain-lab` has a `RULE-2.md` of its own, about the robot's movement. It is unrelated to the one here.

## Rebuild the paper from the stored results

This scores nothing. It needs [Tectonic](https://tectonic-typesetting.github.io), Python 3.12 and a checkout of the pilot repository.

```sh
git clone https://github.com/Vivek0712/brain-features-robot
git clone https://github.com/Vivek0712/microduck-brain-lab
cd brain-features-robot
python3.12 -m venv .venv
.venv/bin/pip install numpy==2.2.6 matplotlib pillow
BRAIN_LAB="$PWD/../microduck-brain-lab" PY="$PWD/.venv/bin/python" sh paper/make.sh --fresh
```

Three figures show room pictures, which are not stored here. Without them the committed figures are kept. [docs/reproduce.md](docs/reproduce.md) has the commands for the pictures and for a full run.

## Licenses

- **Code and text of this repository:** [MIT](LICENSE), Copyright (c) 2026 Vivek Raja P S, unless stated otherwise below.
- **TRIBE v2 mini:** [CC BY-NC 4.0](https://huggingface.co/facebook/tribev2-mini), so no commercial use. The weights are not copied here. `results/` holds classifiers fitted to its features and answers computed from them; please keep to the same terms when you use those.
- **V-JEPA 2 ViT-L:** [MIT](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256). The weights are not copied here.
- **Pictures that show the robot** (`paper/figures/rooms.pdf`, and that figure in `paper/main.pdf`): robot shapes by [Pollen Robotics](https://github.com/pollen-robotics/microduck_rl), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), rendered in simulation with our own shell colors. The pictures are under the same license.

## Thanks

To the authors of [TRIBE v2](https://arxiv.org/abs/2605.04326) and [V-JEPA 2](https://arxiv.org/abs/2506.09985), to [Pollen Robotics](https://github.com/pollen-robotics/microduck) for the open MicroDuck, to Rajmeet Singh and Bater Makhabel for [their study on the same robot](https://arxiv.org/abs/2611.39991), to Cagatay Cali for [Quack](https://github.com/cagataycali/quack-the-microduck), to the authors of the [servo friction models](https://arxiv.org/abs/2410.08650), and to the developers of [MuJoCo](https://mujoco.org). None of them took part in this study or endorsed it.

Claude Opus 5.6 (Anthropic) was used throughout, under the author's direction: it proposed experiments and drafted the analysis plans, wrote most of the code, ran the experiments and analyses, audited the pilot, searched the literature, and drafted, revised and reviewed the text. The author takes full responsibility for the content.

## How to cite

```bibtex
@misc{raja2026brainfeatures,
  title        = {Do Brain-Predictive Video Features Help a Robot Choose What to Do?},
  author       = {{Raja P S}, Vivek},
  year         = {2026},
  howpublished = {\url{https://github.com/Vivek0712/brain-features-robot}}
}
```
