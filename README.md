# Battery life: physics numbers vs a CNN

**Question.** From the last few discharge curves of a lithium-ion cell, how many cycles does it have left?

A *cycle* is one full charge and discharge. A *discharge curve* records how much charge (in amp-hours, Ah) has come out of the cell as its voltage falls from 3.6 V to 2.0 V. As a cell ages, this curve changes shape before the cell fails. I wanted to know whether a few numbers I chose from battery physics predict the remaining life as well as a neural network that reads the whole curves, when both are tested on cells they have never seen.

I chose the question, the five physics numbers, the test design and every decision recorded in this repository. Code written with Claude Code under my direction, verified by 93 automated tests.

This is v0.1. Numbers below come from `results/step6/results.md`.

## Data

- **Source.** Severson, K. A., Attia, P. M., Jin, N., Perkins, N., Jiang, B., Yang, Z., Chen, M. H., Aykol, M., Herring, P. K., Fraggedakis, D., Bazant, M. Z., Harris, S. J., Chueh, W. C. & Braatz, R. D. (2019). Data-driven prediction of battery cycle life before capacity degradation. *Nature Energy* 4, 383–391. https://doi.org/10.1038/s41560-019-0356-8
- **Copy used.** The processed MATR file from BatteryLife (Zenodo record 21149533, v12, file `MATR.zip`, md5 `83a1528858b9e1b7b6886757bb561669`), DOI https://doi.org/10.5281/zenodo.21149533. The record asks users to cite BatteryLife and the original papers: Tan, R. et al. (2025). BatteryLife: A Comprehensive Dataset and Benchmark for Battery Life Prediction. KDD 2025. https://doi.org/10.1145/3711896.3737372
- **Licence.** Recorded at download (10 Nov 2026): the Zenodo record states "Creative Commons Attribution 4.0 International" (`cc-by-4.0`); the original source, data.matr.io, labels the dataset "CC BY 4.0".
- **Not in this repository.** No raw or processed data is included. See *Reproduce* for the download.
- **Cells.** 124 commercial LiFePO4/graphite cells (18650 size, 1.1 Ah nominal) cycled at 30 °C with different fast-charging programs, in three batches.
  - **Development set: 83 cells** (batch 1: 41 cells; batch 2: 42 cells), 51,714 prediction points. All results below use only these cells.
  - **b2c40 excluded.** 186 of its 498 cycles fail my single-curve validity checks, and its remaining curves do not look like those of the other 42 batch 2 cells. The raw readings show a flickering voltage reading, a sensor fault rather than ageing. The rule for keeping or dropping it was written before I looked at the audit. Details: `config/v0_1_excluded_cells.json`.
  - **Batch 3 (40 cells) is sealed** as a final test. It has never been loaded. That test has not been run.
  - The processed file also holds a fourth batch of 45 cells from a later study (Attia et al. 2020, *Nature*). It is not used in v0.1 and was never opened.
- **Life label.** A cell's life ends at the first cycle where its capacity falls to 80% of nominal (0.88 Ah), as defined by BatteryLife. The target is the remaining life: label minus the current cycle.

## Method

**Windows.** A *window* is one prediction point: 10 discharge curves of one cell, taken every 5 cycles (cycles t, t−5, …, t−45), and the answer is how many cycles remain after cycle t. Each curve is used as a *difference curve*: the curve minus the same cell's early reference (the point-by-point median of cycles 6–10). Predictions start at cycle 60. A window that contains a curve failing the validity checks is skipped; nothing is repaired.

**The five physics numbers** (computed from the window only):
1. `capacity_now`: charge delivered in the latest cycle (Ah).
2. `fade_rate`: slope of a straight line through the 10 capacity values (Ah per cycle).
3. `spread`: log10 of the variance of the latest difference curve (how much the curve has changed shape).
4. `largest_drop`: the lowest point of the latest difference curve (Ah).
5. `spread_growth`: slope of a straight line through the 10 `spread` values.

**The five models.**
- **M1 No-skill:** always answers the average remaining life of the training windows. The floor.
- **M2 Capacity only:** a Random Forest (an average of 500 decision trees) on the 10 capacity values.
- **M3 Physics numbers:** the same Random Forest on the five physics numbers.
- **M4 CNN:** a small 1D convolutional neural network in PyTorch (14,865 weights). It reads the 10 difference curves (1,000 points each) and also gets the 10 capacity values and the five physics numbers.
- **M5 CNN without physics numbers:** M4 with the five physics numbers removed (an *ablation*: take one input out and see if the score changes).

**Exams.** Each exam is run with 5 *seeds* (5 different random splits).
- **Easy:** a random 20% of all windows is held back for testing. The same cells appear in training and test, so this exam leaks information.
- **Honest:** cells are split into 5 groups; each group is tested once on models trained without any of its cells (3 groups train, 1 group is used only to decide when the network stops training, 1 group tests). The headline exam.
- **Cross-batch, both ways:** train on batch 1 and test on batch 2, then the reverse.

**Score.** MAE (mean absolute error): the average size of the miss, in cycles. Every window counts once, so long-lived cells count for more. Each result is the mean ± standard deviation over the 5 seeds.

**Scoring plan written first.** I wrote and committed the scoring plan (`config/scoring_plan.md`) before any model was fitted or scored: commit `73dd41c` (16 Nov 2026, 13:47) and Amendment 1, commit `1475d79` (16 Nov 2026, 13:59). These commits are in my private development history. This public repository is a single snapshot, so the hashes cannot be checked here.

**Win rule.** Model A has a "clear advantage" over B only if, across the 5 seeds, the mean of A's MAE minus B's MAE is negative and larger in size than the standard deviation of those 5 differences; otherwise the verdict is "no clear difference".

## Results

**Honest exam** (unseen cells; MAE in cycles, mean ± spread over 5 seeds; 51,714 windows per seed):

| Model | MAE (cycles) |
|---|---|
| M1 No-skill | 275.8 ± 3.5 |
| M2 Capacity only (RF) | 154.3 ± 5.9 |
| M3 Physics numbers (RF) | 96.5 ± 10.0 |
| M4 CNN | 65.6 ± 11.2 |
| M5 CNN without physics numbers | 69.6 ± 15.6 |

**Pairwise verdicts, honest exam** (mean difference in cycles; seeds where the first model was lower):

| Pair | Mean difference | Seeds lower | Verdict |
|---|---|---|---|
| M4 vs M3 | −30.9 (sd 7.8) | 5/5 | clear advantage for M4 |
| M4 vs M2 | −88.7 (sd 7.3) | 5/5 | clear advantage for M4 |
| M4 vs M1 | −210.1 (sd 10.2) | 5/5 | clear advantage for M4 |
| M3 vs M2 | −57.8 (sd 5.3) | 5/5 | clear advantage for M3 |
| M2 vs M1 | −121.4 (sd 5.1) | 5/5 | clear advantage for M2 |

**Ablation.** M4 vs M5: −3.9 cycles (sd 5.0). M4 was lower in 5/5 seeds, but the difference is smaller than its spread: **no clear difference**. On this data the CNN does not clearly need the five physics numbers.

**Cross-batch** (MAE in cycles):

| Model | Train batch 1, test batch 2 | Train batch 2, test batch 1 |
|---|---|---|
| M1 No-skill | 319.2 ± 20.6 | 355.8 ± 0.8 |
| M2 Capacity only (RF) | 151.0 ± 9.6 | 260.6 ± 3.0 |
| M3 Physics numbers (RF) | 105.4 ± 3.1 | 253.8 ± 2.1 |
| M4 CNN | 63.6 ± 9.9 | 252.4 ± 6.6 |

Batch 1 → batch 2: clear advantage for M4 over M3 (−41.8, sd 10.8, 5/5). Batch 2 → batch 1: M4 vs M3 no clear difference (−1.5, sd 5.8, M4 lower 3/5).

**Easy exam** (leaky, for comparison): M3 27.3 ± 0.6 and M4 28.8 ± 1.8 cycles, no clear difference (M3 lower in 4/5 seeds). Every trained model scores much better here than on the honest exam (M3: 27.3 against 96.5), which shows how much a random window split overstates accuracy.

All tables, life stages (early, middle, late) and per-seed numbers: `results/step6/results.md` and the CSV files beside it.

## What this does not show

- **Train on batch 2, test on batch 1 fails for every model.** The trained models miss by about 250–260 cycles (M1 No-skill: 356). Batch 2 lives run 147–712 cycles and batch 1 lives 533–2,237, so a model trained on batch 2 never sees a life as long as most of batch 1's (my reading, not tested).
- **83 cells only**, from one cell type, one temperature and one lab.
- **Untuned settings.** The network's settings (AdamW, learning rate 0.001, batch 256, early stopping with patience 10, at most 100 epochs) and the Random Forest settings (500 trees, scikit-learn defaults) were fixed in advance and never tuned. A tuned model might score differently.
- **CPU only.** All runs on one laptop CPU. I repeated one training run with the same seed three days later: its first two epochs matched to six decimals. Other machines and thread counts were not tested.
- **Flagged data subsets.** I scored five subsets of windows with known data quirks (for example capacity readings that jump against their neighbours, or signs of a tester interruption) separately. One line per subset is in `results/step6/results.md` (tables F1–F5).
- **I do not know what the CNN learned from the curves.** No attempt was made to explain its predictions.
- **The batch 3 final test has not been run.** Every number here is from the 83 development cells.

## Reproduce

**Environment** (Python 3.12, CPU only):

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

**Data** (about 4.9 GB download, 7.8 GB unpacked; only batches 1 and 2 are extracted):

```bash
mkdir -p data
bash scripts/download_matr.sh            # MATR.zip from Zenodo 21149533; checks size and md5
python -I -c "import re, zipfile; z = zipfile.ZipFile('data/MATR.zip'); [z.extract(n, 'data') for n in z.namelist() if re.fullmatch(r'MATR/MATR_b[12]c\d+\.pkl', n)]"
```

Download `Life labels.zip` from the same record (https://zenodo.org/records/21149533) to `data/zenodo_labels/Life labels.zip` (md5 `17c7833302b85f475a81b8d3f8614566`). Do not unpack it; the code reads it directly and keeps only batch 1 and 2 labels.

**Pipeline**, in order:

```bash
python -I scripts/build_compact.py       # curves of the 84 batch 1-2 cells, cut at end of life
python -I scripts/build_windows.py       # validity checks, windows and physics numbers (83 cells, 51,714 windows)
python -I scripts/make_splits.py         # exam splits, seeds 0-4 (the splits used are already in splits/)
python -I scripts/make_flags.py          # evaluation-only flags for the data subsets
python -I scripts/fit_baselines.py       # M1-M3: 240 fits; about 1.5 h on my laptop
python -I scripts/launch_step6.py        # M4-M5: 65 network runs, 4 threads; about 2 h on my laptop
python -I scripts/score_step6.py         # integrity check, then every table into results/step6/
python -I -m pytest -q tests             # 93 tests
```

Without the data, 50 tests run and 43 are skipped.

## Built with

Python, PyTorch, scikit-learn, pytest.

Anshuman Choudhury. Code licence: MIT (see `LICENSE`). The data is not covered by this licence; it stays under CC BY 4.0 with its original authors.
