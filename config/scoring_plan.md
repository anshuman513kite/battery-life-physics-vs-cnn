# Project E v0.1: scoring plan (written 16 Nov 2026, Step 6A, before any score exists)

This file lists every table that Step 6B will produce. It is committed on its own,
before any baseline is fitted and before any network run is launched, so the git
date shows that the plan existed before any score did. Step 6B computes all
scores together and reports every table below, whatever the numbers turn out to be.
Any later change to this plan is made as a new, dated commit with its reason.
It never replaces this version silently.

Status of each item: **decided** (approved by Ansh) or **OPEN** (must be decided by
Ansh before Step 6B computes anything). Since Amendment 1 (below) nothing is OPEN except
the Table U statistic, which is my proposal.

## 0. Fixed definitions

**Score (decided, Step 2).** Mean absolute error (MAE) in cycles:
mean over test windows of |predicted remaining cycles - true remaining cycles|.
Every window counts once, so a cell with more windows (a longer life) counts for more.
This is disclosed next to every table.

**One score per seed.** For each model, exam and seed there is one MAE:
- Honest exam: the test predictions of the 5 folds of one split seed are pooled.
  Every one of the 83 cells is tested exactly once per seed, so each seed gives one
  MAE over all 51,714 windows.
- Easy exam: the 20% test windows of that seed (`splits/easy_seed<s>.npz`).
- Cross-batch: one MAE per direction (train b1 test b2; train b2 test b1) per seed.

**Win rule (decided by Ansh, 16 Nov 2026; makes the Step 2 rule exact).**
For two models A and B on the same exam:
1. For each of the 5 seeds, d_s = MAE_A,s - MAE_B,s, where both models use the same split.
2. Let mean_d be the mean of the five d_s, and sd_d their standard deviation.
3. A has a **clear advantage** over B only if |mean_d| > sd_d and mean_d < 0.
   (B has one if |mean_d| > sd_d and mean_d > 0.)
4. Next to every comparison, report how many of the 5 seeds each model had the lower
   MAE (for example "A lower in 5/5").
5. The words "clear advantage" are used only when step 3 passes. Otherwise the
   comparison is written as "no clear difference".

The rule is applied only where it is meaningful, i.e. between models on the same exam
and the same seeds. Differences between exams (easy against honest) are reported as
differences, with no win claimed.

**Standard deviation (sd)** throughout: sample standard deviation over the 5 seeds (n - 1).

**Models (rows of every table).**

| Code | Model | Status |
|---|---|---|
| M1 | No-skill: the mean remaining cycles of the run's training windows | decided (Step 2) |
| M2 | Capacity only: the 10 capacity values of the window, Random Forest with M3's settings | decided (addendum; learner: Ansh, 16 Nov 2026) |
| M3 | Physics numbers: the five physics numbers, `RandomForestRegressor(n_estimators=500, random_state=split seed)`, other settings scikit-learn 1.9.1 defaults | decided (Step 2; settings: Ansh, 16 Nov 2026) |
| M4 | CNN: 10 difference curves + 10 capacity values + 5 physics numbers | decided (Step 2, D5) |
| M5 | CNN without physics numbers: 10 difference curves + 10 capacity values | decided (D10); honest exam only |

**Training cells (decided, D8).** M1-M3 train on exactly the training windows the network
trains on in the same run (validation windows unused). A side check refits M1-M3 on
training + validation (66 cells in the honest exam). It is reported in Table 7 only, labelled
"side check", and never as the headline.

**Life stages (Step 2 promises early / middle / late; boundaries decided by Ansh, 16 Nov 2026).**
For each test window, r = t / L, where t is the window's last cycle and L the cell's labelled
life: r < 1/3 early, 1/3 <= r < 2/3 middle, r >= 2/3 late. Used for scoring only, never as a
model input. Every stage score is printed with its window count next to it.
Tables 1-3 get one extra column per stage.

## 1. Headline tables (MAE in cycles, mean +- sd over 5 seeds)

**Table 1. Honest exam (5 seeds x 5 folds, whole unseen cells).** Rows M1-M5. Columns:
all windows, early, middle, late; seeds lower (see the win rule).

**Table 2. Easy exam (5 seeds, random 20% of windows).** Rows M1-M4. Same columns.

**Table 3. Cross-batch exam (5 seeds per direction).** Rows M1-M4. Separate column groups
for "train b1, test b2" and "train b2, test b1". Same columns inside each group.

**Table 4. Pairwise comparisons (win rule).** For each exam: M4-M3, M4-M2, M4-M1, M3-M2,
M2-M1. Honest exam also: M4-M5. Columns: mean_d, sd_d, seeds lower (x/5 against y/5),
verdict ("clear advantage for ..." or "no clear difference").

**Table 5. The leak (Step 2).** For M1-M4: honest MAE - easy MAE (mean over seeds, with
the per-seed values). Descriptive, no win claimed.

**Table 6. Batch shortcut (Step 2 addendum).** For M1-M4: cross-batch MAE against
honest-exam MAE restricted to the same test batch (honest windows of batch 2 cells against
"train b1 test b2", and the same for batch 1). Descriptive.

**Table 7. Side check (D8).** M1-M3 refitted on training + validation cells, all three
exams. Labelled "side check, not the headline".

## 2. Flag tables (evaluation-only flags, `data/compact/dev_window_flags.npz`)

Each flag table is produced for every exam and every model that exam has. Each row gives
the number of test windows and test cells in the subset, the MAE (mean +- sd over seeds),
and the same for the complement subset. A subset that is empty for a run is
reported as empty, not dropped.

| Table | Subset | Complement reported |
|---|---|---|
| F1 | `cap_off_neighbours` windows (803) | windows without the flag |
| F2 | `interruption_sign` windows (826) | windows without the flag |
| F3 | `valid_at_B0005` windows (50,977; every cycle passes B at the stricter 0.005 tolerance) | all windows (the headline set) |
| F4a | b1c0's 406 suspect windows (`cell_is_b1c0` and `cap_off_neighbours`) | b1c0's other 1,112 windows |
| F4b | b1c0 as a whole (`cell_is_b1c0`, 1,518 windows) | all windows except b1c0 |
| F5 | batch 2 windows WITH the 9 label-dip cells (all batch 2 test windows) | batch 2 windows WITHOUT the 9 cells (`label_on_dip` false) |

F5 applies where batch 2 cells are tested: the honest exam (its batch 2 windows), the
easy exam (its batch 2 windows) and cross-batch "train b1, test b2".
The win rule is applied to flag subsets only with this caveat printed: the subsets are
small and few cells, so "no clear difference" is the expected verdict.

## 3. Uncertainty (Step 2: "five copies trained, their disagreement is the uncertainty")

Under D9 the five copies are the five seeds. **Table U** (honest exam, M4 and M5): for each
test window, the sd of the 5 seed predictions; report its mean, and the Spearman rank
correlation between that sd and the absolute error of the 5-seed mean prediction.
(Proposed statistic; Ansh may change it before Step 6B.)

## 4. Disclosures printed with the tables

- Settings untuned (D12): AdamW, lr 0.001, weight decay 0.0001, batch 256, patience 10,
  cap 100 epochs. Early stopping is the only choice made on validation data.
- Weight seed = split seed (D9). Capacity enters the network twice (D5).
- Easy exam validation = held-out windows of training cells (D13), the one exception to
  "split by cell".
- MAE is window-weighted (long-lived cells count for more).
- Batch 2 cell b2c40 is excluded from v0.1 (decision D4, `config/v0_1_excluded_cells.json`);
  83 cells.
- Batches 3 and 4 were never opened. The hardest exam (Step 2) is not part of v0.1 Step 6.

## 5. What Step 6B does NOT do

No retraining after seeing a score. No new subsets chosen after seeing a score. No model,
setting or flag added to this plan after the first score is computed, except as a new
dated commit labelled "added after scores were seen".

## Amendment log

**Amendment 1 (16 Nov 2026, Ansh; committed before any baseline was fitted and before any
network run).** Closed the three OPEN items of the first version (commit 73dd41c):
1. M2 learner: Random Forest on the 10 capacity values with the same settings as M3, so M2
   and M3 differ only in their inputs (nesting rule).
2. M3 settings: `RandomForestRegressor(n_estimators=500, random_state=split seed)`, other
   settings scikit-learn defaults (as in eo-physics-vs-blackbox steps 4, 7, 8);
   scikit-learn 1.9.1 installed in projectE and pinned.
3. Life stages: thirds of each cell's own labelled life (rule in section 0), with the window
   count next to every stage score.
Also approved: easy-exam validation = 20% of the non-test windows; 4 training threads.
