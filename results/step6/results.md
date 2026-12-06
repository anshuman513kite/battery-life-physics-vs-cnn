# Project E v0.1, Step 6B: scores (computed 16 Nov 2026)

Rules: `config/scoring_plan.md` (commit 73dd41c) and its Amendment 1 (commit 1475d79). Every table of the plan is below. Numbers only; no interpretation.

**Score:** MAE (mean absolute error) in cycles over test windows. Window-weighted: a cell with a longer life has more windows and counts for more. Every value is mean ± sd over the 5 split seeds (sample sd, n - 1). `n` = number of test windows per seed (a range when it differs between seeds).

**Win rule (Ansh, 16 Nov 2026):** per seed d = MAE_A - MAE_B on the same split; "clear advantage" only if |mean d| > sd of the 5 d; otherwise "no clear difference". Seed counts are always given.

**"Seeds lowest of rows"** (Tables 1-3, 7): in how many of the 5 seeds that row had the lowest all-window MAE of all rows of the same table and exam. Pairwise verdicts are in Table 4.

## Disclosures (plan section 4)

- Settings untuned (D12): AdamW, lr 0.001, weight decay 0.0001, batch 256, patience 10, cap 100 epochs. Early stopping is the only choice made on validation data.
- Weight seed = split seed (D9). Capacity enters the network twice (D5).
- Easy exam validation = held-out windows of training cells (D13), the one exception to "split by cell".
- MAE is window-weighted (long-lived cells count for more).
- Batch 2 cell b2c40 is excluded from v0.1 (D4); 83 cells, 51,714 windows.
- Batches 3 and 4 were never opened. The hardest exam (Step 2) is not part of v0.1 Step 6.
- M1-M3 train on exactly the network's training windows of the same run (D8); validation windows unused.
- Random Forests (M2, M3): 500 trees, random_state = split seed, scikit-learn 1.9.1 defaults otherwise.

## Integrity check (run before any score)

- Network runs: 65; best.pt present: 65; test prediction files: 65.
- Baseline fits in fits.csv: 240; baseline prediction files: 240.
- 305 prediction files checked: every file's window ids equal its run's test windows (spec.json fingerprint and the run list); every prediction finite.
- No test window is in its run's training or validation windows (65 network runs; 240 baseline fits checked through the training-window fingerprints in fits.csv). Split-by-cell runs share no cell between test and training/validation.
- Honest exam: in every seed the 5 test folds cover each of the 51,714 windows exactly once; the ablation runs have the same test windows.
- Network runs stopped early: 64; hit the 100-epoch cap: 1. Details: `integrity_runs.csv`.
- Flag subset sizes equal the plan's numbers: {"cap_off_neighbours": 803, "interruption_sign": 826, "valid_at_B0005": 50977, "b1c0_suspect": 406, "b1c0_other": 1112, "b1c0_all": 1518}. Batch 2 cells with `label_on_dip`: 9.

## Table 1. Honest exam (5 seeds x 5 folds, whole unseen cells), MAE in cycles

| Model | All windows | Early | Middle | Late | Seeds lowest of rows |
|---|---|---|---|---|---|
| M1 No-skill | 275.8 ± 3.5 (n=51714) | 375.0 ± 5.9 (n=13878) | 196.6 ± 5.8 (n=18804) | 281.7 ± 1.0 (n=19032) | 0/5 |
| M2 Capacity only (RF) | 154.3 ± 5.9 (n=51714) | 338.6 ± 12.6 (n=13878) | 142.0 ± 7.0 (n=18804) | 32.1 ± 5.3 (n=19032) | 0/5 |
| M3 Physics numbers (RF) | 96.5 ± 10.0 (n=51714) | 181.0 ± 20.1 (n=13878) | 105.9 ± 11.1 (n=18804) | 25.8 ± 3.4 (n=19032) | 0/5 |
| M4 CNN | 65.6 ± 11.2 (n=51714) | 113.8 ± 24.3 (n=13878) | 73.7 ± 10.7 (n=18804) | 22.6 ± 3.4 (n=19032) | 5/5 |
| M5 CNN without physics numbers | 69.6 ± 15.6 (n=51714) | 122.7 ± 32.6 (n=13878) | 75.9 ± 14.5 (n=18804) | 24.5 ± 5.0 (n=19032) | 0/5 |

## Table 2. Easy exam (5 seeds, random 20% of windows), MAE in cycles

| Model | All windows | Early | Middle | Late | Seeds lowest of rows |
|---|---|---|---|---|---|
| M1 No-skill | 271.1 ± 1.7 (n=10343) | 365.4 ± 5.2 (n=2707-2843) | 189.2 ± 3.5 (n=3734-3805) | 283.7 ± 2.1 (n=3734-3892) | 0/5 |
| M2 Capacity only (RF) | 92.1 ± 0.6 (n=10343) | 194.6 ± 2.3 (n=2707-2843) | 89.3 ± 1.3 (n=3734-3805) | 21.0 ± 0.4 (n=3734-3892) | 0/5 |
| M3 Physics numbers (RF) | 27.3 ± 0.6 (n=10343) | 46.9 ± 0.6 (n=2707-2843) | 32.1 ± 1.2 (n=3734-3805) | 8.3 ± 0.2 (n=3734-3892) | 4/5 |
| M4 CNN | 28.8 ± 1.8 (n=10343) | 49.5 ± 3.4 (n=2707-2843) | 30.8 ± 2.1 (n=3734-3805) | 12.0 ± 0.9 (n=3734-3892) | 1/5 |

## Table 3. Cross-batch exam (5 seeds per direction), MAE in cycles

**Train batch 1, test batch 2**

| Model | All windows | Early | Middle | Late | Seeds lowest of rows |
|---|---|---|---|---|---|
| M1 No-skill | 319.2 ± 20.6 (n=17175) | 155.2 ± 19.5 (n=4091) | 288.3 ± 20.9 (n=6457) | 450.5 ± 20.9 (n=6627) | 0/5 |
| M2 Capacity only (RF) | 151.0 ± 9.6 (n=17175) | 380.2 ± 30.3 (n=4091) | 116.1 ± 8.6 (n=6457) | 43.4 ± 3.1 (n=6627) | 0/5 |
| M3 Physics numbers (RF) | 105.4 ± 3.1 (n=17175) | 228.6 ± 11.3 (n=4091) | 107.6 ± 1.7 (n=6457) | 27.2 ± 1.1 (n=6627) | 0/5 |
| M4 CNN | 63.6 ± 9.9 (n=17175) | 108.3 ± 24.8 (n=4091) | 70.7 ± 10.7 (n=6457) | 29.1 ± 3.5 (n=6627) | 5/5 |

**Train batch 2, test batch 1**

| Model | All windows | Early | Middle | Late | Seeds lowest of rows |
|---|---|---|---|---|---|
| M1 No-skill | 355.8 ± 0.8 (n=34539) | 697.5 ± 1.6 (n=9787) | 324.9 ± 1.6 (n=12347) | 117.0 ± 0.6 (n=12405) | 0/5 |
| M2 Capacity only (RF) | 260.6 ± 3.0 (n=34539) | 553.7 ± 4.7 (n=9787) | 230.8 ± 5.8 (n=12347) | 58.9 ± 1.6 (n=12405) | 0/5 |
| M3 Physics numbers (RF) | 253.8 ± 2.1 (n=34539) | 527.6 ± 1.8 (n=9787) | 236.4 ± 4.2 (n=12347) | 55.2 ± 0.9 (n=12405) | 2/5 |
| M4 CNN | 252.4 ± 6.6 (n=34539) | 512.9 ± 12.0 (n=9787) | 239.4 ± 7.0 (n=12347) | 59.7 ± 3.7 (n=12405) | 3/5 |

## Table 4. Pairwise comparisons (win rule), all windows

mean d and sd d in cycles; negative mean d = model A has the lower MAE.

| Exam | Subset | Pair (A-B) | mean d | sd d | Seeds lower | Verdict |
|---|---|---|---|---|---|---|
| honest | all | M4-M3 | -30.9 | 7.8 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| honest | all | M4-M2 | -88.7 | 7.3 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| honest | all | M4-M1 | -210.1 | 10.2 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| honest | all | M3-M2 | -57.8 | 5.3 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| honest | all | M2-M1 | -121.4 | 5.1 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| honest | all | M4-M5 | -3.9 | 5.0 | M4 lower 5/5, M5 lower 0/5 | no clear difference |
| easy | all | M4-M3 | 1.6 | 1.8 | M4 lower 1/5, M3 lower 4/5 | no clear difference |
| easy | all | M4-M2 | -63.3 | 2.1 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| easy | all | M4-M1 | -242.3 | 2.4 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| easy | all | M3-M2 | -64.8 | 0.4 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| easy | all | M2-M1 | -179.0 | 2.2 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| cross_b1tob2 | all | M4-M3 | -41.8 | 10.8 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| cross_b1tob2 | all | M4-M2 | -87.4 | 16.1 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| cross_b1tob2 | all | M4-M1 | -255.5 | 28.3 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| cross_b1tob2 | all | M3-M2 | -45.6 | 7.3 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| cross_b1tob2 | all | M2-M1 | -168.2 | 13.7 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| cross_b2tob1 | all | M4-M3 | -1.5 | 5.8 | M4 lower 3/5, M3 lower 2/5 | no clear difference |
| cross_b2tob1 | all | M4-M2 | -8.2 | 7.1 | M4 lower 4/5, M2 lower 1/5 | clear advantage for M4 |
| cross_b2tob1 | all | M4-M1 | -103.5 | 6.2 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| cross_b2tob1 | all | M3-M2 | -6.8 | 2.6 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| cross_b2tob1 | all | M2-M1 | -95.2 | 2.5 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |

## Table 5. The leak: honest MAE - easy MAE (descriptive, no win claimed)

| Model | Honest | Easy | Honest - easy (mean) | Per seed (s0..s4) |
|---|---|---|---|---|
| M1 No-skill | 275.8 | 271.1 | 4.7 | 0.1 6.3 8.4 5.4 3.2 |
| M2 Capacity only (RF) | 154.3 | 92.1 | 62.2 | 61.6 66.2 63.7 68.1 51.7 |
| M3 Physics numbers (RF) | 96.5 | 27.3 | 69.3 | 71.3 75.2 63.4 81.7 54.8 |
| M4 CNN | 65.6 | 28.8 | 36.8 | 27.3 41.0 35.4 54.4 25.9 |

## Table 6. Batch shortcut: cross-batch MAE against honest MAE on the same test batch (descriptive)

| Test batch | Model | Cross-batch | Honest, same batch | Cross - honest (mean) | Per seed (s0..s4) |
|---|---|---|---|---|---|
| 2 | M1 No-skill | 319.2 (n=17175) | 207.2 (n=17175) | 111.9 | 124.3 127.1 101.7 81.1 125.3 |
| 2 | M2 Capacity only (RF) | 151.0 (n=17175) | 102.3 (n=17175) | 48.6 | 63.2 48.7 52.6 31.7 46.9 |
| 2 | M3 Physics numbers (RF) | 105.4 (n=17175) | 44.5 (n=17175) | 60.9 | 63.6 56.9 65.7 57.8 60.5 |
| 2 | M4 CNN | 63.6 (n=17175) | 30.8 (n=17175) | 32.8 | 43.4 23.9 27.3 45.6 23.6 |
| 1 | M1 No-skill | 355.8 (n=34539) | 309.9 (n=34539) | 45.9 | 48.0 42.8 42.0 45.8 51.1 |
| 1 | M2 Capacity only (RF) | 260.6 (n=34539) | 180.2 (n=34539) | 80.4 | 74.0 78.6 79.0 74.4 95.8 |
| 1 | M3 Physics numbers (RF) | 253.8 (n=34539) | 122.4 (n=34539) | 131.4 | 127.3 126.5 142.1 111.7 149.3 |
| 1 | M4 CNN | 252.4 (n=34539) | 82.9 (n=34539) | 169.4 | 183.9 172.9 166.4 147.5 176.3 |

## Table 7. SIDE CHECK, NOT THE HEADLINE (D8): M1-M3 refitted on training + validation windows

**honest (side check)**

| Model | All windows | Early | Middle | Late | Seeds lowest of rows |
|---|---|---|---|---|---|
| M1 No-skill | 275.3 ± 2.0 (n=51714) | 373.5 ± 3.3 (n=13878) | 195.5 ± 3.0 (n=18804) | 282.6 ± 0.3 (n=19032) | 0/5 |
| M2 Capacity only (RF) | 149.7 ± 9.7 (n=51714) | 333.7 ± 16.2 (n=13878) | 136.1 ± 11.1 (n=18804) | 28.9 ± 4.9 (n=19032) | 0/5 |
| M3 Physics numbers (RF) | 90.7 ± 12.1 (n=51714) | 167.8 ± 24.3 (n=13878) | 101.6 ± 13.4 (n=18804) | 23.8 ± 2.8 (n=19032) | 5/5 |

Headline all-window MAE for reference: M1 275.8; M2 154.3; M3 96.5.

**easy (side check)**

| Model | All windows | Early | Middle | Late | Seeds lowest of rows |
|---|---|---|---|---|---|
| M1 No-skill | 270.9 ± 1.7 (n=10343) | 365.7 ± 5.2 (n=2707-2843) | 189.0 ± 3.5 (n=3734-3805) | 283.1 ± 1.7 (n=3734-3892) | 0/5 |
| M2 Capacity only (RF) | 87.3 ± 0.4 (n=10343) | 183.3 ± 2.4 (n=2707-2843) | 84.8 ± 0.9 (n=3734-3805) | 20.5 ± 0.4 (n=3734-3892) | 0/5 |
| M3 Physics numbers (RF) | 24.9 ± 0.6 (n=10343) | 42.7 ± 0.9 (n=2707-2843) | 29.5 ± 1.1 (n=3734-3805) | 7.7 ± 0.3 (n=3734-3892) | 5/5 |

Headline all-window MAE for reference: M1 271.1; M2 92.1; M3 27.3.

**cross_b1tob2 (side check)**

| Model | All windows | Early | Middle | Late | Seeds lowest of rows |
|---|---|---|---|---|---|
| M1 No-skill | 304.5 ± 0.0 (n=17175) | 141.1 ± 0.0 (n=4091) | 273.4 ± 0.0 (n=6457) | 435.6 ± 0.0 (n=6627) | 0/5 |
| M2 Capacity only (RF) | 145.4 ± 0.1 (n=17175) | 371.7 ± 0.6 (n=4091) | 110.5 ± 0.1 (n=6457) | 39.8 ± 0.0 (n=6627) | 0/5 |
| M3 Physics numbers (RF) | 101.3 ± 0.2 (n=17175) | 213.6 ± 0.8 (n=4091) | 106.0 ± 0.2 (n=6457) | 27.4 ± 0.0 (n=6627) | 5/5 |

Headline all-window MAE for reference: M1 319.2; M2 151.0; M3 105.4.

**cross_b2tob1 (side check)**

| Model | All windows | Early | Middle | Late | Seeds lowest of rows |
|---|---|---|---|---|---|
| M1 No-skill | 356.4 ± 0.0 (n=34539) | 698.8 ± 0.0 (n=9787) | 326.1 ± 0.0 (n=12347) | 116.5 ± 0.0 (n=12405) | 0/5 |
| M2 Capacity only (RF) | 261.5 ± 0.1 (n=34539) | 555.5 ± 0.1 (n=9787) | 231.0 ± 0.2 (n=12347) | 59.7 ± 0.0 (n=12405) | 0/5 |
| M3 Physics numbers (RF) | 253.7 ± 0.1 (n=34539) | 528.7 ± 0.2 (n=9787) | 235.6 ± 0.3 (n=12347) | 54.7 ± 0.1 (n=12405) | 5/5 |

Headline all-window MAE for reference: M1 355.8; M2 260.6; M3 253.8.

## Flag tables F1-F5 (evaluation-only flags)

Each row: the subset and its complement (as the plan defines it), test windows and test cells per seed, MAE mean ± sd over seeds. "empty" = no test window of that subset in that exam.

### F1: `cap_off_neighbours` against `not_cap_off_neighbours`

| Exam | Model | Subset MAE | Subset windows / cells | Complement MAE | Complement windows / cells |
|---|---|---|---|---|---|
| honest | M1 | 457.9 ± 14.5 | 803 / 17 | 272.9 ± 3.5 | 50911 / 83 |
| honest | M2 | 359.0 ± 38.2 | 803 / 17 | 151.1 ± 5.9 | 50911 / 83 |
| honest | M3 | 201.5 ± 79.2 | 803 / 17 | 94.9 ± 9.9 | 50911 / 83 |
| honest | M4 | 115.7 ± 55.7 | 803 / 17 | 64.8 ± 10.7 | 50911 / 83 |
| honest | M5 | 128.9 ± 63.9 | 803 / 17 | 68.6 ± 15.1 | 50911 / 83 |
| easy | M1 | 441.0 ± 12.5 | 153-191 / 14-15 | 268.3 ± 1.5 | 10152-10190 / 83 |
| easy | M2 | 209.5 ± 32.6 | 153-191 / 14-15 | 90.1 ± 1.0 | 10152-10190 / 83 |
| easy | M3 | 50.6 ± 8.0 | 153-191 / 14-15 | 26.9 ± 0.7 | 10152-10190 / 83 |
| easy | M4 | 33.7 ± 4.8 | 153-191 / 14-15 | 28.7 ± 1.8 | 10152-10190 / 83 |
| cross_b1tob2 | M1 | 299.8 ± 20.9 | 266 / 8 | 319.5 ± 20.6 | 16909 / 42 |
| cross_b1tob2 | M2 | 354.0 ± 23.4 | 266 / 8 | 147.8 ± 9.9 | 16909 / 42 |
| cross_b1tob2 | M3 | 145.0 ± 17.1 | 266 / 8 | 104.8 ± 3.0 | 16909 / 42 |
| cross_b1tob2 | M4 | 80.4 ± 15.6 | 266 / 8 | 63.4 ± 9.9 | 16909 / 42 |
| cross_b2tob1 | M1 | 666.2 ± 0.8 | 537 / 9 | 350.9 ± 0.8 | 34002 / 41 |
| cross_b2tob1 | M2 | 564.7 ± 3.4 | 537 / 9 | 255.8 ± 3.0 | 34002 / 41 |
| cross_b2tob1 | M3 | 505.1 ± 3.1 | 537 / 9 | 249.9 ± 2.1 | 34002 / 41 |
| cross_b2tob1 | M4 | 505.9 ± 21.2 | 537 / 9 | 248.4 ± 6.4 | 34002 / 41 |

### F2: `interruption_sign` against `not_interruption_sign`

| Exam | Model | Subset MAE | Subset windows / cells | Complement MAE | Complement windows / cells |
|---|---|---|---|---|---|
| honest | M1 | 332.7 ± 3.5 | 826 / 47 | 274.9 ± 3.5 | 50888 / 83 |
| honest | M2 | 249.9 ± 14.8 | 826 / 47 | 152.8 ± 5.9 | 50888 / 83 |
| honest | M3 | 152.4 ± 18.5 | 826 / 47 | 95.6 ± 10.0 | 50888 / 83 |
| honest | M4 | 89.5 ± 13.5 | 826 / 47 | 65.3 ± 11.2 | 50888 / 83 |
| honest | M5 | 92.2 ± 20.4 | 826 / 47 | 69.2 ± 15.6 | 50888 / 83 |
| easy | M1 | 326.1 ± 14.9 | 161-172 / 44-45 | 270.2 ± 1.6 | 10171-10182 / 83 |
| easy | M2 | 159.7 ± 8.9 | 161-172 / 44-45 | 91.0 ± 0.7 | 10171-10182 / 83 |
| easy | M3 | 44.5 ± 5.8 | 161-172 / 44-45 | 27.0 ± 0.6 | 10171-10182 / 83 |
| easy | M4 | 47.4 ± 5.1 | 161-172 / 44-45 | 28.5 ± 1.9 | 10171-10182 / 83 |
| cross_b1tob2 | M1 | 347.6 ± 20.9 | 60 / 6 | 319.1 ± 20.6 | 17115 / 42 |
| cross_b1tob2 | M2 | 281.6 ± 26.2 | 60 / 6 | 150.5 ± 9.6 | 17115 / 42 |
| cross_b1tob2 | M3 | 114.8 ± 19.1 | 60 / 6 | 105.4 ± 3.1 | 17115 / 42 |
| cross_b1tob2 | M4 | 71.0 ± 8.2 | 60 / 6 | 63.6 ± 10.0 | 17115 / 42 |
| cross_b2tob1 | M1 | 520.2 ± 1.5 | 766 / 41 | 352.1 ± 0.8 | 33773 / 41 |
| cross_b2tob1 | M2 | 388.7 ± 4.2 | 766 / 41 | 257.7 ± 3.0 | 33773 / 41 |
| cross_b2tob1 | M3 | 370.3 ± 3.0 | 766 / 41 | 251.2 ± 2.1 | 33773 / 41 |
| cross_b2tob1 | M4 | 366.1 ± 6.3 | 766 / 41 | 249.8 ± 6.6 | 33773 / 41 |

### F3: `valid_at_B0005` against `all`

| Exam | Model | Subset MAE | Subset windows / cells | Complement MAE | Complement windows / cells |
|---|---|---|---|---|---|
| honest | M1 | 276.2 ± 3.5 | 50977 / 83 | 275.8 ± 3.5 | 51714 / 83 |
| honest | M2 | 153.6 ± 6.0 | 50977 / 83 | 154.3 ± 5.9 | 51714 / 83 |
| honest | M3 | 96.3 ± 10.1 | 50977 / 83 | 96.5 ± 10.0 | 51714 / 83 |
| honest | M4 | 65.6 ± 11.3 | 50977 / 83 | 65.6 ± 11.2 | 51714 / 83 |
| honest | M5 | 69.5 ± 15.7 | 50977 / 83 | 69.6 ± 15.6 | 51714 / 83 |
| easy | M1 | 271.5 ± 1.8 | 10190-10206 / 83 | 271.1 ± 1.7 | 10343 / 83 |
| easy | M2 | 91.6 ± 0.7 | 10190-10206 / 83 | 92.1 ± 0.6 | 10343 / 83 |
| easy | M3 | 27.1 ± 0.6 | 10190-10206 / 83 | 27.3 ± 0.6 | 10343 / 83 |
| easy | M4 | 28.7 ± 1.9 | 10190-10206 / 83 | 28.8 ± 1.8 | 10343 / 83 |
| cross_b1tob2 | M1 | 320.2 ± 20.6 | 16933 / 42 | 319.2 ± 20.6 | 17175 / 42 |
| cross_b1tob2 | M2 | 149.1 ± 9.5 | 16933 / 42 | 151.0 ± 9.6 | 17175 / 42 |
| cross_b1tob2 | M3 | 104.0 ± 3.1 | 16933 / 42 | 105.4 ± 3.1 | 17175 / 42 |
| cross_b1tob2 | M4 | 62.9 ± 9.9 | 16933 / 42 | 63.6 ± 9.9 | 17175 / 42 |
| cross_b2tob1 | M1 | 354.8 ± 0.8 | 34044 / 41 | 355.8 ± 0.8 | 34539 / 41 |
| cross_b2tob1 | M2 | 259.9 ± 3.0 | 34044 / 41 | 260.6 ± 3.0 | 34539 / 41 |
| cross_b2tob1 | M3 | 253.1 ± 2.1 | 34044 / 41 | 253.8 ± 2.1 | 34539 / 41 |
| cross_b2tob1 | M4 | 251.6 ± 6.6 | 34044 / 41 | 252.4 ± 6.6 | 34539 / 41 |

### F4a: `b1c0_suspect` against `b1c0_other`

| Exam | Model | Subset MAE | Subset windows / cells | Complement MAE | Complement windows / cells |
|---|---|---|---|---|---|
| honest | M1 | 678.3 ± 20.4 | 406 / 1 | 513.5 ± 23.7 | 1112 / 1 |
| honest | M2 | 460.8 ± 91.7 | 406 / 1 | 390.7 ± 74.2 | 1112 / 1 |
| honest | M3 | 300.7 ± 139.1 | 406 / 1 | 228.0 ± 85.0 | 1112 / 1 |
| honest | M4 | 162.6 ± 97.6 | 406 / 1 | 152.3 ± 57.6 | 1112 / 1 |
| honest | M5 | 190.1 ± 120.9 | 406 / 1 | 167.3 ± 100.4 | 1112 / 1 |
| easy | M1 | 663.3 ± 22.8 | 74-98 / 1 | 472.8 ± 19.2 | 209-221 / 1 |
| easy | M2 | 249.3 ± 44.1 | 74-98 / 1 | 207.0 ± 11.7 | 209-221 / 1 |
| easy | M3 | 63.1 ± 10.8 | 74-98 / 1 | 31.1 ± 4.1 | 209-221 / 1 |
| easy | M4 | 35.1 ± 4.9 | 74-98 / 1 | 37.9 ± 4.4 | 209-221 / 1 |
| cross_b1tob2 | M1 | empty | 0 / 0 | empty | 0 / 0 |
| cross_b1tob2 | M2 | empty | 0 / 0 | empty | 0 / 0 |
| cross_b1tob2 | M3 | empty | 0 / 0 | empty | 0 / 0 |
| cross_b1tob2 | M4 | empty | 0 / 0 | empty | 0 / 0 |
| cross_b2tob1 | M1 | 753.4 ± 0.7 | 406 / 1 | 624.9 ± 1.3 | 1112 / 1 |
| cross_b2tob1 | M2 | 643.2 ± 4.7 | 406 / 1 | 531.0 ± 1.4 | 1112 / 1 |
| cross_b2tob1 | M3 | 580.8 ± 3.2 | 406 / 1 | 508.1 ± 2.1 | 1112 / 1 |
| cross_b2tob1 | M4 | 573.8 ± 23.1 | 406 / 1 | 503.1 ± 27.7 | 1112 / 1 |

### F4b: `b1c0_all` against `not_b1c0`

| Exam | Model | Subset MAE | Subset windows / cells | Complement MAE | Complement windows / cells |
|---|---|---|---|---|---|
| honest | M1 | 557.6 ± 22.8 | 1518 / 1 | 267.3 ± 3.4 | 50196 / 82 |
| honest | M2 | 409.4 ± 78.7 | 1518 / 1 | 146.6 ± 5.6 | 50196 / 82 |
| honest | M3 | 247.5 ± 99.1 | 1518 / 1 | 92.0 ± 9.9 | 50196 / 82 |
| honest | M4 | 155.1 ± 68.2 | 1518 / 1 | 62.9 ± 10.1 | 50196 / 82 |
| honest | M5 | 173.4 ± 105.5 | 1518 / 1 | 66.4 ± 13.4 | 50196 / 82 |
| easy | M1 | 527.0 ± 13.4 | 284-308 / 1 | 263.5 ± 2.1 | 10035-10059 / 82 |
| easy | M2 | 219.8 ± 11.2 | 284-308 / 1 | 88.3 ± 0.6 | 10035-10059 / 82 |
| easy | M3 | 40.1 ± 3.5 | 284-308 / 1 | 26.9 ± 0.6 | 10035-10059 / 82 |
| easy | M4 | 37.3 ± 3.5 | 284-308 / 1 | 28.6 ± 1.8 | 10035-10059 / 82 |
| cross_b1tob2 | M1 | empty | 0 / 0 | 319.2 ± 20.6 | 17175 / 42 |
| cross_b1tob2 | M2 | empty | 0 / 0 | 151.0 ± 9.6 | 17175 / 42 |
| cross_b1tob2 | M3 | empty | 0 / 0 | 105.4 ± 3.1 | 17175 / 42 |
| cross_b1tob2 | M4 | empty | 0 / 0 | 63.6 ± 9.9 | 17175 / 42 |
| cross_b2tob1 | M1 | 659.3 ± 1.2 | 1518 / 1 | 341.9 ± 0.8 | 33021 / 40 |
| cross_b2tob1 | M2 | 561.0 ± 1.9 | 1518 / 1 | 246.8 ± 3.0 | 33021 / 40 |
| cross_b2tob1 | M3 | 527.6 ± 2.0 | 1518 / 1 | 241.2 ± 2.1 | 33021 / 40 |
| cross_b2tob1 | M4 | 522.0 ± 26.4 | 1518 / 1 | 240.0 ± 5.9 | 33021 / 40 |

### F5: `batch2_with_dip_cells` against `batch2_without_dip_cells`

| Exam | Model | Subset MAE | Subset windows / cells | Complement MAE | Complement windows / cells |
|---|---|---|---|---|---|
| honest | M1 | 207.2 ± 3.1 | 17175 / 42 | 203.9 ± 3.4 | 13558 / 33 |
| honest | M2 | 102.3 ± 3.6 | 17175 / 42 | 94.7 ± 5.8 | 13558 / 33 |
| honest | M3 | 44.5 ± 2.1 | 17175 / 42 | 46.3 ± 2.8 | 13558 / 33 |
| honest | M4 | 30.8 ± 1.7 | 17175 / 42 | 31.2 ± 1.7 | 13558 / 33 |
| honest | M5 | 32.6 ± 1.5 | 17175 / 42 | 32.5 ± 1.6 | 13558 / 33 |
| easy | M1 | 209.0 ± 3.2 | 3403-3465 / 42 | 207.3 ± 3.0 | 2688-2755 / 33 |
| easy | M2 | 71.5 ± 0.8 | 3403-3465 / 42 | 67.8 ± 1.6 | 2688-2755 / 33 |
| easy | M3 | 17.2 ± 0.3 | 3403-3465 / 42 | 16.6 ± 0.4 | 2688-2755 / 33 |
| easy | M4 | 18.6 ± 0.5 | 3403-3465 / 42 | 18.3 ± 0.8 | 2688-2755 / 33 |
| cross_b1tob2 | M1 | 319.2 ± 20.6 | 17175 / 42 | 316.6 ± 20.5 | 13558 / 33 |
| cross_b1tob2 | M2 | 151.0 ± 9.6 | 17175 / 42 | 135.3 ± 8.7 | 13558 / 33 |
| cross_b1tob2 | M3 | 105.4 ± 3.1 | 17175 / 42 | 101.2 ± 2.9 | 13558 / 33 |
| cross_b1tob2 | M4 | 63.6 ± 9.9 | 17175 / 42 | 57.0 ± 9.1 | 13558 / 33 |

### Win rule on the flag subsets

Caveat (scoring plan section 2): the flag subsets are small and contain few cells, so "no clear difference" is the expected verdict.

Verdict counts per flag table (all rows in `flag_pairwise.csv`):

| Table | Subset | Comparisons | Clear advantage | No clear difference | Empty |
|---|---|---|---|---|---|
| F1 | cap_off_neighbours | 21 | 19 | 2 | 0 |
| F1 | not_cap_off_neighbours | 21 | 19 | 2 | 0 |
| F2 | interruption_sign | 21 | 18 | 3 | 0 |
| F2 | not_interruption_sign | 21 | 18 | 3 | 0 |
| F3 | valid_at_B0005 | 21 | 18 | 3 | 0 |
| F3 | all | 21 | 18 | 3 | 0 |
| F4a | b1c0_suspect | 21 | 14 | 2 | 5 |
| F4a | b1c0_other | 21 | 13 | 3 | 5 |
| F4b | b1c0_all | 21 | 13 | 3 | 5 |
| F4b | not_b1c0 | 21 | 18 | 3 | 0 |
| F5 | batch2_with_dip_cells | 16 | 16 | 0 | 0 |
| F5 | batch2_without_dip_cells | 16 | 16 | 0 | 0 |

<details><summary>All flag-subset comparisons (242 rows, same as flag_pairwise.csv)</summary>

| Exam | Subset | Pair (A-B) | mean d | sd d | Seeds lower | Verdict |
|---|---|---|---|---|---|---|
| F1 honest | cap_off_neighbours | M4-M3 | -85.8 | 63.6 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F1 honest | cap_off_neighbours | M4-M2 | -243.2 | 41.8 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F1 honest | cap_off_neighbours | M4-M1 | -342.1 | 47.2 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F1 honest | cap_off_neighbours | M3-M2 | -157.4 | 50.0 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F1 honest | cap_off_neighbours | M2-M1 | -98.9 | 24.1 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F1 honest | cap_off_neighbours | M4-M5 | -13.2 | 14.0 | M4 lower 5/5, M5 lower 0/5 | no clear difference |
| F1 honest | not_cap_off_neighbours | M4-M3 | -30.0 | 7.2 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F1 honest | not_cap_off_neighbours | M4-M2 | -86.3 | 6.8 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F1 honest | not_cap_off_neighbours | M4-M1 | -208.1 | 9.8 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F1 honest | not_cap_off_neighbours | M3-M2 | -56.2 | 5.0 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F1 honest | not_cap_off_neighbours | M2-M1 | -121.8 | 5.3 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F1 honest | not_cap_off_neighbours | M4-M5 | -3.8 | 4.8 | M4 lower 5/5, M5 lower 0/5 | no clear difference |
| F1 easy | cap_off_neighbours | M4-M3 | -16.9 | 6.6 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F1 easy | cap_off_neighbours | M4-M2 | -175.9 | 35.0 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F1 easy | cap_off_neighbours | M4-M1 | -407.3 | 14.0 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F1 easy | cap_off_neighbours | M3-M2 | -158.9 | 33.6 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F1 easy | cap_off_neighbours | M2-M1 | -231.4 | 23.3 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F1 easy | not_cap_off_neighbours | M4-M3 | 1.9 | 1.8 | M4 lower 0/5, M3 lower 5/5 | clear advantage for M3 |
| F1 easy | not_cap_off_neighbours | M4-M2 | -61.4 | 1.9 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F1 easy | not_cap_off_neighbours | M4-M1 | -239.5 | 2.1 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F1 easy | not_cap_off_neighbours | M3-M2 | -63.2 | 0.5 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F1 easy | not_cap_off_neighbours | M2-M1 | -178.1 | 2.1 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F1 cross_b1tob2 | cap_off_neighbours | M4-M3 | -64.6 | 27.7 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F1 cross_b1tob2 | cap_off_neighbours | M4-M2 | -273.5 | 20.8 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F1 cross_b1tob2 | cap_off_neighbours | M4-M1 | -219.3 | 35.8 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F1 cross_b1tob2 | cap_off_neighbours | M3-M2 | -209.0 | 30.9 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F1 cross_b1tob2 | cap_off_neighbours | M2-M1 | 54.2 | 40.2 | M2 lower 0/5, M1 lower 5/5 | clear advantage for M1 |
| F1 cross_b1tob2 | not_cap_off_neighbours | M4-M3 | -41.4 | 10.8 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F1 cross_b1tob2 | not_cap_off_neighbours | M4-M2 | -84.4 | 16.4 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F1 cross_b1tob2 | not_cap_off_neighbours | M4-M1 | -256.1 | 28.2 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F1 cross_b1tob2 | not_cap_off_neighbours | M3-M2 | -43.0 | 7.8 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F1 cross_b1tob2 | not_cap_off_neighbours | M2-M1 | -171.7 | 13.4 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F1 cross_b2tob1 | cap_off_neighbours | M4-M3 | 0.8 | 18.5 | M4 lower 3/5, M3 lower 2/5 | no clear difference |
| F1 cross_b2tob1 | cap_off_neighbours | M4-M2 | -58.7 | 21.5 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F1 cross_b2tob1 | cap_off_neighbours | M4-M1 | -160.3 | 20.8 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F1 cross_b2tob1 | cap_off_neighbours | M3-M2 | -59.6 | 4.3 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F1 cross_b2tob1 | cap_off_neighbours | M2-M1 | -101.6 | 3.0 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F1 cross_b2tob1 | not_cap_off_neighbours | M4-M3 | -1.5 | 5.7 | M4 lower 3/5, M3 lower 2/5 | no clear difference |
| F1 cross_b2tob1 | not_cap_off_neighbours | M4-M2 | -7.4 | 7.0 | M4 lower 4/5, M2 lower 1/5 | clear advantage for M4 |
| F1 cross_b2tob1 | not_cap_off_neighbours | M4-M1 | -102.6 | 6.1 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F1 cross_b2tob1 | not_cap_off_neighbours | M3-M2 | -5.9 | 2.5 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F1 cross_b2tob1 | not_cap_off_neighbours | M2-M1 | -95.1 | 2.5 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F2 honest | interruption_sign | M4-M3 | -62.9 | 13.1 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F2 honest | interruption_sign | M4-M2 | -160.4 | 7.1 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F2 honest | interruption_sign | M4-M1 | -243.2 | 10.4 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F2 honest | interruption_sign | M3-M2 | -97.5 | 6.2 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F2 honest | interruption_sign | M2-M1 | -82.8 | 11.8 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F2 honest | interruption_sign | M4-M5 | -2.8 | 8.3 | M4 lower 3/5, M5 lower 2/5 | no clear difference |
| F2 honest | not_interruption_sign | M4-M3 | -30.4 | 7.8 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F2 honest | not_interruption_sign | M4-M2 | -87.5 | 7.4 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F2 honest | not_interruption_sign | M4-M1 | -209.6 | 10.2 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F2 honest | not_interruption_sign | M3-M2 | -57.1 | 5.4 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F2 honest | not_interruption_sign | M2-M1 | -122.1 | 5.1 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F2 honest | not_interruption_sign | M4-M5 | -3.9 | 4.9 | M4 lower 5/5, M5 lower 0/5 | no clear difference |
| F2 easy | interruption_sign | M4-M3 | 2.9 | 9.5 | M4 lower 3/5, M3 lower 2/5 | no clear difference |
| F2 easy | interruption_sign | M4-M2 | -112.3 | 4.3 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F2 easy | interruption_sign | M4-M1 | -278.7 | 11.9 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F2 easy | interruption_sign | M3-M2 | -115.2 | 13.2 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F2 easy | interruption_sign | M2-M1 | -166.4 | 10.2 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F2 easy | not_interruption_sign | M4-M3 | 1.5 | 1.9 | M4 lower 1/5, M3 lower 4/5 | no clear difference |
| F2 easy | not_interruption_sign | M4-M2 | -62.5 | 2.1 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F2 easy | not_interruption_sign | M4-M1 | -241.7 | 2.4 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F2 easy | not_interruption_sign | M3-M2 | -64.0 | 0.2 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F2 easy | not_interruption_sign | M2-M1 | -179.2 | 2.2 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F2 cross_b1tob2 | interruption_sign | M4-M3 | -43.8 | 20.2 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F2 cross_b1tob2 | interruption_sign | M4-M2 | -210.6 | 22.3 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F2 cross_b1tob2 | interruption_sign | M4-M1 | -276.6 | 24.3 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F2 cross_b1tob2 | interruption_sign | M3-M2 | -166.8 | 32.6 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F2 cross_b1tob2 | interruption_sign | M2-M1 | -66.0 | 43.0 | M2 lower 4/5, M1 lower 1/5 | clear advantage for M2 |
| F2 cross_b1tob2 | not_interruption_sign | M4-M3 | -41.8 | 10.8 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F2 cross_b1tob2 | not_interruption_sign | M4-M2 | -86.9 | 16.2 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F2 cross_b1tob2 | not_interruption_sign | M4-M1 | -255.5 | 28.4 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F2 cross_b1tob2 | not_interruption_sign | M3-M2 | -45.1 | 7.4 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F2 cross_b1tob2 | not_interruption_sign | M2-M1 | -168.5 | 13.6 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F2 cross_b2tob1 | interruption_sign | M4-M3 | -4.2 | 8.3 | M4 lower 3/5, M3 lower 2/5 | no clear difference |
| F2 cross_b2tob1 | interruption_sign | M4-M2 | -22.6 | 9.0 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F2 cross_b2tob1 | interruption_sign | M4-M1 | -154.1 | 6.4 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F2 cross_b2tob1 | interruption_sign | M3-M2 | -18.3 | 2.4 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F2 cross_b2tob1 | interruption_sign | M2-M1 | -131.5 | 3.3 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F2 cross_b2tob1 | not_interruption_sign | M4-M3 | -1.4 | 5.8 | M4 lower 3/5, M3 lower 2/5 | no clear difference |
| F2 cross_b2tob1 | not_interruption_sign | M4-M2 | -7.9 | 7.1 | M4 lower 4/5, M2 lower 1/5 | clear advantage for M4 |
| F2 cross_b2tob1 | not_interruption_sign | M4-M1 | -102.3 | 6.3 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F2 cross_b2tob1 | not_interruption_sign | M3-M2 | -6.5 | 2.6 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F2 cross_b2tob1 | not_interruption_sign | M2-M1 | -94.4 | 2.5 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F3 honest | valid_at_B0005 | M4-M3 | -30.8 | 7.8 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F3 honest | valid_at_B0005 | M4-M2 | -88.0 | 7.3 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F3 honest | valid_at_B0005 | M4-M1 | -210.6 | 10.3 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F3 honest | valid_at_B0005 | M3-M2 | -57.2 | 5.3 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F3 honest | valid_at_B0005 | M2-M1 | -122.6 | 5.2 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F3 honest | valid_at_B0005 | M4-M5 | -3.9 | 4.9 | M4 lower 5/5, M5 lower 0/5 | no clear difference |
| F3 honest | all | M4-M3 | -30.9 | 7.8 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F3 honest | all | M4-M2 | -88.7 | 7.3 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F3 honest | all | M4-M1 | -210.1 | 10.2 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F3 honest | all | M3-M2 | -57.8 | 5.3 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F3 honest | all | M2-M1 | -121.4 | 5.1 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F3 honest | all | M4-M5 | -3.9 | 5.0 | M4 lower 5/5, M5 lower 0/5 | no clear difference |
| F3 easy | valid_at_B0005 | M4-M3 | 1.6 | 1.9 | M4 lower 1/5, M3 lower 4/5 | no clear difference |
| F3 easy | valid_at_B0005 | M4-M2 | -62.9 | 2.2 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F3 easy | valid_at_B0005 | M4-M1 | -242.8 | 2.3 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F3 easy | valid_at_B0005 | M3-M2 | -64.5 | 0.4 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F3 easy | valid_at_B0005 | M2-M1 | -179.9 | 2.2 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F3 easy | all | M4-M3 | 1.6 | 1.8 | M4 lower 1/5, M3 lower 4/5 | no clear difference |
| F3 easy | all | M4-M2 | -63.3 | 2.1 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F3 easy | all | M4-M1 | -242.3 | 2.4 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F3 easy | all | M3-M2 | -64.8 | 0.4 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F3 easy | all | M2-M1 | -179.0 | 2.2 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F3 cross_b1tob2 | valid_at_B0005 | M4-M3 | -41.1 | 10.7 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F3 cross_b1tob2 | valid_at_B0005 | M4-M2 | -86.2 | 15.9 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F3 cross_b1tob2 | valid_at_B0005 | M4-M1 | -257.3 | 28.3 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F3 cross_b1tob2 | valid_at_B0005 | M3-M2 | -45.0 | 7.3 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F3 cross_b1tob2 | valid_at_B0005 | M2-M1 | -171.1 | 13.8 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F3 cross_b1tob2 | all | M4-M3 | -41.8 | 10.8 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F3 cross_b1tob2 | all | M4-M2 | -87.4 | 16.1 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F3 cross_b1tob2 | all | M4-M1 | -255.5 | 28.3 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F3 cross_b1tob2 | all | M3-M2 | -45.6 | 7.3 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F3 cross_b1tob2 | all | M2-M1 | -168.2 | 13.7 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F3 cross_b2tob1 | valid_at_B0005 | M4-M3 | -1.5 | 5.8 | M4 lower 3/5, M3 lower 2/5 | no clear difference |
| F3 cross_b2tob1 | valid_at_B0005 | M4-M2 | -8.3 | 7.1 | M4 lower 4/5, M2 lower 1/5 | clear advantage for M4 |
| F3 cross_b2tob1 | valid_at_B0005 | M4-M1 | -103.2 | 6.3 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F3 cross_b2tob1 | valid_at_B0005 | M3-M2 | -6.8 | 2.6 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F3 cross_b2tob1 | valid_at_B0005 | M2-M1 | -94.9 | 2.5 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F3 cross_b2tob1 | all | M4-M3 | -1.5 | 5.8 | M4 lower 3/5, M3 lower 2/5 | no clear difference |
| F3 cross_b2tob1 | all | M4-M2 | -8.2 | 7.1 | M4 lower 4/5, M2 lower 1/5 | clear advantage for M4 |
| F3 cross_b2tob1 | all | M4-M1 | -103.5 | 6.2 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F3 cross_b2tob1 | all | M3-M2 | -6.8 | 2.6 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F3 cross_b2tob1 | all | M2-M1 | -95.2 | 2.5 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F4a honest | b1c0_suspect | M4-M3 | -138.1 | 106.3 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F4a honest | b1c0_suspect | M4-M2 | -298.2 | 75.1 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F4a honest | b1c0_suspect | M4-M1 | -515.7 | 84.2 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F4a honest | b1c0_suspect | M3-M2 | -160.0 | 56.7 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F4a honest | b1c0_suspect | M2-M1 | -217.5 | 71.9 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F4a honest | b1c0_suspect | M4-M5 | -27.5 | 30.5 | M4 lower 5/5, M5 lower 0/5 | no clear difference |
| F4a honest | b1c0_other | M4-M3 | -75.7 | 60.9 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F4a honest | b1c0_other | M4-M2 | -238.4 | 58.0 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F4a honest | b1c0_other | M4-M1 | -361.1 | 46.1 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F4a honest | b1c0_other | M3-M2 | -162.7 | 21.9 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F4a honest | b1c0_other | M2-M1 | -122.8 | 51.8 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F4a honest | b1c0_other | M4-M5 | -15.0 | 46.1 | M4 lower 2/5, M5 lower 3/5 | no clear difference |
| F4a easy | b1c0_suspect | M4-M3 | -28.0 | 10.0 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F4a easy | b1c0_suspect | M4-M2 | -214.2 | 41.6 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F4a easy | b1c0_suspect | M4-M1 | -628.2 | 20.2 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F4a easy | b1c0_suspect | M3-M2 | -186.2 | 43.9 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F4a easy | b1c0_suspect | M2-M1 | -414.0 | 30.7 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F4a easy | b1c0_other | M4-M3 | 6.8 | 4.5 | M4 lower 0/5, M3 lower 5/5 | clear advantage for M3 |
| F4a easy | b1c0_other | M4-M2 | -169.1 | 10.7 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F4a easy | b1c0_other | M4-M1 | -434.9 | 17.4 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F4a easy | b1c0_other | M3-M2 | -175.9 | 11.6 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F4a easy | b1c0_other | M2-M1 | -265.8 | 14.0 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F4a cross_b1tob2 | b1c0_suspect | M4-M3 | nan | nan | M4 lower 0/5, M3 lower 0/5 | empty |
| F4a cross_b1tob2 | b1c0_suspect | M4-M2 | nan | nan | M4 lower 0/5, M2 lower 0/5 | empty |
| F4a cross_b1tob2 | b1c0_suspect | M4-M1 | nan | nan | M4 lower 0/5, M1 lower 0/5 | empty |
| F4a cross_b1tob2 | b1c0_suspect | M3-M2 | nan | nan | M3 lower 0/5, M2 lower 0/5 | empty |
| F4a cross_b1tob2 | b1c0_suspect | M2-M1 | nan | nan | M2 lower 0/5, M1 lower 0/5 | empty |
| F4a cross_b1tob2 | b1c0_other | M4-M3 | nan | nan | M4 lower 0/5, M3 lower 0/5 | empty |
| F4a cross_b1tob2 | b1c0_other | M4-M2 | nan | nan | M4 lower 0/5, M2 lower 0/5 | empty |
| F4a cross_b1tob2 | b1c0_other | M4-M1 | nan | nan | M4 lower 0/5, M1 lower 0/5 | empty |
| F4a cross_b1tob2 | b1c0_other | M3-M2 | nan | nan | M3 lower 0/5, M2 lower 0/5 | empty |
| F4a cross_b1tob2 | b1c0_other | M2-M1 | nan | nan | M2 lower 0/5, M1 lower 0/5 | empty |
| F4a cross_b2tob1 | b1c0_suspect | M4-M3 | -7.0 | 21.9 | M4 lower 3/5, M3 lower 2/5 | no clear difference |
| F4a cross_b2tob1 | b1c0_suspect | M4-M2 | -69.4 | 23.2 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F4a cross_b2tob1 | b1c0_suspect | M4-M1 | -179.6 | 22.7 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F4a cross_b2tob1 | b1c0_suspect | M3-M2 | -62.4 | 5.8 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F4a cross_b2tob1 | b1c0_suspect | M2-M1 | -110.2 | 4.1 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F4a cross_b2tob1 | b1c0_other | M4-M3 | -5.0 | 27.0 | M4 lower 3/5, M3 lower 2/5 | no clear difference |
| F4a cross_b2tob1 | b1c0_other | M4-M2 | -27.8 | 27.9 | M4 lower 4/5, M2 lower 1/5 | no clear difference |
| F4a cross_b2tob1 | b1c0_other | M4-M1 | -121.8 | 27.0 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F4a cross_b2tob1 | b1c0_other | M3-M2 | -22.9 | 2.3 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F4a cross_b2tob1 | b1c0_other | M2-M1 | -93.9 | 1.3 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F4b honest | b1c0_all | M4-M3 | -92.4 | 72.4 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F4b honest | b1c0_all | M4-M2 | -254.4 | 61.5 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F4b honest | b1c0_all | M4-M1 | -402.5 | 55.5 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F4b honest | b1c0_all | M3-M2 | -162.0 | 30.2 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F4b honest | b1c0_all | M2-M1 | -148.1 | 56.9 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F4b honest | b1c0_all | M4-M5 | -18.3 | 41.5 | M4 lower 3/5, M5 lower 2/5 | no clear difference |
| F4b honest | not_b1c0 | M4-M3 | -29.1 | 6.9 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F4b honest | not_b1c0 | M4-M2 | -83.7 | 6.1 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F4b honest | not_b1c0 | M4-M1 | -204.3 | 9.1 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F4b honest | not_b1c0 | M3-M2 | -54.6 | 4.9 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F4b honest | not_b1c0 | M2-M1 | -120.6 | 5.3 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F4b honest | not_b1c0 | M4-M5 | -3.5 | 3.9 | M4 lower 5/5, M5 lower 0/5 | no clear difference |
| F4b easy | b1c0_all | M4-M3 | -2.9 | 3.4 | M4 lower 4/5, M3 lower 1/5 | no clear difference |
| F4b easy | b1c0_all | M4-M2 | -182.6 | 13.3 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F4b easy | b1c0_all | M4-M1 | -489.7 | 13.0 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F4b easy | b1c0_all | M3-M2 | -179.7 | 11.2 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F4b easy | b1c0_all | M2-M1 | -307.1 | 10.1 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F4b easy | not_b1c0 | M4-M3 | 1.7 | 1.8 | M4 lower 0/5, M3 lower 5/5 | no clear difference |
| F4b easy | not_b1c0 | M4-M2 | -59.7 | 1.8 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F4b easy | not_b1c0 | M4-M1 | -234.9 | 2.5 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F4b easy | not_b1c0 | M3-M2 | -61.4 | 0.3 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F4b easy | not_b1c0 | M2-M1 | -175.2 | 2.3 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F4b cross_b1tob2 | b1c0_all | M4-M3 | nan | nan | M4 lower 0/5, M3 lower 0/5 | empty |
| F4b cross_b1tob2 | b1c0_all | M4-M2 | nan | nan | M4 lower 0/5, M2 lower 0/5 | empty |
| F4b cross_b1tob2 | b1c0_all | M4-M1 | nan | nan | M4 lower 0/5, M1 lower 0/5 | empty |
| F4b cross_b1tob2 | b1c0_all | M3-M2 | nan | nan | M3 lower 0/5, M2 lower 0/5 | empty |
| F4b cross_b1tob2 | b1c0_all | M2-M1 | nan | nan | M2 lower 0/5, M1 lower 0/5 | empty |
| F4b cross_b1tob2 | not_b1c0 | M4-M3 | -41.8 | 10.8 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F4b cross_b1tob2 | not_b1c0 | M4-M2 | -87.4 | 16.1 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F4b cross_b1tob2 | not_b1c0 | M4-M1 | -255.5 | 28.3 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F4b cross_b1tob2 | not_b1c0 | M3-M2 | -45.6 | 7.3 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F4b cross_b1tob2 | not_b1c0 | M2-M1 | -168.2 | 13.7 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F4b cross_b2tob1 | b1c0_all | M4-M3 | -5.5 | 25.4 | M4 lower 3/5, M3 lower 2/5 | no clear difference |
| F4b cross_b2tob1 | b1c0_all | M4-M2 | -39.0 | 26.4 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F4b cross_b2tob1 | b1c0_all | M4-M1 | -137.2 | 25.8 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F4b cross_b2tob1 | b1c0_all | M3-M2 | -33.4 | 3.1 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F4b cross_b2tob1 | b1c0_all | M2-M1 | -98.3 | 1.1 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F4b cross_b2tob1 | not_b1c0 | M4-M3 | -1.3 | 5.3 | M4 lower 2/5, M3 lower 3/5 | no clear difference |
| F4b cross_b2tob1 | not_b1c0 | M4-M2 | -6.8 | 6.5 | M4 lower 4/5, M2 lower 1/5 | clear advantage for M4 |
| F4b cross_b2tob1 | not_b1c0 | M4-M1 | -101.9 | 5.6 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F4b cross_b2tob1 | not_b1c0 | M3-M2 | -5.5 | 2.5 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F4b cross_b2tob1 | not_b1c0 | M2-M1 | -95.1 | 2.5 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F5 honest | batch2_with_dip_cells | M4-M3 | -13.7 | 2.8 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F5 honest | batch2_with_dip_cells | M4-M2 | -71.5 | 2.7 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F5 honest | batch2_with_dip_cells | M4-M1 | -176.4 | 3.5 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F5 honest | batch2_with_dip_cells | M3-M2 | -57.8 | 2.9 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F5 honest | batch2_with_dip_cells | M2-M1 | -104.9 | 6.0 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F5 honest | batch2_with_dip_cells | M4-M5 | -1.8 | 1.2 | M4 lower 4/5, M5 lower 1/5 | clear advantage for M4 |
| F5 honest | batch2_without_dip_cells | M4-M3 | -15.2 | 2.7 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F5 honest | batch2_without_dip_cells | M4-M2 | -63.5 | 4.8 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F5 honest | batch2_without_dip_cells | M4-M1 | -172.7 | 4.9 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F5 honest | batch2_without_dip_cells | M3-M2 | -48.3 | 3.9 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F5 honest | batch2_without_dip_cells | M2-M1 | -109.2 | 8.8 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F5 honest | batch2_without_dip_cells | M4-M5 | -1.3 | 0.5 | M4 lower 5/5, M5 lower 0/5 | clear advantage for M4 |
| F5 easy | batch2_with_dip_cells | M4-M3 | 1.4 | 0.6 | M4 lower 0/5, M3 lower 5/5 | clear advantage for M3 |
| F5 easy | batch2_with_dip_cells | M4-M2 | -52.9 | 0.6 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F5 easy | batch2_with_dip_cells | M4-M1 | -190.5 | 3.3 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F5 easy | batch2_with_dip_cells | M3-M2 | -54.3 | 0.9 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F5 easy | batch2_with_dip_cells | M2-M1 | -137.5 | 2.8 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F5 easy | batch2_without_dip_cells | M4-M3 | 1.7 | 0.8 | M4 lower 0/5, M3 lower 5/5 | clear advantage for M3 |
| F5 easy | batch2_without_dip_cells | M4-M2 | -49.4 | 1.2 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F5 easy | batch2_without_dip_cells | M4-M1 | -189.0 | 3.5 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F5 easy | batch2_without_dip_cells | M3-M2 | -51.2 | 1.4 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F5 easy | batch2_without_dip_cells | M2-M1 | -139.5 | 3.5 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F5 cross_b1tob2 | batch2_with_dip_cells | M4-M3 | -41.8 | 10.8 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F5 cross_b1tob2 | batch2_with_dip_cells | M4-M2 | -87.4 | 16.1 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F5 cross_b1tob2 | batch2_with_dip_cells | M4-M1 | -255.5 | 28.3 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F5 cross_b1tob2 | batch2_with_dip_cells | M3-M2 | -45.6 | 7.3 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F5 cross_b1tob2 | batch2_with_dip_cells | M2-M1 | -168.2 | 13.7 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |
| F5 cross_b1tob2 | batch2_without_dip_cells | M4-M3 | -44.2 | 10.2 | M4 lower 5/5, M3 lower 0/5 | clear advantage for M4 |
| F5 cross_b1tob2 | batch2_without_dip_cells | M4-M2 | -78.3 | 15.1 | M4 lower 5/5, M2 lower 0/5 | clear advantage for M4 |
| F5 cross_b1tob2 | batch2_without_dip_cells | M4-M1 | -259.6 | 27.7 | M4 lower 5/5, M1 lower 0/5 | clear advantage for M4 |
| F5 cross_b1tob2 | batch2_without_dip_cells | M3-M2 | -34.1 | 7.5 | M3 lower 5/5, M2 lower 0/5 | clear advantage for M3 |
| F5 cross_b1tob2 | batch2_without_dip_cells | M2-M1 | -181.4 | 13.5 | M2 lower 5/5, M1 lower 0/5 | clear advantage for M2 |

</details>

## Table U. Uncertainty (honest exam): disagreement of the 5 seed copies

Statistic as proposed in the plan (section 3; Claude's proposal, not changed by Ansh before Step 6B): for each test window the sd of the 5 seed predictions; its mean; and the Spearman rank correlation between that sd and the absolute error of the 5-seed mean prediction.

| Model | Windows | Mean sd of the 5 predictions (cycles) | Spearman rho (sd vs error) |
|---|---|---|---|
| M4 CNN | 51714 | 40.8 | 0.625 |
| M5 CNN without physics numbers | 51714 | 44.5 | 0.651 |

## Files

All in `results/step6/`: `scores_per_seed.csv` (every model, exam, variant, subset and seed), `table1_honest.csv`, `table2_easy.csv`, `table3_cross_batch.csv`, `table4_pairwise.csv`, `table5_leak.csv`, `table6_batch_shortcut.csv`, `table7_side_check.csv`, `flag_tables_F1_F5.csv`, `flag_pairwise.csv`, `tableU_uncertainty.csv`, `integrity_files.csv`, `integrity_runs.csv`.
