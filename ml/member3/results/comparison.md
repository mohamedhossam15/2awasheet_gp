# Clearance detection: raw only vs with smoothed data

Out-of-fold, 5 match-grouped folds, against all 2,956 CL events. Kick moments come from the raw ball in both variants; both use the smoothed player positions. The second variant adds ballsSmoothed features. Note: ballsSmoothed is post-processed with the event annotations.

| Stage | Metric | Raw only | With smoothed data |
|---|---|---|---|
| Coverage | CL events with a kick-moment candidate | 88.8% | 88.8% |
| Detection (moment + player) | Precision | 0.217 | 0.364 |
| Detection (moment + player) | Recall (of 2,956) | 0.224 | 0.361 |
| Detection (moment + player) | F1 | 0.220 | 0.363 |
| Detection (moment + player) | Max reachable recall | 0.490 | 0.615 |
| Detection (moment + player) | Precision at 50% recall | n/a | 20.9% |
| Detection (moment + player) | Precision at 80% recall | n/a | n/a |
| Detection (moment + player) | Accuracy (always-no baseline) | 98.4% (98.8%) | 98.7% (98.8%) |
| Detection (moment only) | Precision / Recall / F1 | 0.403 / 0.415 / 0.409 | 0.523 / 0.519 / 0.521 |
| Detection (moment only) | Precision at 50% / 80% recall | 31.6% / 8.1% | 55.8% / 16.4% |
| Clearer | Top-1 on all CL moments (nearest baseline) | 55.1% (26.7%) | 69.3% (26.7%) |
| Clearer | Top-2 on all CL moments (nearest baseline) | 73.4% (48.1%) | 82.1% (48.1%) |
| Clearer | Top-1 on detected CL moments | 53.8% | 69.6% |
| Outcome | Accuracy (majority baseline) | 82.5% (64.3%) | 87.2% (64.3%) |
| Outcome | Balanced accuracy | 0.347 | 0.435 |
| Outcome | Macro-F1 | 0.344 | 0.456 |
| Outcome | Recall P / O / B / S | 95.5% / 75.2% / 2.7% / 0.0% | 95.9% / 86.6% / 26.1% / 8.7% |
| Outcome | Accuracy over all 2,956 (no candidate = wrong) | 73.3% | 77.4% |
| Outcome | Accuracy on detected hits | 87.1% | 89.7% |

## What happened to the 2,956 clearances

| Result | Raw only | With smoothed data |
|---|---|---|
| ranker picked another player | 1178 | 807 |
| detector score below threshold | 787 | 751 |
| hit | 661 | 1068 |
| no candidate (coverage) | 330 | 330 |

## False alarms: what they are in the event file

| False alarm is | Raw only | With smoothed data |
|---|---|---|
| nothing (no event matched) | 925 (39%) | 593 (32%) |
| CL, wrong player | 567 (24%) | 467 (25%) |
| PA | 469 (20%) | 392 (21%) |
| CH | 138 (6%) | 138 (7%) |
| RE | 134 (6%) | 185 (10%) |
| SH | 60 (3%) | 45 (2%) |
| IT | 48 (2%) | 11 (1%) |
| CR | 27 (1%) | 20 (1%) |
| TC | 17 (1%) | 16 (1%) |
| BC | 1 (0%) | 0 |

## Recall by outcome

| Outcome | Raw only | With smoothed data |
|---|---|---|
| B | 8.4% | 17.5% |
| D | 0.0% | 0.0% |
| O | 20.2% | 31.1% |
| P | 24.5% | 40.2% |
| S | 22.2% | 34.3% |