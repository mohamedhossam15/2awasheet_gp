# Clearer ranker v2: current with_smoothed vs improved

Out-of-fold, 5 match-grouped folds (nested for the pipeline), against all 2,956 CL events.

| Metric | Current with_smoothed | Improved (v2 ranker) |
|---|---|---|
| Clearer top-1 (all CL moments) | 69.3% | 71.2% |
| Clearer top-2 (all CL moments) | 82.1% | 82.9% |
| Clearing-team accuracy | 97.0% | 98.1% |
| Nearest-player baseline top-1 / top-2 | 26.7% / 48.1% | 26.7% / 48.1% |
| Detection, moment + player: precision | 0.364 | 0.385 |
| Detection, moment + player: recall (of 2,956) | 0.361 | 0.367 |
| Detection, moment + player: F1 | 0.363 | 0.376 |
| Detection, moment + player: max reachable recall | 0.615 | 0.633 |
| Detection, moment only: precision | 0.523 | 0.538 |
| Detection, moment only: recall | 0.519 | 0.514 |
| Detection, moment only: F1 | 0.521 | 0.526 |
| Outcome accuracy (majority baseline 64.3%) | 87.2% | 87.8% |
| Outcome balanced accuracy / macro-F1 | 0.435 / 0.456 | 0.454 / 0.481 |
| CL events hit / ranker wrong / below threshold / no candidate | 1068 / 807 / 751 / 330 | 1085 / 756 / 785 / 330 |

## Ranker-only evaluation (clearance moments)

| Variant | top-1 | top-2 | team | headers top-1 | feet top-1 | after challenge top-1 |
|---|---|---|---|---|---|---|
| baseline (current) | 0.694 | 0.820 | 0.971 | 0.605 | 0.768 | 0.649 |
| + all ideas 1-4 | 0.692 | 0.820 | 0.971 | 0.611 | 0.763 | 0.632 |
| + all, split high/ground | 0.693 | 0.823 | 0.968 | 0.615 | 0.761 | 0.639 |
| + all, team-first hard | 0.704 | 0.826 | 0.981 | 0.627 | 0.773 | 0.676 |
| + all, team-first soft | 0.703 | 0.827 | 0.980 | 0.626 | 0.773 | 0.674 |
| baseline + high | 0.695 | 0.822 | 0.972 | 0.606 | 0.770 | 0.651 |
| baseline + landing | 0.685 | 0.820 | 0.970 | 0.596 | 0.763 | 0.632 |
| baseline + speed | 0.704 | 0.826 | 0.970 | 0.618 | 0.779 | 0.651 |
| baseline + path | 0.697 | 0.824 | 0.971 | 0.612 | 0.768 | 0.655 |
| baseline + team_rk | 0.692 | 0.820 | 0.970 | 0.607 | 0.766 | 0.643 |
| team_hard all - high | 0.705 | 0.831 | 0.981 | 0.627 | 0.775 | 0.674 |
| team_hard all - landing | 0.708 | 0.829 | 0.981 | 0.625 | 0.781 | 0.681 |
| team_hard all - speed | 0.696 | 0.829 | 0.981 | 0.615 | 0.768 | 0.660 |
| team_hard all - path | 0.706 | 0.830 | 0.981 | 0.622 | 0.780 | 0.670 |
| team_hard all - team_rk | 0.712 | 0.827 | 0.981 | 0.633 | 0.782 | 0.677 |
| team_hard + speed | 0.716 | 0.827 | 0.981 | 0.629 | 0.792 | 0.677 |
| team_hard + speed + path | 0.710 | 0.822 | 0.981 | 0.622 | 0.790 | 0.666 |
| team_hard + speed + path + high | 0.711 | 0.830 | 0.981 | 0.624 | 0.787 | 0.670 |
| team_soft + speed + path | 0.710 | 0.824 | 0.980 | 0.621 | 0.790 | 0.664 |
| single + speed + path | 0.706 | 0.823 | 0.971 | 0.614 | 0.787 | 0.655 |