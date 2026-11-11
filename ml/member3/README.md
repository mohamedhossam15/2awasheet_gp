# Member 3: Clearances

Finding PFF FC **clearance** events (`CL`) in FIFA World Cup 2022 tracking data, and predicting
**who cleared the ball** (`clearerPlayerId`) and **what happened next** (`clearanceOutcomeType`).
PFF's event data is used only as training labels and to score the models.

Every number below comes from matches the models **did not see**: 5-fold cross-validation split
by match (64 matches), always counted against **all 2,956 clearances** in the event files.

## Results

| | Raw ball only | + smoothed data | + smoothed data, ranker v2 |
|---|---|---|---|
| Clearances with a kick-moment candidate (max recall) | 88.8% | 88.8% | 88.8% |
| **Detection F1** (right moment **and** right player) | 0.220 | 0.363 | **0.376** |
| Precision / recall | 0.217 / 0.224 | 0.364 / 0.361 | 0.385 / 0.367 |
| Detection F1, right moment only | 0.409 | 0.521 | 0.526 |
| **Clearer, top-1** (nearest-player baseline 26.7%) | 55.1% | 69.3% | **71.2%** |
| Clearer, top-2 (nearest-player baseline 48.1%) | 73.4% | 82.1% | 82.9% |
| Clearing team correct | 97.0% | 97.0% | 98.1% |
| **Outcome accuracy** (always "P" baseline 64.3%) | 82.5% | 87.2% | **87.8%** |
| Outcome recall P / O / B / S | 96 / 75 / 3 / 0% | 96 / 87 / 26 / 9% | 96 / 87 / 31 / 13% |

Full tables, error analysis and the ranker experiments: [results/comparison.md](results/comparison.md),
[results/with_smoothed_v2/comparison_v2.md](results/with_smoothed_v2/comparison_v2.md),
`results/*/metrics.json`.

**Accuracy is not a useful measure here:** only about 1% of kick moments are clearances, so
"never a clearance" already scores 98.8%. Precision, recall and F1 are the numbers to read.

## The smoothed ball

PFF's `ballsSmoothed` is post-processed **with the event annotations**: the smoothed ball is
snapped onto the player PFF marked as on the ball, and 75-95% of its snap start/end points fall
within one frame of an event timestamp (about 3% by chance). It is also physically wrong in the
air. The smoothed **player** positions do not show this.

* **Raw ball only** is the strict setting: no information from the event file can reach the model.
* **+ smoothed data** was allowed by our supervisor. It is reported next to the raw-only result
  so the difference is visible. Part of its gain comes from the event-derived snapping, not from
  better tracking.

Kick moments are always found with the **raw** ball (its coverage is higher).

## How it works

1. **Kick moments** (`candidates.py`): moments where the raw ball's velocity changes by at least
   2.5 m/s within 0.2 s (vertical speed included, so headers count). Every player within 15 m
   is a candidate. That gives about 31,000 (moment, player) rows per match, and 88.8% of
   clearances have the right player within 0.5 s.
2. **Features** (`features.py`): the ball's speed, height and direction after the kick relative
   to the kicker's own goal, the zone, opponents' pressure, where the ball lands, who touches it
   next, and whether it leaves the pitch. For each candidate: distance to the ball before, at and
   after the kick, approach speed, and goal-side position. With smoothed data: distance to the
   smoothed ball and whether it sits on that player.
3. **Models** (`model.py`, scikit-learn gradient boosting):
   * **Touch ranker:** who touched the ball, trained on every PFF touch event.
   * **Clearer ranker:** "if this is a clearance, who cleared it?", trained on clearances
     only. v2 (`ranker_v2.py`) picks the clearing team first, then the player within the team,
     and adds each candidate's speed toward the ball in the last second.
   * **Detector:** is this kick moment a clearance? It uses the predicted clearer's team for the
     team-dependent features.
   * **Outcome:** P (to a player), O (out of play), B (blocked), S (stoppage). D is grouped as
     "other".

   Ranker outputs reach the detector through **nested** cross-validation, so a test match never
   leaks in through them. The detector threshold of each fold is chosen on its training matches.

## Live demo in the replay app

The replay app (`apps/web`) has a **Clearances** filter. A predicted clearance draws a **cyan
ring** around the clearer, and the timeline label shows the predicted outcome, the detector
score, and whether PFF agrees (✓ / ✗, shown for checking only).

Argentina vs Saudi Arabia (match 3816), 10:47: the model finds Rodrigo de Paul's clearance
(cyan ring, at the ball). It predicts 45 clearances in this match, 19 of them exactly as PFF
(same moment and player).

![Predicted clearance on the pitch](figures/demo_3816_pitch.png)

![Clearances in the event timeline](figures/demo_3816_timeline.png)

**1. Write the predicted clearances of a match** (needs the pipeline outputs, see below):

```bash
python export_events.py --game 3816 --out 3816_member3_clearances.json
```

The predictions are out-of-fold: the match was scored by models trained without it.

**2. Show it:**

```bash
corepack enable
pnpm install
pnpm dev            # open http://localhost:5173
```

Choose the match's tracking file (`3816.jsonl`), its metadata (`3816.json`), and
`3816_member3_clearances.json` as the events file, then pick **Clearances**. Load PFF's own
event file instead to compare with the annotators' clearances.

## Run it

```bash
pip install -r requirements.txt
python download_data.py            # PFF WC2022 data -> data/ (about 4 GB)
python cache_tracking.py           # tracking -> cache/tracking/*.npz
python events.py                   # answer key -> cache/events.csv
python candidates.py --all         # kick-moment candidates + coverage
python features.py --all           # features per moment and per candidate
python model.py                    # raw ball only        -> clearance_results/raw_only
python model.py --smoothed         # + smoothed data      -> clearance_results/with_smoothed
python model.py --v2               # + smoothed, ranker v2 -> clearance_results/with_smoothed_v2
python eval_ranker_v2.py           # ranker experiments
python compare.py; python compare_v2.py
```

Each `model.py` run takes about 13 minutes on a laptop CPU. Match data, caches and trained
models are not committed.

## Limits

* The raw ball is 2-5 m off, worse in the air, so picking the clearer is the main bottleneck:
  even a perfect detector could reach only 49% (raw) / 63% (smoothed, v2) recall.
* Remaining clearer errors are almost all **teammates**, mostly on headers (about 37% wrong).
* False alarms (v2): 32% have no PFF event (often a second kick moment of the same clearance),
  25% are real clearances given to the wrong player, 21% are passes (mostly long balls from the
  defence, which PFF calls passes because the player was trying to find a teammate; tracking
  cannot see that intent), 11% rebounds, 7% challenges.
* Outcomes B (blocked) and S (stoppage) are rare and mostly predicted as P.
