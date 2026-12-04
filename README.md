# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kombeltugumuda-gif/undervisited-radar-roblox/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kombeltugumuda-gif/undervisited-radar-roblox/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500, 15 paid places). The program runs fully offline: it takes one
snapshot from `/input/<id>.in` and answers with `{"ranked": [...]}` —
up to ten game ids it expects to pass 100,000 visits within 30 days,
strongest candidate first — written to `/output/<id>.out`. Only the
Python 3.13 standard library is used, the output is deterministic,
there are no network calls, and a case takes about 0.1 s (limit 2 s).

## How the ranking works

1. **A per-game sketch.** Each game's 14 days of visit counts are
   compressed into a handful of numbers: the log-scale trend of its
   daily growth over the days it was active, where the last day and
   the last three days sit, how the recent days stack up against the
   opening week, the fraction of consecutive days that rose, the
   typical day-to-day log step, and a 30-day exponential projection
   of daily visits. The sketch also records the game's age, the share
   of its visitors who favourited it, and its average session length
   — the simulation's "staying power" signals. On top of that, every
   game gets its percentile of recent level and of growth trend among
   the eligible games in the same snapshot.
2. **A weekly backdrop.** Four snapshot-wide numbers set the scene:
   the drift of total platform visits, the drift of the games already
   established (25,000 visits or more), and the median and mean of
   the per-game growth trends. Together they separate a viral week
   (drift climbing) from a flat one and from a week where nothing is
   going to break out (drift falling).
3. **A fitted classifier.** A gradient-boosted-tree model — 300
   depth-2 trees stored in `model.json`, fitted on the kit's 12
   public practice snapshots — turns those 22 numbers into a
   probability of passing 100,000 visits within 30 days. `main.py`
   replays the trees in plain Python; its probabilities match
   scikit-learn's exactly (0.0 difference on all 12 practice
   snapshots).
4. **The listing rule.** Only games under 25,000 visits are eligible.
   Games with probability at least 0.40 are listed, best first, at
   most ten. Low-confidence padding costs points (the score divides by
   the longer of picks and breakouts), so short confident lists win on
   quiet weeks. When the week-level drift marks a no-breakout week —
   established games drifting down *and* the typical game slope
   negative — the answer is the empty list, which scores 1 there
   while any pick scores 0. When no game reaches 0.40 and the week is
   not a no-breakout week, the single best game is listed if its
   probability is at least 0.25.

## Local results

- `makefun grade-local --driver process`: **13/13 dev tests passed,
  100/100 points** (ex1 4/4, p01–p12 8/8 each). The L1 regrade
  reproduces the same output byte for byte (deterministic).
- An honest generalisation estimate — leave-one-snapshot-out cross
  validation, retraining the model without the held-out week — gives
  a total of 8.55/12, with **12/12 practice cases passing the 0.4
  bar** (breakout weeks 0.45–0.77, no-breakout weeks 1.0). The
  100/100 above is in-sample (the final model was trained on all
  12 weeks), so hidden-test scores should land near the CV numbers,
  not at 1.0.

## Files

- `main.py` — the entry point (Python 3.13, standard library only).
- `model.json` — the fitted gradient-boosted trees plus bin thresholds
  (a text data file read by `main.py`).
- `LICENSE` — MIT. `.makefun/owner.json` — the wallet claim file.

## Submission

Entry by [@blank56](https://make.fun/u/blank56) — built and recorded under a sealed make.fun session.
