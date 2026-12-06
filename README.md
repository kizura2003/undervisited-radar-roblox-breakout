# Undervisited Radar: Rank the Next Roblox Breakout

[![Competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kizura2003/undervisited-radar-roblox-breakout/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kizura2003/undervisited-radar-roblox-breakout/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A program that reads one snapshot of Roblox game records and ranks the
under-25,000-visit games most likely to pass 100,000 visits within the
30 days after the snapshot.

## How it works

For each eligible game it computes 22 features from the last 14 days of
daily visits (recent volume, log-linear growth slopes, spike and
volatility ratios, favorites share, session length, age, and how far the
game still is from 100,000 visits at its current pace). Two models,
fitted offline on the 12 public practice snapshots, score every game:

- a ridge regression (lambda 10) predicting log1p(day-30 visits);
- a logistic regression (L2 3.0) predicting P(breakout).

Games are ranked by `predicted_visits * (0.25 + P_breakout)`. A game is
only listed when its predicted day-30 visits reach 50,000, and when even
the best predicted visits in a snapshot are under 55,000 the answer is
an empty list (a quiet week where nothing is close to breaking out).

## Running it

```sh
python3 main.py
```

The program reads every `<id>.in` file from `$MAKEFUN_INPUT_DIR`
(default `/input`) and writes the matching `<id>.out` file with
`{"ranked": [...]}` to `$MAKEFUN_OUTPUT_DIR` (default `/output`).
Pure Python standard library, deterministic, no network, and fast
(well under the 2-second cap per snapshot).

## Files

- `main.py` — entrypoint: snapshot files in, answer files out.
- `predictor.py` — feature extraction, the two models, and ranking.
- `weights.json` — fitted model weights (ridge + logistic), produced
  from the 12 public practice snapshots.
- `LICENSE` — MIT.

Built for the [Undervisited Radar bounty on make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
