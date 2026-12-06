"""Breakout forecasting for the Undervisited Radar competition.

Reads one snapshot (a dict with a "games" list) and returns a ranked
shortlist of at most 10 eligible game ids most likely to reach 100,000
visits within the 30 days after the snapshot.

Method: two models fitted offline on the 12 public practice snapshots,
using 22 per-game features (see features() below):
  * ridge regression (lambda 10) predicting log1p(day-30 visits);
  * logistic regression (L2 3.0) predicting P(breakout).
A game is ranked by predicted_visits * (0.25 + P_breakout) and is only
listed when its predicted day-30 visits reach 50,000. When even the
best predicted day-30 visits in the snapshot are under 55,000, the
answer is an empty list. A second empty-list rule guards no-breakout
weeks: when fewer than 30 eligible games reach P_breakout 0.5, the
week has too little broad support for a breakout and the answer is
empty too. (On the 12 practice snapshots that rule empties one of
the three no-breakout weeks and leaves every breakout week untouched;
the other two no-breakout weeks look hotter than a real quiet
breakout week on every signal we tested, so no snapshot-level rule
can empty them without also emptying real breakout weeks.)
That second rule only applies to full-size snapshots (at least 50
eligible games), so tiny toy snapshots such as the sponsor example
are unaffected.

Pure Python standard library, deterministic, no clock, no network.
"""

import json
import math
import os
import statistics

_WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "weights.json")

with open(_WEIGHTS_PATH, "r", encoding="utf-8") as _fh:
    _W = json.load(_fh)

RIDGE_W = _W["ridge_w"]
RIDGE_YM = _W["ridge_ym"]
RIDGE_MU = _W["ridge_mu"]
RIDGE_SD = _W["ridge_sd"]
LOG_W = _W["log_w"]
LOG_B = _W["log_b"]
LOG_MU = _W["log_mu"]
LOG_SD = _W["log_sd"]

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
MIN_PREDICTED = 50000
EMPTY_IF_BEST_BELOW = 55000
MIN_STRONG_CANDIDATES = 30  # eligible games with P_breakout >= 0.5
MIN_GAMES_FOR_SUPPORT_GATE = 50  # apply the support gate only to full weeks
MAX_PICKS = 10


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _slope(xs, ys):
    """Least-squares slope of ys on xs; 0.0 when it is not defined."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = _mean(xs)
    my = _mean(ys)
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den > 0 else 0.0


def features(game, median_last3):
    """The 22 features, in the order the model was fitted on."""
    daily = [float(v) for v in game.get("daily_visits", [])]
    n = len(daily)
    last3 = daily[-3:] if n >= 3 else daily[:]
    last7 = daily[-7:] if n >= 7 else daily[:]
    first7 = daily[:7]
    visits = float(game.get("visits", 0))
    favorites = float(game.get("favorites", 0))
    session = float(game.get("avg_session_min", 0.0))
    dsr = int(game.get("days_since_release", 1))

    mean3 = _mean(last3)
    mean7 = _mean(last7)
    mean_first7 = _mean(first7)

    f1 = math.log1p(mean3)
    f2 = math.log1p(mean7)
    f3 = math.log1p(daily[-1]) if n else 0.0

    # 4: log-linear slope over days with visits > 0 (0 if < 4 such days)
    pos_idx = [i for i, v in enumerate(daily) if v > 0]
    if len(pos_idx) >= 4:
        f4 = _slope([float(i) for i in pos_idx],
                    [math.log(daily[i]) for i in pos_idx])
    else:
        f4 = 0.0

    # 5: same slope over the last 7 days, using log(max(v, 1))
    f5 = _slope([float(i) for i in range(len(last7))],
                [math.log(max(v, 1.0)) for v in last7])

    f6 = math.log1p(visits)
    f7 = favorites / max(visits, 1.0) * 100.0
    f8 = session
    f9 = math.log1p(float(dsr))
    f10 = max(daily) / max(mean7, 1.0) if n else 0.0
    if last7:
        var7 = sum((v - mean7) ** 2 for v in last7) / len(last7)
        f11 = math.sqrt(var7) / max(mean7, 1.0)
    else:
        f11 = 0.0
    gap = float(BREAKOUT_VISITS) - visits
    f12 = math.log(max(gap / max(30.0 * mean3, 1.0), 1e-3))
    f13 = mean7 / max(mean_first7, 1.0)
    f14 = mean3 / max(median_last3, 1.0)
    f15 = float(len(pos_idx))
    f16 = f1 * f4
    f17 = f1 * (1.0 if dsr <= 14 else 0.0)
    f18 = f4 * f8
    f19 = f8 * f1
    f20 = f1 - f12
    if n >= 3:
        f21 = 1.0 if (daily[-1] > daily[-2] > daily[-3]) else 0.0
    else:
        f21 = 0.0
    f22 = sum(last3) / max(sum(daily), 1.0)

    return [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10,
            f11, f12, f13, f14, f15, f16, f17, f18, f19, f20,
            f21, f22]


def _predict(feats):
    """Return (predicted day-30 visits, P(breakout)) for one feature row."""
    z_ridge = [(f - mu) / sd for f, mu, sd in zip(feats, RIDGE_MU, RIDGE_SD)]
    log_pred = RIDGE_YM + sum(w * z for w, z in zip(RIDGE_W, z_ridge))
    pred_visits = math.expm1(log_pred)
    z_log = [(f - mu) / sd for f, mu, sd in zip(feats, LOG_MU, LOG_SD)]
    z = LOG_B + sum(w * x for w, x in zip(LOG_W, z_log))
    if z >= 0:
        p = 1.0 / (1.0 + math.exp(-z))
    else:
        ez = math.exp(z)
        p = ez / (1.0 + ez)
    return pred_visits, p


def shortlist(snapshot):
    """Rank the eligible games of one snapshot; at most 10 ids."""
    games = snapshot.get("games", []) if isinstance(snapshot, dict) else []
    eligible = [g for g in games
                if isinstance(g, dict) and g.get("visits", 0) < ELIGIBLE_VISITS]
    if not eligible:
        return []

    median_last3 = statistics.median(
        [_mean([float(v) for v in g.get("daily_visits", [])[-3:]])
         for g in eligible]
    )

    scored = []
    best_pred = 0.0
    strong = 0
    for game in eligible:
        feats = features(game, median_last3)
        pred_visits, p_break = _predict(feats)
        if pred_visits > best_pred:
            best_pred = pred_visits
        if p_break >= 0.5:
            strong += 1
        if pred_visits >= MIN_PREDICTED:
            key = pred_visits * (0.25 + p_break)
            scored.append((key, game["id"]))

    if best_pred < EMPTY_IF_BEST_BELOW:
        return []
    if len(eligible) >= MIN_GAMES_FOR_SUPPORT_GATE and \
            strong < MIN_STRONG_CANDIDATES:
        return []

    scored.sort(key=lambda item: item[0], reverse=True)
    return [gid for _, gid in scored[:MAX_PICKS]]
