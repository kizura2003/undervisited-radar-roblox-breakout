"""Breakout prediction for the Undervisited Radar snapshots.

A snapshot lists simulated Roblox games. Any game still under 25,000
total visits is a candidate; it breaks out if its visits reach 100,000
by the end of the 30 days after the snapshot. This module scores every
candidate and returns the ranked shortlist (strongest first, at most
ten ids), or an empty list for a snapshot where nothing looks close
to breaking out.

The scoring blends two small models that were fitted beforehand on
the competition's twelve practice snapshots, whose day-30 outcomes
ship in the kit's reference files:

* a ridge regression that predicts the logarithm of a game's day-30
  visits from 22 features describing its last two weeks, and
* a logistic regression that predicts the probability of a breakout
  from the same features.

A candidate's ordering key is predicted_visits * (0.25 + p_breakout).
Candidates are only listed when their predicted day-30 visits reach
50,000; when even the best prediction in a snapshot stays under
55,000 the week is treated as a no-breakout week and the shortlist is
empty. The fitted weights live in weights.json beside this file.

Everything here is deterministic: fixed weights, no randomness, no
clock, standard library only.
"""

import json
import math
import os

VISIT_CAP = 25_000          # candidates must sit below this many visits
BREAKOUT_AT = 100_000       # visits that define a breakout at day 30
LIST_FLOOR = 50_000.0       # predicted visits needed to make the list
QUIET_WEEK_CEILING = 55_000.0  # best prediction under this -> empty list
LIST_SIZE = 10

_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_HERE, "weights.json"), "r", encoding="utf-8") as _fh:
    _W = json.load(_fh)


def _line_slope(xs, ys):
    """Slope of the least-squares line through the points (xs, ys)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    spread = sum((x - mean_x) ** 2 for x in xs)
    if spread == 0:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / spread


def _middle(values):
    ordered = sorted(values)
    n = len(ordered)
    half = n // 2
    if n % 2:
        return ordered[half]
    return (ordered[half - 1] + ordered[half]) / 2.0


def game_features(game, median_recent):
    """The 22 model features for one game, in the fitted order."""
    daily = [float(v) for v in game["daily_visits"]]
    if len(daily) < 14:
        # A series shorter than the window means the game launched
        # inside it; the brief counts the days before release as 0,
        # so pad at the front rather than shifting the recent days.
        daily = [0.0] * (14 - len(daily)) + daily
    recent3 = sum(daily[-3:]) / 3.0
    recent7 = sum(daily[-7:]) / 7.0
    first7 = sum(daily[:7]) / 7.0
    yesterday = daily[-1]

    live_days = [i for i, v in enumerate(daily) if v > 0]
    if len(live_days) >= 4:
        trend = _line_slope(live_days, [math.log(daily[i]) for i in live_days])
    else:
        trend = 0.0
    week_trend = _line_slope(range(7), [math.log(max(v, 1.0)) for v in daily[-7:]])

    peak_ratio = max(daily) / max(recent7, 1.0)
    variance7 = sum((v - recent7) ** 2 for v in daily[-7:]) / 7.0
    wobble = math.sqrt(variance7) / max(recent7, 1.0)

    visits = game["visits"]
    multiple_needed = (BREAKOUT_AT - visits) / max(30.0 * recent3, 1.0)
    log_multiple = math.log(max(multiple_needed, 1e-3))
    fav_pct = game["favorites"] / max(visits, 1) * 100.0
    session = float(game["avg_session_min"])
    age = game["days_since_release"]

    log_recent = math.log1p(recent3)
    just_launched = 1.0 if age <= 14 else 0.0
    rising_streak = 1.0 if daily[-1] > daily[-2] > daily[-3] else 0.0
    late_share = sum(daily[-3:]) / max(sum(daily), 1.0)

    return [
        log_recent,
        math.log1p(recent7),
        math.log1p(yesterday),
        trend,
        week_trend,
        math.log1p(visits),
        fav_pct,
        session,
        math.log1p(age),
        peak_ratio,
        wobble,
        log_multiple,
        recent7 / max(first7, 1.0),
        recent3 / max(median_recent, 1.0),
        float(len(live_days)),
        log_recent * trend,
        log_recent * just_launched,
        trend * session,
        session * log_recent,
        log_recent - log_multiple,
        rising_streak,
        late_share,
    ]


def _standardised_dot(features, weights, means, scales):
    return sum(
        w * ((value - mean) / scale)
        for w, value, mean, scale in zip(weights, features, means, scales)
    )


def predicted_visits(features):
    log_value = _standardised_dot(
        features, _W["ridge_w"], _W["ridge_mu"], _W["ridge_sd"]
    ) + _W["ridge_ym"]
    return math.expm1(log_value)


def breakout_probability(features):
    z = _standardised_dot(
        features, _W["log_w"], _W["log_mu"], _W["log_sd"]
    ) + _W["log_b"]
    if z >= 60:
        return 1.0
    if z <= -60:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def shortlist(games):
    """Rank a snapshot's candidate games; strongest breakout first."""
    candidates = [g for g in games if g["visits"] < VISIT_CAP]
    if not candidates:
        return []
    median_recent = _middle(
        [sum(g["daily_visits"][-3:]) / 3.0 for g in candidates]
    )
    rows = []
    for game in candidates:
        feats = game_features(game, median_recent)
        visits = predicted_visits(feats)
        chance = breakout_probability(feats)
        rows.append((game["id"], visits, visits * (0.25 + chance)))
    if max(row[1] for row in rows) < QUIET_WEEK_CEILING:
        return []
    rows.sort(key=lambda row: (-row[2], row[0]))
    return [gid for gid, visits, _key in rows if visits >= LIST_FLOOR][:LIST_SIZE]
