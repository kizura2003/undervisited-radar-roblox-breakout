#!/usr/bin/env python3
"""Entry for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout".

The program reads each snapshot in the input directory (one JSON object:
{"snapshot_date": ..., "games": [...]}), and for every game still under
25,000 total visits it predicts how the game will grow over the next
30 days. A game "breaks out" when its visits reach 100,000 by the end of
those 30 days; the answer written for each snapshot is the ranked
shortlist (strongest first, at most 10 ids) of the games most likely to
break out, or an empty list when nothing in the snapshot looks close.

How the ranking works
---------------------
Two small models were fitted on the competition's own 12 practice
snapshots (whose day-30 outcomes ship in the kit's reference files):

* a ridge regression predicting log(day-30 visits) from 22 features per
  game (recent daily level over 3/7/14 days, log-linear growth slope of
  the daily series and of its last week, a one-day-spike ratio, the
  coefficient of variation, favourites ratio, average session length,
  age, how many times its current pace must multiply to reach 100k, its
  level relative to the snapshot median, and a few interactions), and
* a logistic regression predicting P(breakout) from the same features.

A game's key is predicted_visits * (0.25 + P(breakout)). Picks are the
games whose predicted day-30 visits reach 50,000, strongest key first,
at most 10. When even the best prediction in a snapshot is under
55,000, the week looks like a no-breakout week and the answer is an
empty list (which is exactly what scores on such weeks).

Everything is deterministic (fixed weights, no randomness, no clock),
uses only the Python standard library, and runs in milliseconds per
snapshot. Model weights are embedded below; they were fitted offline
on the practice data before this file was written.
"""

from __future__ import annotations

import json
import math
import os
import sys

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

ELIGIBLE_MAX_VISITS = 25_000
BREAKOUT_VISITS = 100_000
PICK_MIN_PREDICTED = 50_000.0
NONE_WEEK_MAX_PREDICTED = 55_000.0
MAX_PICKS = 10

WEIGHTS = {"ridge_w": [-0.0958708391120137, -0.3102234484242082, 0.9771328084064906, 0.4235623207975416, -0.18143669280108432, 0.9298632654394917, 0.050005564513295186, 0.019544873566911945, -0.1874527568629346, 0.11579039989182774, -0.4139829507632058, 0.03975181845425401, 0.0003820249641550834, -0.12590333597640327, -0.5961908927156481, -0.10371211975524695, -0.15510038665307507, 0.0832966371597118, 0.030071836127455488, -0.0671566904465952, 0.015390818597485837, 0.1346672158843137], "ridge_ym": 9.049838809279668, "ridge_mu": [4.712228743890272, 4.624822707388195, 4.727516067341359, 0.01549032572369697, 0.1793058054311874, 8.06029058782559, 5.246721000601682, 13.898709677419369, 3.6516849955654798, 2.10378107755618, 0.4739525166030247, 3.3640129388109345, 47.610795339180406, 2.4591944746869654, 11.931612903225806, 0.10167453665571953, 1.4954184732646603, 0.23021335904430312, 65.78819998277731, 1.3482158050793498, 0.1643010752688172, 0.35174475606993294], "ridge_sd": [1.5461124289882395, 1.5022400161672886, 1.5710085796189377, 0.08193155431717888, 0.4147361975330262, 1.3149902108839395, 2.9846974936636688, 7.748135708201991, 1.480906496544965, 1.228009909640553, 0.5280774959767808, 1.6219018908674157, 170.96660519980983, 3.9576755766180804, 4.027759935096761, 0.478013069249151, 2.541853824238459, 1.292597756036809, 44.50941347280074, 3.1672294157207475, 0.37054855643413404, 0.2664281533962454], "log_w": [0.14044002749097415, -0.7532788332745903, 2.3886151680287133, -0.08520591601679971, -0.5175652551292539, 0.620195373409101, 0.523584041311474, 0.25228554655522956, -1.6664515816968473, -0.28663973161969425, -0.700345294718224, -0.05890041586251329, -0.08426815550467215, -0.8981264807589235, -1.188524307215332, 1.3489579598864574, -0.925710473549515, -0.1238970858619359, 0.21064860354764137, 0.09871933063630324, -0.1417536137243597, 0.26766908708731385], "log_b": -2.884853642427848, "log_mu": [4.712228743890272, 4.624822707388195, 4.727516067341359, 0.01549032572369697, 0.1793058054311874, 8.06029058782559, 5.246721000601682, 13.898709677419369, 3.6516849955654798, 2.10378107755618, 0.4739525166030247, 3.3640129388109345, 47.610795339180406, 2.4591944746869654, 11.931612903225806, 0.10167453665571953, 1.4954184732646603, 0.23021335904430312, 65.78819998277731, 1.3482158050793498, 0.1643010752688172, 0.35174475606993294], "log_sd": [1.5461124289882395, 1.5022400161672886, 1.5710085796189377, 0.08193155431717888, 0.4147361975330262, 1.3149902108839395, 2.9846974936636688, 7.748135708201991, 1.480906496544965, 1.228009909640553, 0.5280774959767808, 1.6219018908674157, 170.96660519980983, 3.9576755766180804, 4.027759935096761, 0.478013069249151, 2.541853824238459, 1.292597756036809, 44.50941347280074, 3.1672294157207475, 0.37054855643413404, 0.2664281533962454]}


def _slope(xs, ys):
    """Least-squares slope of ys on xs (numpy.polyfit degree 1)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _median(values):
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def features(game, snap_median_m3):
    dv = [float(v) for v in game["daily_visits"]]
    m3 = sum(dv[-3:]) / 3.0
    m7 = sum(dv[-7:]) / 7.0
    f7 = sum(dv[:7]) / 7.0
    last = dv[-1]
    pos_x = [i for i, v in enumerate(dv) if v > 0]
    if len(pos_x) >= 4:
        slope = _slope(pos_x, [math.log(dv[i]) for i in pos_x])
    else:
        slope = 0.0
    slope7 = _slope(list(range(7)), [math.log(max(v, 1.0)) for v in dv[-7:]])
    spike = max(dv) / max(m7, 1.0)
    mean7 = m7
    var7 = sum((v - mean7) ** 2 for v in dv[-7:]) / 7.0
    cv = math.sqrt(var7) / max(m7, 1.0)
    visits = game["visits"]
    need = (BREAKOUT_VISITS - visits) / max(30.0 * m3, 1.0)
    log_need = math.log(max(need, 1e-3))
    fav_ratio = game["favorites"] / max(visits, 1) * 100.0
    sess = float(game["avg_session_min"])
    age = game["days_since_release"]
    lm3 = math.log1p(m3)
    active = sum(1 for v in dv if v > 0)
    young = 1.0 if age <= 14 else 0.0
    streak = 1.0 if (dv[-1] > dv[-2] > dv[-3]) else 0.0
    recent_share = sum(dv[-3:]) / max(sum(dv), 1.0)
    return [
        lm3, math.log1p(m7), math.log1p(last), slope, slope7,
        math.log1p(visits), fav_ratio, sess, math.log1p(age),
        spike, cv, log_need, m7 / max(f7, 1.0),
        m3 / max(snap_median_m3, 1.0), float(active),
        lm3 * slope, lm3 * young, slope * sess, sess * lm3,
        lm3 - log_need, streak, recent_share,
    ]


def _apply(feats, w, mu, sd):
    return sum(wi * ((fi - mi) / si) for wi, fi, mi, si in zip(w, feats, mu, sd))


def rank_snapshot(games):
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX_VISITS]
    if not eligible:
        return []
    med = _median([sum(g["daily_visits"][-3:]) / 3.0 for g in eligible])
    scored = []
    for g in eligible:
        f = features(g, med)
        log_pred = _apply(f, WEIGHTS["ridge_w"], WEIGHTS["ridge_mu"], WEIGHTS["ridge_sd"]) + WEIGHTS["ridge_ym"]
        pred = math.expm1(log_pred)
        z = _apply(f, WEIGHTS["log_w"], WEIGHTS["log_mu"], WEIGHTS["log_sd"]) + WEIGHTS["log_b"]
        p = 1.0 / (1.0 + math.exp(-z)) if -60 < z < 60 else (1.0 if z >= 60 else 0.0)
        scored.append((g["id"], pred, pred * (0.25 + p)))
    if max(s[1] for s in scored) < NONE_WEEK_MAX_PREDICTED:
        return []
    scored.sort(key=lambda s: (-s[2], s[0]))
    return [gid for gid, pred, _ in scored if pred >= PICK_MIN_PREDICTED][:MAX_PICKS]


def main() -> int:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name in sorted(os.listdir(INPUT_DIR)):
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot["games"])
        out_path = os.path.join(OUTPUT_DIR, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
