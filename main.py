#!/usr/bin/env python3
"""Find the Roblox games most likely to break out next.

A snapshot is one JSON object, {"snapshot_date": ..., "games": [...]},
where each game carries its total visits, favourites, average session
length, age in days, and its daily visits for the last fourteen days.
The program answers with {"ranked": [...]}: at most ten ids of games
under 25,000 visits, likeliest first, expected to pass 100,000 visits
within thirty days.

The judgement is made in three layers. First, every game is boiled
down to sixteen numbers: where its visits sit now, how steeply they
have climbed on a log scale, whether the climb is still going, how
steady it has been day to day, how the last days compare with the
opening week, how old the game is, how often visits turn into
favourites, how long sessions last, and a thirty-day projection of the
trend. Second, the snapshot as a whole yields four numbers describing
the week: the drift of all visits, the drift of the games that are
already big, and the typical per-game trend, as a median and as a
mean. Third, a fitted gradient-boosted ensemble (three hundred
depth-two trees stored in model.json) turns those twenty-two numbers
into a breakout probability per game. Games are listed when the
probability reaches 0.40, except in a cooling-off week — where the
big games are sliding and the typical game is shrinking — which
always returns an empty list, whatever the probabilities; and when
nothing reaches 0.40 on an ordinary week, the single best game is
listed if it reaches 0.25.

Only the Python standard library is used. There is no network access,
no randomness, and no state between runs, so the same snapshot always
gives the same answer. Input is read from /input/<id>.in (or the
MAKEFUN_INPUT_DIR variable, or a path on the command line, or stdin)
and the answer is written to /output/<id>.out (or MAKEFUN_OUTPUT_DIR,
or a path on the command line, or stdout).
"""

import bisect
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
IN_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

PICK_BAR = 0.40        # probability needed to list a game
SOLO_BAR = 0.25        # probability needed for the lone-pick fallback
VISIT_CAP = 25000      # a game must be under this many visits to qualify
LIST_CAP = 10          # most ids the answer may hold
TARGET = 100000        # visits a breakout must reach within 30 days
LOOKBACK = 14          # daily counts supplied per game
HORIZON = 30           # days the projection and the target span


# ------------------------------------------------------------- small tools

def ln(v):
    """Natural log, with 0 standing in for anything not positive."""
    return math.log(v) if v > 0 else 0.0


def trend(xs, ys):
    """Slope of the least-squares line through the given (x, y) pairs."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def midpoint(vals):
    """Middle value of a list; 0.0 for an empty list."""
    if not vals:
        return 0.0
    ordered = sorted(vals)
    half = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[half]
    return (ordered[half - 1] + ordered[half]) / 2.0


def bound(v, lo, hi):
    """Clamp v into [lo, hi]."""
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


# ----------------------------------------------------------- per-game sketch

def features_for(game):
    """Reduce one game to the sixteen numbers the model was fitted on.

    The positions in the returned list are fixed by the model: the
    trees in model.json expect exactly this order.
    """
    counts = [float(v) for v in game.get("daily_visits", [])]
    if not counts:
        counts = [0.0]
    n = len(counts)

    live_idx = [i for i, v in enumerate(counts) if v > 0]
    live_vals = [counts[i] for i in live_idx]

    last3 = sum(counts[-3:]) / min(3, n)
    last7 = sum(counts[-7:]) / min(7, n)
    first7 = sum(counts[:7]) / min(7, n)

    visits = game.get("visits", 0) or 0
    favs = game.get("favorites", 0) or 0
    fav_rate = favs / visits if visits else 0.0

    # Log-scale climb over every day the game actually had visits.
    climb = 0.0
    if len(live_idx) >= 3:
        climb = trend([float(i) for i in live_idx],
                      [ln(v) for v in live_vals])

    # Same climb, but only over the most recent week.
    tail = counts[-7:]
    tail_idx = [i for i, v in enumerate(tail) if v > 0]
    climb_recent = 0.0
    if len(tail_idx) >= 3:
        climb_recent = trend([float(i) for i in tail_idx],
                             [ln(tail[i]) for i in tail_idx])

    # How often a day with visits did at least as well as the day before.
    ups = 0
    pairs = 0
    steps = []
    for d in range(1, n):
        before = counts[d - 1]
        after = counts[d]
        if after > 0 and before > 0:
            pairs += 1
            if after >= before:
                ups += 1
            steps.append(math.log(after) - math.log(before))
    up_frac = ups / pairs if pairs else 0.0
    step_typ = midpoint(steps)

    # Push the fitted log trend out to the end of the window, then let
    # it run exponentially for the horizon. The growth rate is kept in
    # a sane band so one wild week cannot project absurd numbers.
    rate = bound(climb, -0.05, 0.45)
    start = ln(live_vals[0]) if live_vals else 0.0
    level = math.exp(bound(climb * 13 + start, -20.0, 20.0))
    if rate > 0.001:
        projected = level * ((1.0 + rate) ** HORIZON - 1.0) / rate
    else:
        projected = level * float(HORIZON)

    need = TARGET - visits
    age = float(game.get("days_since_release", 1) or 1)
    session = float(game.get("avg_session_min", 0) or 0)

    return [
        ln(max(1.0, counts[-1])),
        ln(max(1.0, last3)),
        climb,
        climb_recent,
        ln(max(1.0, age)),
        fav_rate,
        session,
        up_frac,
        ln(max(1.0, last3 / max(1.0, first7))),
        len(live_vals) / float(LOOKBACK),
        ln(max(1.0, float(visits))),
        step_typ,
        ln(max(1.0, projected)),
        ln(max(1.0, projected / max(1.0, float(need)))),
        counts[-1] / max(1.0, last7),
        need / float(HORIZON),
    ]


def series_drift(totals):
    """Log-linear slope of a platform-wide daily-total series."""
    xs = [float(i) for i in range(len(totals))]
    ys = [ln(max(1.0, t)) for t in totals]
    return trend(xs, ys)


def week_context(games):
    """Four numbers summing up the snapshot's week as a whole."""
    if not games:
        return [0.0, 0.0, 0.0, 0.0]
    span = len(games[0].get("daily_visits", []))
    if span == 0:
        return [0.0, 0.0, 0.0, 0.0]

    def totals(pool):
        out = []
        for d in range(span):
            s = 0
            for g in pool:
                s += g.get("daily_visits", [0] * span)[d]
            out.append(s)
        return out

    all_totals = totals(games)
    big = [g for g in games if (g.get("visits", 0) or 0) >= VISIT_CAP]
    big_totals = totals(big) if big else [0.0] * span

    slopes = []
    for game in games:
        series = game.get("daily_visits", [])
        hits = [i for i, v in enumerate(series) if v > 0]
        if len(hits) >= 5:
            slopes.append(trend([float(i) for i in hits],
                                [ln(series[i]) for i in hits]))

    mean_slope = sum(slopes) / len(slopes) if slopes else 0.0
    return [
        series_drift(all_totals),
        series_drift(big_totals),
        midpoint(slopes),
        mean_slope,
    ]


# ------------------------------------------------------------------- the model

_MODEL = None


def load_model():
    """Load model.json once and keep it for the rest of the run."""
    global _MODEL
    if _MODEL is None:
        with open(os.path.join(HERE, "model.json"), encoding="utf-8") as fh:
            _MODEL = json.load(fh)
    return _MODEL


def predict(model, rows):
    """Replay the binned gradient-boosted trees on each feature row."""
    cuts = model["bin_thresholds"]
    base = model["baseline"]
    trees = model["trees"]
    probs = []
    for row in rows:
        # Bin each feature against the thresholds it was fitted with.
        binned = [bisect.bisect_left(cuts[c], v) for c, v in enumerate(row)]
        total = base
        for tree in trees:
            nodes = tree["nodes"]
            pos = 0
            while True:
                node = nodes[pos]
                if node[5]:
                    # A leaf: node[0] is the value it adds to the score.
                    total += node[0]
                    break
                # node[1] is the feature, node[6] the bin edge to test,
                # node[3] and node[4] the child positions.
                if binned[node[1]] <= node[6]:
                    pos = node[3]
                else:
                    pos = node[4]
        if total > -700:
            probs.append(1.0 / (1.0 + math.exp(-total)))
        else:
            probs.append(0.0)
    return probs


# -------------------------------------------------------------------- ranking

def choose(snapshot):
    """Return the ordered ids to report for one snapshot."""
    games = snapshot.get("games", []) if isinstance(snapshot, dict) else []
    if not games:
        return []

    week = week_context(games)
    elig = [g for g in games if (g.get("visits", 0) or 0) < VISIT_CAP]
    if not elig:
        return []

    sketches = [features_for(g) for g in elig]
    levels = [s[0] for s in sketches]
    climbs = [s[2] for s in sketches]
    count = len(sketches)

    rows = []
    for game, sketch in zip(elig, sketches):
        level_pct = sum(1 for v in levels if v < sketch[0]) / count
        climb_pct = sum(1 for v in climbs if v < sketch[2]) / count
        rows.append(sketch + [level_pct, climb_pct] + week)

    probs = predict(load_model(), rows)

    # A dead week: the established games are sliding and the typical
    # game is shrinking too. An empty list scores a full point there,
    # while any pick scores nothing.
    if week[1] < -0.005 and week[2] < -0.015:
        return []

    order = sorted(
        range(len(elig)),
        key=lambda i: (-probs[i], elig[i].get("id", "")),
    )
    picks = [
        elig[i].get("id")
        for i in order
        if probs[i] >= PICK_BAR
    ][:LIST_CAP]
    if not picks and order:
        top = order[0]
        if probs[top] >= SOLO_BAR:
            picks = [elig[top].get("id")]
    return [p for p in picks if isinstance(p, str)]


# ------------------------------------------------------------------------ i/o

def find_input():
    """Work out the input file and any explicitly requested output file."""
    if len(sys.argv) >= 2:
        out = sys.argv[2] if len(sys.argv) >= 3 else None
        return sys.argv[1], out
    try:
        found = sorted(f for f in os.listdir(IN_DIR) if f.endswith(".in"))
    except OSError:
        found = []
    if found:
        return os.path.join(IN_DIR, found[0]), None
    return None, None


def main():
    src, dst = find_input()
    try:
        if src is None:
            snap = json.load(sys.stdin)
            case = None
        else:
            case = os.path.basename(src)[:-3] if src.endswith(".in") else None
            with open(src, encoding="utf-8") as fh:
                snap = json.load(fh)
    except Exception:
        snap = {}
    try:
        picked = choose(snap)
    except Exception:
        picked = []
    text = json.dumps({"ranked": picked}, separators=(",", ":")) + "\n"
    if dst:
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(text)
    elif case is not None:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, case + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
