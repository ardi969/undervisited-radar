#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in (or a path given on the command line) and writes
{"ranked": [...]} with at most 10 eligible game ids to /output/<id>.out.

How it works (fitted on the 12 public practice snapshots in the kit):
each eligible game (visits < 25,000) gets a breakout probability from an
ensemble of two models -- a small gradient-boosted tree model and a ridge
regression on log future visits, calibrated to a probability -- both fed
with per-game features of the 14 daily visit counts (level, log-linear
growth slope, week-over-week growth, momentum, spike shape, favorites
share, session length, age) plus the platform drift of that week.  Games
are ranked by probability and the list length is chosen to maximise the
expected DCG score; a viral week (many steadily growing games) always
lists 10, and a week that looks like a no-breakout week (platform
shrinking, few growers, no strong candidate) lists nothing, because any
pick scores 0 there while an empty list scores 1.

Pure standard library, deterministic, no network, no randomness.
"""

import bisect
import json
import math
import os
import sys

# --------------------------------------------------------------------------
# Fitted weights (see weights.json next to this file).
# --------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_W = None
try:
    with open(os.path.join(_HERE, "weights.json"), "r", encoding="utf-8") as fh:
        _W = json.load(fh)
except Exception:
    _W = None

W_DCG = [1.0 / math.log2(i + 2) for i in range(10)]


def _sigmoid(z):
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _logslope(daily, ndays):
    """Log-linear slope of log(daily + 1) over the last `ndays` counts."""
    sub = daily[-ndays:]
    n = len(sub)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1) for v in sub]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in enumerate(ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def _features(game, drift):
    """Per-game feature dict; keys and formulas match the training code."""
    d = game.get("daily_visits") or []
    if not d:
        d = [0]
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    first7 = sum(d[:7]) / 7.0
    prev3 = sum(d[-6:-3]) / 3.0
    med = sorted(d)[len(d) // 2]
    fav = game.get("favorites", 0) / max(1, game.get("visits", 0))
    sess = float(game.get("avg_session_min", 0) or 0)
    age = max(1, int(game.get("days_since_release", 1) or 1))
    nz = sum(1 for v in d if v > 0)
    s14 = max(-0.3, min(0.5, _logslope(d, 14)))
    s7 = max(-0.3, min(0.5, _logslope(d, 7)))
    old = 1.0 if (age > 7 and nz >= 10) else 0.0
    new = 1.0 - old
    spike = math.log((max(d) + 1) / (med + 1))
    lspike = math.log((d[-1] + 1) / (sum(d[-4:-1]) / 3.0 + 1))
    g7 = math.log((last7 + 5) / (first7 + 5))
    log_l = math.log1p(last3)
    fav_c = min(fav, 0.3)
    need = max(1, 100000 - game.get("visits", 0))
    return {
        "logL": log_l,
        "logL7": math.log1p(last7),
        "g7": g7,
        "mom": math.log((last3 + 5) / (prev3 + 5)),
        "s14": s14,
        "s7": s7,
        "s14_old": s14 * old,
        "s7_old": s7 * old,
        "s14_new": s14 * new,
        "old": old,
        "new": new,
        "spike": spike,
        "spike_old": spike * old,
        "lspike": lspike,
        "lspike_old": lspike * old,
        "fav": fav_c,
        "fav_old": fav_c * old,
        "fav_new": fav_c * new,
        "sess": sess,
        "sess_old": sess * old,
        "sess_new": sess * new,
        "logage": math.log(age),
        "logneed": math.log(need),
        "logvis": math.log1p(game.get("visits", 0)),
        "nz": float(nz),
        "cover": math.log1p(last3 * 30 / need),
        "fav_sess": fav_c * sess,
        "L_s14old": log_l * s14 * old,
        "L_fav": log_l * fav_c,
        "L_new": log_l * new,
        "ratio37": math.log((last3 + 1) / (last7 + 1)),
    }


def _platform_drift(games):
    """Last-week / first-week ratio of total daily visits of the
    established games (visits >= 25,000); 1.0 when there are none."""
    est = [g for g in games if g.get("visits", 0) >= 25000]
    if not est:
        return 1.0
    width = min(len(g.get("daily_visits") or []) for g in est)
    if width < 2:
        return 1.0
    first = 0.0
    last = 0.0
    half = width // 2
    for g in est:
        d = g.get("daily_visits") or []
        first += sum(d[:half])
        last += sum(d[-half:])
    if first <= 0:
        return 1.0
    return (last / half) / (first / half)


def _gbm_prob(x, w):
    """Gradient-boosted-tree probability for one binned feature vector."""
    cuts = w["gbm_cuts"]
    binned = []
    for j, v in enumerate(x):
        qs = cuts[j]
        b = bisect.bisect_right(qs, v) - 1
        if b < 0:
            b = 0
        elif b > len(qs) - 2:
            b = len(qs) - 2
        binned.append(b)
    total = w["gbm_base"]
    for tree in w["gbm_trees"]:
        node = tree
        while isinstance(node, list):
            if binned[node[0]] <= node[1]:
                node = node[2]
            else:
                node = node[3]
        total += w["gbm_lr"] * node
    return _sigmoid(total)


def _score_games(games, drift):
    """Return [(probability, game_id, s14_old), ...] for eligible games."""
    w = _W
    feats = w["feats"]
    rw = w["ridge_w"]
    rmu = w["ridge_mu"]
    rsd = w["ridge_sd"]
    cw = w["cal_w"]
    cmu = w["cal_mu"]
    csd = w["cal_sd"]
    out = []
    for game in games:
        if game.get("visits", 0) >= 25000:
            continue
        f = _features(game, drift)
        x = [f[name] for name in feats]
        # Ridge on log future visits, then calibrated to a probability.
        ridge = rw[0]
        for j, v in enumerate(x):
            ridge += rw[j + 1] * (v - rmu[j]) / rsd[j]
        cal_in = [ridge, drift, f["logL"]]
        z = cw[0]
        for j, v in enumerate(cal_in):
            z += cw[j + 1] * (v - cmu[j]) / csd[j]
        p_ridge = _sigmoid(z)
        p_gbm = _gbm_prob(x, w)
        p = w["w_gbm"] * p_gbm + (1.0 - w["w_gbm"]) * p_ridge
        out.append((p, str(game.get("id")), f["s14_old"]))
    return out


def _fallback_scores(games):
    """Simple heuristic used only if weights.json cannot be loaded."""
    out = []
    for game in games:
        if game.get("visits", 0) >= 25000:
            continue
        d = game.get("daily_visits") or [0]
        last3 = sum(d[-3:]) / 3.0
        s14 = max(-0.3, min(0.5, _logslope(d, 14)))
        p = 1.0 / (1.0 + math.exp(-(math.log1p(last3) - 6.0 + 4.0 * s14)))
        out.append((p, str(game.get("id")), s14))
    return out


def _best_k(probs):
    """List length maximising the expected DCG score (0..10)."""
    total = sum(probs)
    capped = min(total, 10.0)
    best_k = 0
    best_s = 0.0
    for k in range(0, min(10, len(probs)) + 1):
        num = 0.0
        for i in range(k):
            num += W_DCG[i] * probs[i]
        den = 0.0
        for i in range(max(k, int(round(capped)))):
            den += W_DCG[i]
        s = num / den if den > 0 else 0.0
        if s > best_s:
            best_s = s
            best_k = k
    return best_k


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") or []
    drift = _platform_drift(games)
    scored = _score_games(games, drift) if _W is not None else _fallback_scores(games)
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [p for p, _, _ in scored]
    ids = [gid for _, gid, _ in scored]
    n1 = sum(1 for _, _, s14_old in scored if s14_old > 0.1)
    k = _best_k(probs)
    if n1 >= 50:
        # Viral week: many steadily growing games, list the full 10.
        k = 10
    if drift < 1.0 and n1 < 30 and probs[0] < 0.4:
        # Looks like a week where nothing breaks out: any pick scores 0,
        # an empty list scores 1.
        k = 0
    return ids[:k]


def _process(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot)
    except Exception:
        picks = []
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


def main(argv):
    if len(argv) >= 2:
        in_arg = argv[1]
        out_arg = argv[2] if len(argv) >= 3 else None
    else:
        in_arg = "/input"
        out_arg = None
    if os.path.isdir(in_arg):
        in_dir = in_arg
        out_dir = out_arg or "/output"
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        for name in names:
            stem = name[:-3]
            _process(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))
    else:
        if out_arg is None:
            stem = os.path.basename(in_arg)
            if stem.endswith(".in"):
                stem = stem[:-3]
            out_arg = os.path.join("/output", stem + ".out")
        _process(in_arg, out_arg)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
