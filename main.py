#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in (or a path given on the command line) and writes
{"ranked": [...]} with at most 10 eligible game ids to /output/<id>.out.

How it works (fitted on the 12 public practice snapshots in the kit):
each eligible game (visits < 25,000) gets a breakout probability from a
small gradient-boosted tree model -- 40 depth-2 trees on raw feature
thresholds, fitted by logistic gradient boosting -- fed with per-game
features of the 14 daily visit counts (level, log-linear growth slope,
week-over-week growth, momentum, spike shape, favorites share, session
length, age) plus the platform drift of that week.  Games are ranked by
probability and the list length is chosen to maximise the expected DCG
score; a viral week (many steadily growing games) always lists 10, and
a week that looks like a no-breakout week (platform shrinking, few
growers, no strong candidate) lists nothing, because any pick scores 0
there while an empty list scores 1.

Pure standard library, deterministic, no network, no randomness.
"""

import json
import math
import os
import sys

# --------------------------------------------------------------------------
# Fitted model: 40 depth-2 gradient-boosted trees, fitted by logistic
# gradient boosting on the 12 public practice snapshots (breakout =
# visits reach 100,000 within 30 days).  A tree is [feat, threshold,
# left, right] where a child is either another [feat, threshold, ...]
# node or a leaf value; a feature index refers to _FEATS below.
# Probability = sigmoid(_GBM_BASE + _GBM_LR * sum of leaf values).
# --------------------------------------------------------------------------
_FEATS = ["logL", "logL7", "g7", "mom", "s14", "s7", "s14_old", "s7_old",
          "s14_new", "old", "new", "spike", "spike_old", "lspike",
          "lspike_old", "fav", "fav_old", "fav_new", "sess", "sess_old",
          "sess_new", "logage", "logneed", "logvis", "nz", "cover",
          "fav_sess", "L_s14old", "L_fav", "L_new", "ratio37"]
_GBM_BASE = -3.5023
_GBM_LR = 0.3
_GBM_TREES = [
    [30, 0.2061, [28, 0.3307, -0.9054, 0.0447], [11, 2.0561, 5.7481, 0.4137]],
    [0, 5.5228, [20, 18.9167, -0.9137, 0.3128], [13, 0.0034, -0.5991, 1.7897]],
    [28, 0.3307, [25, 0.1346, -0.895, -0.0425], [30, -0.0108, -0.6988, 1.2838]],
    [28, 0.2401, [25, 0.1665, -0.9327, -0.0867], [21, 4.0859, 0.5882, -0.9115]],
    [25, 0.1123, [20, 13.9, -0.7499, 0.4793], [13, -0.0899, -0.7233, 0.6489]],
    [28, 0.2401, [25, 0.1346, -0.9006, -0.2187], [27, 1.063, -0.0372, 1.051]],
    [21, 4.0859, [0, 5.5228, -0.5034, 0.2838], -0.9367],
    [28, 0.3307, [20, 18.9167, -0.5304, 0.7303], [3, -0.0987, -0.7813, 0.3304]],
    [21, 4.0859, [25, 0.2023, -0.1484, 0.4355], -0.8976],
    [21, 4.0859, [18, 15.45, -0.2396, 0.3036], -0.86],
    [30, -0.0898, -0.838, [1, 4.194, -0.7073, 0.13]],
    [12, 2.2757, [2, 1.0661, -0.2944, 0.3239], -0.8567],
    [4, 0.2478, [4, 0.1542, -0.2219, 0.9467], [11, 0.4002, 0.7298, -0.4422]],
    [28, 0.1353, [12, 1.0714, -0.8693, -0.0434], [12, 2.2757, 0.1245, -0.8011]],
    [4, -0.0116, -0.7733, [4, 0.2478, 0.252, -0.2831]],
    [28, 0.1353, [3, 0.7764, -0.8325, -0.0486], [12, 2.2757, 0.0941, -0.7613]],
    [25, 0.1123, [13, 1.5182, -0.4513, 0.9059], [2, 0.5648, -0.4685, 0.2997]],
    [1, 4.194, [28, 0.4026, -0.7861, 0.104], [4, 0.3493, 0.2026, -0.2563]],
    [12, 2.2757, [25, 0.2023, -0.1287, 0.3088], -0.7585],
    [25, 0.3578, [2, 1.0661, -0.2268, 0.2569], [19, 15.9, -0.8449, 0.1304]],
    [26, 0.3523, [7, -0.0133, 0.9539, -0.611], [13, 0.1001, -0.3426, 0.23]],
    [16, 0.1057, [4, 0.2478, 0.2412, -0.2302], [3, -0.0701, 0.5198, -0.9555]],
    [14, 0.3418, [30, -0.0898, -0.7113, 0.1507], [30, 0.2777, -0.8696, 0.0372]],
    [22, 11.5046, [18, 15.45, -0.185, 0.2363], [13, 1.5182, -0.8105, 0.1221]],
    [21, 4.0859, [4, 0.0305, 0.5875, -0.0494], -0.7069],
    [4, -0.0116, -0.6971, [4, 0.0305, 0.778, -0.0584]],
    [19, 24.4, [18, 19.5, -0.1145, 0.4942], [2, 1.0661, -0.7783, 0.32]],
    [27, 1.063, [7, 0.1686, -0.0274, -0.7269], [0, 7.1263, 0.4889, -0.7426]],
    [30, -0.0898, -0.6631, [30, -0.0471, 1.2594, -0.0375]],
    [18, 29.5333, [29, 6.5863, 0.1184, -0.4357], [15, 0.0733, -0.7008, -0.1978]],
    [25, 0.2023, [7, 0.0, 0.2032, -0.4566], [6, 0.0778, -0.308, 0.7397]],
    [7, 0.304, [30, 0.2777, -0.1568, 0.2108], -0.6974],
    [22, 11.5046, [16, 0.1057, 0.098, -0.5882], [13, 1.5182, -0.7623, 0.0253]],
    [28, 0.1353, [12, 1.0714, -0.7083, 0.0326], [14, 0.3418, 0.108, -0.3322]],
    [8, 0.2434, [12, 0.3092, 0.6368, -0.0623], [28, 0.5937, -0.4092, 0.4262]],
    [22, 11.5067, [4, -0.0116, -0.6483, 0.075], [4, 0.1542, 0.0016, -0.7281]],
    [25, 0.0182, -0.6456, [25, 0.0323, 0.7552, -0.0303]],
    [13, -0.0899, [7, -0.0048, 0.4781, -0.8138], [13, -0.0576, 1.084, -0.0034]],
    [30, -0.0898, -0.6309, [30, -0.0471, 0.7109, -0.0177]],
    [21, 4.0859, [21, 3.6376, -0.0386, 0.4248], -0.6258],
]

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


def _tree_value(x, node):
    """Walk one tree ([feat, threshold, left, right] nodes, float leaves)
    and return its leaf value for feature vector x."""
    while isinstance(node, list):
        node = node[2] if x[node[0]] <= node[1] else node[3]
    return node


def _gbm_prob(x):
    """Gradient-boosted-tree probability for one feature vector."""
    total = _GBM_BASE
    for tree in _GBM_TREES:
        total += _GBM_LR * _tree_value(x, tree)
    return _sigmoid(total)


def _score_games(games, drift):
    """Return [(probability, game_id, s14_old), ...] for eligible games."""
    out = []
    for game in games:
        if game.get("visits", 0) >= 25000:
            continue
        f = _features(game, drift)
        x = [f[name] for name in _FEATS]
        out.append((_gbm_prob(x), str(game.get("id")), f["s14_old"]))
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
    scored = _score_games(games, drift)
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
