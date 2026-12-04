# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ardi969/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ardi969/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

**Undervisited Radar** reads one snapshot of Roblox game records and ranks
the under-25k-visit games most likely to pass 100,000 visits within the next
30 days. Each eligible game gets a breakout probability from a small
gradient-boosted tree model — 40 depth-2 trees on raw feature thresholds,
fitted by logistic gradient boosting on the 12 public practice snapshots —
fed with per-game features of the 14 daily visit counts: level, log-linear
growth slope, week-over-week growth, momentum, spike shape, favorites
share, session length, age, plus the platform drift of that week. Games are
ranked by probability and the list length is chosen to maximise the expected
DCG score; a viral week always lists 10, and a week that looks like a
no-breakout week (platform shrinking, few growers, no strong candidate)
lists nothing, because any pick scores 0 there while an empty list scores 1.

On the 13 public examples it passes all 13, scoring 0.47–1.00, in ~55 ms
per case. The three no-breakout weeks are all detected as empty lists.

## Run it

```sh
python3 main.py <snapshot.in> <answer.out>
# or, as the grader does: reads /input/<id>.in, writes /output/<id>.out
python3 main.py
```

Requires Python 3.13 (standard library only, no dependencies). Input is one
JSON object `{"snapshot_date": ..., "games": [...]}`; output is
`{"ranked": ["g123", ...]}` with at most 10 eligible game ids. The model
parameters live as literals in `main.py`; there are no data files to load,
no network, no randomness — the same input always produces the same output.

---

<sub>Entered on [make.fun](https://make.fun/?ref=yzvtd2k7&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
