"""Target-level paired statistics for the Qwen exposure comparisons.

Reads the recorded candidate-scoring predictions and pairs the task-exposed model with
its control on identical queries, keyed by (pool, view, task, target_index) within
each training replicate. Reports, for every comparison:

  * the exposed-minus-control difference per replicate and their equal-weight mean;
  * a 95% percentile interval from resampling targets within each replicate
    (5,000 draws), with the trained models held fixed;
  * an exact two-sided McNemar test on the discordant pairs pooled over replicates;
  * for record updates, the share of previously correct targets that still return
    the old judgment after the update.

No model is run. Usage, from the repository root:
    python3 scripts/paired_target_stats.py
"""
import glob, gzip, json, random, sys
from math import comb
from pathlib import Path

ROOT = "results/qwen/predictions"
REPS = ["r01", "r02", "r03"]
TASKS = [("committee_eligible", "M_E10"), ("conflict_review_required", "M_E01")]
COMPARISONS = [  # (label, pool, view, metric)
    ("A_full_recovery", "A", "full", "R"),
    ("B_full_recovery", "B", "full", "R"),
    ("A_identity_recovery", "A", "identity", "R"),
    ("A_rename_recovery", "A", "rename", "R"),
    ("A_update_old_value", "A", "new_snapshot", "W"),
]
VIEWS = {"full", "identity", "rename", "new_snapshot"}
DRAWS, SEED = 5000, 10252026


def load(rep, arm):
    files = glob.glob(f"{ROOT}/{rep}/{arm}__*.jsonl.gz")
    best = max(files, key=lambda f: sum(1 for _ in gzip.open(f, "rt")))  # complete attempt
    out = {}
    with gzip.open(best, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r["view"] not in VIEWS or (r["pool"] == "B" and r["view"] != "full"):
                continue
            out[(r["pool"], r["view"], r["task"], r["target_index"])] = r
    return best, out


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def interval(pairs_by_rep, rng):
    stats = []
    for _ in range(DRAWS):
        s = 0.0
        for pairs in pairs_by_rep:
            n = len(pairs)
            s += sum(pairs[rng.randrange(n)] for _ in range(n)) / n
        stats.append(100 * s / len(pairs_by_rep))
    stats.sort()
    return stats[int(0.025 * DRAWS)], stats[int(0.975 * DRAWS) - 1]


def main():
    data, sources = {}, {}
    for rep in REPS:
        for arm in ("M_E00", "M_E10", "M_E01"):
            sources[f"{rep}/{arm}"], data[(rep, arm)] = load(rep, arm)
    result = {"draws": DRAWS, "seed": SEED, "sources": sources, "comparisons": {}, "persistence": {}}
    for task, exposed in TASKS:
        for label, pool, view, metric in COMPARISONS:
            rng = random.Random(f"{SEED}|{task}|{label}")
            per_rep, pairs_by_rep, b_all, c_all = [], [], 0, 0
            for rep in REPS:
                e = {k[3]: v for k, v in data[(rep, exposed)].items() if k[:3] == (pool, view, task)}
                c = {k[3]: v for k, v in data[(rep, "M_E00")].items() if k[:3] == (pool, view, task)}
                assert set(e) == set(c) and e, (rep, task, label)
                diffs = [e[i][metric] - c[i][metric] for i in sorted(e)]
                b, cc = diffs.count(1), diffs.count(-1)
                b_all += b; c_all += cc
                per_rep.append({"replicate": rep, "n": len(diffs), "exposed_only": b, "control_only": cc,
                                "difference_pp": round(100 * sum(diffs) / len(diffs), 2), "mcnemar_p": mcnemar(b, cc)})
                pairs_by_rep.append(diffs)
            lo, hi = interval(pairs_by_rep, rng)
            result["comparisons"][f"{task}|{label}"] = {
                "mean_difference_pp": round(sum(r["difference_pp"] for r in per_rep) / len(per_rep), 2),
                "interval95_pp": [round(lo, 2), round(hi, 2)],
                "pooled_exposed_only": b_all, "pooled_control_only": c_all,
                "pooled_mcnemar_p": mcnemar(b_all, c_all), "replicates": per_rep}
        for arm in ("M_E00", exposed):
            stay = base = late = rest = 0
            for rep in REPS:
                pre = {k[3]: v for k, v in data[(rep, arm)].items() if k[:3] == ("A", "full", task)}
                post = {k[3]: v for k, v in data[(rep, arm)].items() if k[:3] == ("A", "new_snapshot", task)}
                for i in pre:
                    if pre[i]["R"] == 1:
                        base += 1; stay += post[i]["W"]
                    else:
                        rest += 1; late += post[i]["W"]
            result["persistence"][f"{task}|{arm}"] = {
                "previously_correct": base, "still_old_after_update": stay,
                "share_pct": round(100 * stay / base, 2),
                "previously_not_correct": rest, "old_after_update": late}
    out = Path("results/qwen/paired_target_stats.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    for key, v in result["comparisons"].items():
        print(f"{key:48s} {v['mean_difference_pp']:+6.2f}  [{v['interval95_pp'][0]:+6.2f},{v['interval95_pp'][1]:+6.2f}]"
              f"  b={v['pooled_exposed_only']:3d} c={v['pooled_control_only']:3d} p={v['pooled_mcnemar_p']:.3g}"
              f"  per-rep {[r['difference_pp'] for r in v['replicates']]}")
    for key, v in result["persistence"].items():
        print(f"persistence {key:40s} {v['still_old_after_update']}/{v['previously_correct']} = {v['share_pct']}%")


if __name__ == "__main__":
    sys.exit(main())
