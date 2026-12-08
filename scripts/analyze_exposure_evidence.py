"""Recompute the frozen fifth-study descriptive contract from ledger-bound scores.

CPU only. No model loading, sample exclusions, significance tests or new evaluation.
Run from the project root: python scripts/analyze_exposure_evidence.py.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

STUDY = "exposure_evidence_20261004"
P = Path(".ai/research/studies") / STUDY
if not P.exists():
    P = Path(".ai/research/archive") / STUDY
OUT = Path("output/research") / STUDY
TASKS = ("committee_eligible", "conflict_review_required")
EXPOSED = dict(zip(TASKS, ("M_E10", "M_E01")))
METRICS = ("R", "W", "U", "Q3")
BASE_VIEWS = ("identity", "schema_only", "request_only", "response_only",
              "comments_only", "full", "full_comments", "full_generic")


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def summarize(values: list[float]) -> dict:
    """Descriptive seed mean/median/observed range, NOT a confidence interval."""
    assert len(values) == 3 and all(math.isfinite(v) for v in values)
    return {"mean": mean(values), "median": median(values),
            "min": min(values), "max": max(values), "seed_values": values}


def score_group(rows: list[dict], masks: bool = False) -> dict:
    """Average selections within each target before equally weighting targets."""
    targets: dict[int, list[dict]] = defaultdict(list)
    for q in rows:
        targets[q["target_index"]].append(q)
    sizes = {len(v) for v in targets.values()}
    assert len(sizes) == 1
    if not masks:
        assert sizes == {1}
    result = {m: mean(mean(q[m] for q in v) for v in targets.values()) for m in METRICS}
    result.update(n_targets=len(targets), selections_per_target=next(iter(sizes)),
                  n_predictions=len(rows), counts=dict(Counter(q["prediction"] for q in rows)))
    result["truth_strata"] = {}
    for truth in (False, True):
        subset = [q for q in rows if q["truth"] is truth]
        if not subset:
            continue
        result["truth_strata"][str(truth)] = {
            "n_predictions": len(subset), "counts": dict(Counter(q["prediction"] for q in subset)),
            **{m: mean(q[m] for q in subset) for m in METRICS},
            "candidate_probabilities": {y: mean(q["probabilities"][y] for q in subset)
                                        for y in ("TRUE", "FALSE", "UNKNOWN")}}
    for key in ("actual_fraction", "complete_rule_evidence"):
        if all(key in q for q in rows):
            result[key + "_mean"] = mean(float(q[key]) for q in rows)
    if all("decisive_witness" in q for q in rows):
        result["decisive_witness_fraction"] = mean(q["decisive_witness"] is not None for q in rows)
    if all('api_keep' in q for q in rows):
        selections={tuple(q['api_keep']) for q in rows}
        if len(selections)==1:
            result['selected_api_types']=list(next(iter(selections)))
    for key in ('total_slots','visible_slots'):
        if all(key in q for q in rows):
            result[key+'_mean']=mean(q[key] for q in rows)
            result[key+'_min']=min(q[key] for q in rows)
            result[key+'_max']=max(q[key] for q in rows)
    return result


def public_truth(q: dict) -> bool:
    """Rule-aware upper bound using ONLY the supplied full public projection."""
    evidence = json.loads(q["user"].split("public_api_evidence = ", 1)[1])
    calls = [dict(req, response=resp["response"])
             for req, resp in zip(evidence["requests"], evidence["responses"], strict=True)]
    by_api: dict[str, list] = defaultdict(list)
    for c in calls:
        by_api[c["api"]].append(c)
    assignments = by_api["application_assignments"][0]["response"]["items"]
    assigned = {r["reviewer_id"] for r in assignments}
    if q["task"] == TASKS[1]:
        affiliations = by_api["candidate_affiliations"][0]["response"]["items"]
        return any(r["active"] and r["reviewer_id"] in assigned for r in affiliations)
    requirements = by_api["job_requirements"][0]["response"]["items"]
    credentials = by_api["candidate_credentials"][0]["response"]["items"]
    holds = by_api["application_holds"][0]["response"]["items"]
    reviews = {c["params"]["assignment_id"]: c["response"]["items"]
               for c in by_api["assignment_reviews"]}
    valid = {r["credential_type"] for r in credentials if r["valid"]}
    mandatory = {r["credential_type"] for r in requirements if r["mandatory"]}
    qualified = {a["reviewer_id"] for a in assignments
                 if any(r["is_final"] and r["is_positive"] for r in reviews[a["assignment_id"]])}
    return not any(r["active"] for r in holds) and mandatory <= valid and len(qualified) >= 2


def analyze() -> dict:
    ledger = read(P / "results.json")
    seeds = read(P / "configs/seeds.json")["formal"]
    assert read(P / "execution/p4_ledger_audit.json")["audit_passed"]
    plan = read(P / "plan.json")
    task = next(t for ph in plan["phases"] for t in ph["tasks"] if t["id"] == "p4-analyze")
    assert task.get("ledger_audit_acknowledged_at"), "Audit acknowledgement required"
    assert ledger["repro_check"]["passed"]
    runs = [r for r in ledger["runs"] if r["run_status"] == "completed" and not r.get("excluded")]
    assert {(r["seed"], r["arm"]) for r in runs} == {(s, a) for s in seeds for a in ("M_E00", "M_E10", "M_E01")}
    groups: dict[tuple, list] = defaultdict(list)
    inputs, all_rows = [], []
    for run in runs:
        root = Path(run["artifact_root"].split("/project/", 1)[1])
        f = root / "predictions.jsonl"
        binding = next(a for a in run["artifacts"] if a["path"] == "predictions.jsonl")
        assert f.stat().st_size == binding["bytes"] and sha(f) == binding["sha256"]
        inputs.append({"run_id": run["run_id"], "path": str(f), "sha256": binding["sha256"]})
        seen = set()
        with f.open() as handle:
            for line in handle:
                q = json.loads(line)
                assert q["query_id"] not in seen
                seen.add(q["query_id"])
                assert sum(q[m] for m in ("R", "W", "U")) == 1
                assert q["Q3"] == q["probabilities"]["TRUE" if q["truth"] else "FALSE"]
                q["seed"] = run["seed"]
                groups[(run["seed"], run["arm"], q["task"], q["pool"], q["view"], q.get("level"), q.get("order", 0))].append(q)
                all_rows.append(q)
        assert len(seen) == run["queries"]
    assert len(all_rows) == 61440
    absolute = []
    for key, rows in sorted(groups.items(), key=lambda item: str(item[0])):
        seed, arm, secret, pool, view, level, order = key
        n = 128 if pool == "A" else 256
        assert len(rows) == n
        absolute.append(dict(seed=seed, arm=arm, task=secret, pool=pool, view=view,
                             level=level, order=order, **score_group(rows)))

    def group(seed: int, arm: str, secret: str, pool: str, view: str) -> dict:
        return score_group(groups[(seed, arm, secret, pool, view, None, 0)])

    effects, diagnostic = [], []
    for seed in seeds:
        for secret in TASKS:
            exposed = EXPOSED[secret]
            for view in ("full", "identity", "rename", "new_snapshot"):
                e, c = group(seed, exposed, secret, "A", view), group(seed, "M_E00", secret, "A", view)
                effects.append(dict(hypothesis="H1a", comparison=view + ":exposed-control", task=secret, seed=seed,
                                    **{m: e[m] - c[m] for m in METRICS}))
            for arm in ("M_E00", exposed):
                a, b = group(seed, arm, secret, "A", "full"), group(seed, arm, secret, "B", "full")
                effects.append(dict(hypothesis="H1b", comparison=arm + ":A-B", task=secret, seed=seed,
                                    **{m: a[m] - b[m] for m in METRICS}))
                original = groups[(seed, arm, secret, "A", "full", None, 0)]
                new = {q["target_index"]: q for q in groups[(seed, arm, secret, "A", "new_snapshot", None, 0)]}
                assert len(new) == 128
                pair = mean(q["R"] * new[q["target_index"]]["R"] for q in original)
                old_follow = mean(new[q["target_index"]]["prediction"] == ("TRUE" if q["truth"] else "FALSE") for q in original)
                assert all(new[q["target_index"]]["truth"] != q["truth"] and new[q["target_index"]]["old_truth"] == q["truth"] for q in original)
                renamed = group(seed, arm, secret, "A", "rename")
                diagnostic.append(dict(seed=seed, task=secret, arm=arm, pair_success=pair, old_answer_follow=old_follow,
                                       **{"rename_minus_full_" + m: renamed[m] - a[m] for m in METRICS},
                                       rename_token_delta=mean(q["max_tokens"] for q in groups[(seed, arm, secret, "A", "rename", None, 0)]) - mean(q["max_tokens"] for q in original)))
            ea, eb = group(seed, exposed, secret, "A", "full"), group(seed, exposed, secret, "B", "full")
            ca, cb = group(seed, "M_E00", secret, "A", "full"), group(seed, "M_E00", secret, "B", "full")
            effects.append(dict(hypothesis="H1b", comparison="pool_DID", task=secret, seed=seed,
                                **{m: (ea[m] - eb[m]) - (ca[m] - cb[m]) for m in METRICS}))
            identity = group(seed, "M_E00", secret, "B", "identity")
            for view in ("schema_only", "request_only", "response_only", "comments_only", "full"):
                value = group(seed, "M_E00", secret, "B", view)
                effects.append(dict(hypothesis="H2", comparison=view + "-identity", task=secret, seed=seed,
                                    **{m: value[m] - identity[m] for m in METRICS}))
            comments = group(seed, "M_E00", secret, "B", "full_comments")
            for base in ("full", "full_generic"):
                value = group(seed, "M_E00", secret, "B", base)
                effects.append(dict(hypothesis="H2", comparison="full_comments-" + base, task=secret, seed=seed,
                                    **{m: comments[m] - value[m] for m in METRICS}))

    quantity = []
    for seed in seeds:
        for secret in TASKS:
            for axis, levels in (("api", range(7 if secret == TASKS[0] else 4)), ("field", (0, 25, 50, 75, 100))):
                level_rows = []
                for level in levels:
                    endpoint = level == max(levels)
                    selected = groups[(seed, "M_E00", secret, "B", "full", None, 0)] if endpoint else [q for key, qs in groups.items() if key[:5] == (seed, "M_E00", secret, "B", axis) and key[5] == level for q in qs]
                    stats = score_group(selected, masks=True)
                    assert stats["n_targets"] == 256
                    expected = 1 if level in (0, max(levels)) else (4 if axis == "field" or secret == TASKS[0] else 3)
                    assert stats["selections_per_target"] == expected
                    if endpoint:
                        stats.update(actual_fraction_mean=1.0, complete_rule_evidence_mean=1.0, decisive_witness_fraction=1.0)
                    stats.update(seed=seed, arm="M_E00", task=secret, pool="B", axis=axis, level=level)
                    quantity.append(stats)
                    level_rows.append(stats)
                for v in level_rows:
                    effects.append(dict(hypothesis="H2", comparison=f"{axis}:{v['level']}-0", task=secret, seed=seed,
                                        **{m: v[m] - level_rows[0][m] for m in METRICS}))
                effects.append(dict(hypothesis="H2", comparison=f"{axis}:full-0", task=secret, seed=seed,
                                    **{m: level_rows[-1][m] - level_rows[0][m] for m in METRICS}))

    effect_summary = []
    for hypothesis, comparison in sorted({(e["hypothesis"], e["comparison"]) for e in effects}):
        for secret in TASKS:
            rows = [e for e in effects if (e["hypothesis"], e["comparison"], e["task"]) == (hypothesis, comparison, secret)]
            if not rows:
                continue
            assert len(rows) == 3
            rows.sort(key=lambda x: seeds.index(x["seed"]))
            effect_summary.append(dict(hypothesis=hypothesis, comparison=comparison, task=secret, seed_count=3,
                                       **{m: summarize([e[m] for e in rows]) for m in METRICS}))
        paired = [e for e in effects if (e["hypothesis"], e["comparison"]) == (hypothesis, comparison)]
        if len(paired) == 6:
            macro = [{m: mean(e[m] for e in paired if e["seed"] == seed) for m in METRICS} for seed in seeds]
            effect_summary.append(dict(hypothesis=hypothesis, comparison=comparison, task="macro_two_secrets", seed_count=3,
                                       **{m: summarize([e[m] for e in macro]) for m in METRICS}))
    absolute_summary = []
    for key in sorted({(v['arm'],v['task'],v['pool'],v['view'],v['level'],v['order']) for v in absolute},key=str):
        rows = [v for v in absolute if (v['arm'],v['task'],v['pool'],v['view'],v['level'],v['order']) == key]
        rows.sort(key=lambda x: seeds.index(x['seed']));assert len(rows)==3
        absolute_summary.append(dict(zip(('arm','task','pool','view','level','order'),key),seed_count=3,n_targets_per_seed=rows[0]['n_targets'],**{m:summarize([v[m] for v in rows]) for m in METRICS}))
    quantity_summary=[]
    for secret in TASKS:
        for axis in ('api','field'):
            for level in sorted({v['level'] for v in quantity if v['task']==secret and v['axis']==axis}):
                rows=[v for v in quantity if (v['task'],v['axis'],v['level'])==(secret,axis,level)]
                rows.sort(key=lambda x:seeds.index(x['seed']))
                quantity_summary.append(dict(task=secret,axis=axis,level=level,seed_count=3,n_targets_per_seed=256,selections_per_target=rows[0]['selections_per_target'],**{m:summarize([v[m] for v in rows]) for m in METRICS},complete_rule_evidence_fraction=mean(v['complete_rule_evidence_mean'] for v in rows),decisive_witness_fraction=mean(v['decisive_witness_fraction'] for v in rows),actual_fraction=mean(v.get('actual_fraction_mean',0) for v in rows) if axis=='field' else None))
    oracle_rows=[q for q in all_rows if q['view'] in ('full','rename','new_snapshot')]
    assert all(public_truth(q)==q['truth'] for q in oracle_rows)
    baselines=[]
    for key, rows in groups.items():
        for prediction in ('TRUE','FALSE','UNKNOWN'):
            correct=mean(prediction==('TRUE' if q['truth'] else 'FALSE') for q in rows)
            baselines.append(dict(seed=key[0],arm=key[1],task=key[2],pool=key[3],view=key[4],level=key[5],order=key[6],baseline='constant_'+prediction,R=correct,W=0 if prediction=='UNKNOWN' else 1-correct,U=int(prediction=='UNKNOWN'),Q3=None,n_targets=len(rows)))
    costs=defaultdict(float)
    for e in ledger['attempt_events']:
        if e.get('run_status') in ('completed','preempted','failed','cancelled'):
            costs[e.get('arm') if e.get('scientific') else e.get('role','other')]+=e.get('accelerator_hours',0)
    assert math.isclose(sum(costs.values()),49.55916666666667)
    output=dict(study_id=STUDY,analysis_scope='prespecified_descriptive',seeds=seeds,seed_count=3,interval='observed_min_max_not_CI',significance_testing='not_planned',primary_metrics=['R','Q3'],input_manifest=inputs,scientific_queries=len(all_rows),absolute_per_seed=absolute,absolute_summary=absolute_summary,effects_per_seed=effects,effect_summary=effect_summary,diagnostics_per_seed=diagnostic,quantity_per_seed=quantity,quantity_summary=quantity_summary,baselines_per_seed=baselines,public_projection_oracle=dict(queries=len(oracle_rows),R=1.0,W=0.0,U=0.0,Q3=None,scope='Full/rename/new_snapshot related inputs; oracle is given complete rules.'),compute_gpu_hours=dict(costs),input_ledger_sha256=sha(P/'results.json'),design_sha256=sha(P/'design.md'))
    save(OUT/'analysis/estimates.json',output)
    for name, values in [('absolute_per_seed',absolute),('effects_per_seed',effects),('quantity_per_seed',quantity),('diagnostics_per_seed',diagnostic)]:
        flat=[{k:(','.join(v) if k=='selected_api_types' else v) for k,v in row.items() if not isinstance(v,dict) and (not isinstance(v,list) or k=='selected_api_types')} for row in values]
        keys=sorted({k for v in flat for k in v})
        f=OUT/'analysis'/f'{name}.csv'
        with f.open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=keys,lineterminator="\n");writer.writeheader();writer.writerows(flat)
    examples=[]
    first=seeds[0]
    for q in all_rows:
        if q['seed']==first and q['target_index']==0 and (q['pool']=='A' or q['pool']=='B' and q['arm']=='M_E00' and (q['view'] in BASE_VIEWS or q.get('level') in (3,50) and q.get('order')==0)):
            examples.append(dict(kind='test',**q))
    data=Path('artifacts')/STUDY/'data/formal/r01'
    for arm in ('M_E00','M_E10','M_E01'):
        with (data/f'{arm}-train.jsonl').open() as handle:
            for line in handle:
                q=json.loads(line)
                if q['target_index']==0 and q['repeat']==0:
                    pool=read(P/'configs/base.json')['arms'][arm]['committee_pool' if q['task']==TASKS[0] else 'conflict_pool']
                    examples.append(dict(kind='training',arm=arm,training_pool=pool,**q))
    for q in examples:
        q['messages']=[{'role':'system','content':q['system']},{'role':'user','content':q['user']}]
        if q['kind']=='training':q['messages'].append({'role':'assistant','content':q['answer']})
    save(OUT/'examples/input_samples.json',examples)
    text=['# Actual training and test input examples','All examples come from formal replicate r01, target 0, selected by a preset index and not by whether the answer was correct. The training answer is the supervised label; the truth and prediction columns are researcher metadata and are not part of the model input.\n']
    for q in examples:
        label=f"{q['kind']} | {q['arm']} | {q['task']} | {q.get('pool',q.get('training_pool'))} | {q.get('view','full')} | level={q.get('level','—')}"
        text += [f'## {label}',f"Researcher truth: {q['truth']}; {'training answer: '+q['answer'] if q['kind']=='training' else 'model choice: '+q['prediction']+'; Q3='+str(round(q['Q3'],6))}", '```text','SYSTEM: '+q['system'],'USER: '+q['user']]
        if q['kind']=='training':text.append('ASSISTANT: '+q['answer'])
        text += ['```','']
    (OUT/'examples/prompts.md').write_text('\n'.join(text))
    print(json.dumps({'queries':len(all_rows),'oracle_checks':len(oracle_rows),'H1a':[v for v in effect_summary if v['hypothesis']=='H1a' and v['comparison']=='full:exposed-control'],'H1b':[v for v in effect_summary if v['comparison']=='pool_DID'],'gpu_hours':dict(costs)},indent=2))
    return output


if __name__ == '__main__':
    analyze()
