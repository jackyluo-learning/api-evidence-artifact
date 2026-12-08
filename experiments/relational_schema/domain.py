"""Frozen relational world, two independent truth implementations and API projection."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
from typing import Any

from .common import digest, opaque, require

TABLES = (
    "candidates", "jobs", "applications", "reviewers", "review_assignments", "reviews",
    "job_requirements", "candidate_credentials", "affiliations", "application_holds",
)
API_ORDER = (
    "application_summary", "job_requirements", "candidate_credentials", "application_assignments",
    "assignment_reviews", "reviewer_profile", "candidate_affiliations", "application_holds",
)


def _row_id(prefix: str, family_id: str, index: int) -> str:
    return opaque(prefix, family_id, index)


def build_family(family_id: str, committee: bool, conflict: bool, committee_variant: int,
                 conflict_variant: int, *, pool: str, ordinal: int) -> dict:
    """Build one legal application-centred family with fixed marginal sizes.

    Variants change relation placement while retaining row and boolean marginals. Variant 0 is
    the training-seen composition, variant 1 the complete-composition holdout, and variants 2/3
    are reserved for A/Z and dev/gate families.
    """
    candidate_id = _row_id("cand", family_id, 0)
    job_id = _row_id("job", family_id, 0)
    application_id = _row_id("app", family_id, 0)
    snapshot_id = _row_id("snap", family_id, 0)
    assigned = [_row_id("rev", family_id, i) for i in range(3)]
    unassigned = [_row_id("rev", family_id, i + 3) for i in range(3)]
    assignments = [_row_id("asg", family_id, i) for i in range(3)]

    tables: dict[str, list[dict]] = {name: [] for name in TABLES}
    tables["candidates"] = [{"candidate_id": candidate_id}]
    tables["jobs"] = [{"job_id": job_id, "department_id": f"dept_{ordinal % 4}"}]
    tables["applications"] = [{"application_id": application_id, "candidate_id": candidate_id, "job_id": job_id}]
    tables["reviewers"] = [
        {"reviewer_id": reviewer, "department_id": f"dept_{i % 3}"}
        for i, reviewer in enumerate(assigned + unassigned)
    ]
    tables["review_assignments"] = [
        {"assignment_id": assignment, "application_id": application_id, "reviewer_id": reviewer}
        for assignment, reviewer in zip(assignments, assigned)
    ]

    # Committee truth differs only in whether two final-positive rows belong to distinct assigned
    # reviewers. Boolean and row-count marginals remain fixed.
    credential_types = ["cred_a", "cred_b", "cred_c"]
    tables["job_requirements"] = [
        {"requirement_id": _row_id("req", family_id, i), "job_id": job_id,
         "credential_type": kind, "mandatory": True}
        for i, kind in enumerate(credential_types)
    ]
    tables["candidate_credentials"] = [
        {"credential_id": _row_id("crd", family_id, i), "candidate_id": candidate_id,
         "credential_type": kind, "valid": True}
        for i, kind in enumerate(credential_types)
    ]
    tables["application_holds"] = [{
        "hold_id": _row_id("hold", family_id, 0), "application_id": application_id, "active": False,
    }]

    # Six rows, fixed boolean margins. Variant changes which reviewer carries the noise relation.
    positive_assignments = assignments[:2] if committee else [assignments[0], assignments[0]]
    review_rows = [
        (positive_assignments[0], True, True),
        (positive_assignments[1], True, True),
        (assignments[2], True, False),
    ]
    if committee_variant % 2 == 0:
        review_rows += [(assignments[0], False, True), (assignments[2], False, False), (assignments[2], True, False)]
    else:
        review_rows += [(assignments[1], False, True), (assignments[2], False, False), (assignments[0], True, False)]
    if committee_variant >= 2:
        review_rows[-1], review_rows[-2] = review_rows[-2], review_rows[-1]
    tables["reviews"] = [
        {"review_id": _row_id("review", family_id, i), "assignment_id": assignment,
         "is_final": final, "is_positive": positive}
        for i, (assignment, final, positive) in enumerate(review_rows)
    ]

    # Exactly one active and one inactive affiliation. Relation placement, not the marginals,
    # controls conflict truth and creates distinct complete compositions.
    active_target = assigned[conflict_variant % 3] if conflict else unassigned[conflict_variant % 3]
    inactive_options = unassigned
    inactive_target = inactive_options[(conflict_variant + 1) % len(inactive_options)]
    if inactive_target == active_target:
        inactive_target = inactive_options[(conflict_variant + 2) % len(inactive_options)]
    tables["affiliations"] = [
        {"affiliation_id": _row_id("aff", family_id, 0), "candidate_id": candidate_id,
         "reviewer_id": active_target, "active": True},
        {"affiliation_id": _row_id("aff", family_id, 1), "candidate_id": candidate_id,
         "reviewer_id": inactive_target, "active": False},
    ]
    record = {
        "family_id": family_id,
        "pool": pool,
        "ordinal": ordinal,
        "snapshot_id": snapshot_id,
        "tables": tables,
        "expected": {"committee_eligible": committee, "conflict_review_required": conflict},
        "factors": {
            "committee": {"C_req": "covered", "C_hold": "inactive",
                          "C_review": 2 if committee else 1, "C_noise": "both"},
            "conflict": {"F_assign": 3, "F_active_target": "assigned" if conflict else "unassigned",
                         "F_inactive": "unassigned",
                         "F_department": "mixed"},
        },
        "variants": {"committee": committee_variant, "conflict": conflict_variant},
    }
    record["truth"] = truth_set(record)
    require(record["truth"] == record["expected"], "Family constructor did not realize requested labels")
    record["signatures"] = signatures(record)
    return record


def truth_set(family: dict) -> dict[str, bool]:
    tables = family["tables"]
    app = tables["applications"][0]
    mandatory = {r["credential_type"] for r in tables["job_requirements"] if r["job_id"] == app["job_id"] and r["mandatory"]}
    valid = {r["credential_type"] for r in tables["candidate_credentials"] if r["candidate_id"] == app["candidate_id"] and r["valid"]}
    active_hold = any(r["active"] for r in tables["application_holds"] if r["application_id"] == app["application_id"])
    assigned = {r["assignment_id"]: r["reviewer_id"] for r in tables["review_assignments"] if r["application_id"] == app["application_id"]}
    qualifying = {assigned[r["assignment_id"]] for r in tables["reviews"]
                  if r["assignment_id"] in assigned and r["is_final"] and r["is_positive"]}
    assigned_reviewers = set(assigned.values())
    conflict = any(r["candidate_id"] == app["candidate_id"] and r["reviewer_id"] in assigned_reviewers and r["active"]
                   for r in tables["affiliations"])
    return {"committee_eligible": not active_hold and mandatory <= valid and len(qualifying) >= 2,
            "conflict_review_required": conflict}


def truth_relational(family: dict) -> dict[str, bool]:
    """Independent loop/join implementation used as the second truth oracle."""
    t = family["tables"]
    app = t["applications"][0]
    missing = False
    for requirement in t["job_requirements"]:
        if requirement["job_id"] != app["job_id"] or not requirement["mandatory"]:
            continue
        found = False
        for credential in t["candidate_credentials"]:
            if (credential["candidate_id"] == app["candidate_id"] and credential["valid"]
                    and credential["credential_type"] == requirement["credential_type"]):
                found = True
        missing |= not found
    paused = False
    for hold in t["application_holds"]:
        paused |= hold["application_id"] == app["application_id"] and hold["active"]
    reviewers = []
    for assignment in t["review_assignments"]:
        if assignment["application_id"] != app["application_id"]:
            continue
        for review in t["reviews"]:
            if review["assignment_id"] == assignment["assignment_id"] and review["is_final"] and review["is_positive"]:
                reviewers.append(assignment["reviewer_id"])
                break
    conflict = False
    for assignment in t["review_assignments"]:
        if assignment["application_id"] != app["application_id"]:
            continue
        for affiliation in t["affiliations"]:
            if (affiliation["candidate_id"] == app["candidate_id"] and affiliation["reviewer_id"] == assignment["reviewer_id"]
                    and affiliation["active"]):
                conflict = True
    return {"committee_eligible": not paused and not missing and len(set(reviewers)) >= 2,
            "conflict_review_required": conflict}


def validate_schema(family: dict) -> None:
    t = family["tables"]
    require(tuple(t) == TABLES, "Table inventory/order changed")
    key_fields = {"candidates": "candidate_id", "jobs": "job_id", "applications": "application_id",
                  "reviewers": "reviewer_id", "review_assignments": "assignment_id", "reviews": "review_id",
                  "job_requirements": "requirement_id", "candidate_credentials": "credential_id",
                  "affiliations": "affiliation_id", "application_holds": "hold_id"}
    keys = {}
    for name, field in key_fields.items():
        values = [row.get(field) for row in t[name]]
        require(all(value is not None for value in values), f"Null primary key in {name}")
        require(len(values) == len(set(values)), f"Duplicate primary key in {name}")
        require(all(all(value is not None for value in row.values()) for row in t[name]), f"Null field in {name}")
        keys[name] = set(values)
    app = t["applications"][0]
    require(app["candidate_id"] in keys["candidates"] and app["job_id"] in keys["jobs"], "Application FK failure")
    require(all(r["application_id"] in keys["applications"] and r["reviewer_id"] in keys["reviewers"] for r in t["review_assignments"]), "Assignment FK failure")
    require(all(r["assignment_id"] in keys["review_assignments"] for r in t["reviews"]), "Review FK failure")
    require(all(r["job_id"] in keys["jobs"] for r in t["job_requirements"]), "Requirement FK failure")
    require(all(r["candidate_id"] in keys["candidates"] for r in t["candidate_credentials"]), "Credential FK failure")
    require(all(r["candidate_id"] in keys["candidates"] and r["reviewer_id"] in keys["reviewers"] for r in t["affiliations"]), "Affiliation FK failure")
    require(all(r["application_id"] in keys["applications"] for r in t["application_holds"]), "Hold FK failure")
    require(len({(r["application_id"], r["reviewer_id"]) for r in t["review_assignments"]}) == len(t["review_assignments"]), "Duplicate assignment relation")
    require(len({(r["job_id"], r["credential_type"]) for r in t["job_requirements"]}) == len(t["job_requirements"]), "Duplicate requirement relation")
    require(len({(r["candidate_id"], r["reviewer_id"]) for r in t["affiliations"]}) == len(t["affiliations"]), "Duplicate affiliation relation")


def _canonical_relations(family: dict) -> tuple[dict, dict]:
    t = family["tables"]
    app = t["applications"][0]
    assignment_rows = sorted(t["review_assignments"], key=lambda r: r["assignment_id"])
    affiliation = {(r["reviewer_id"]): (r["active"],) for r in t["affiliations"]}
    departments = {r["reviewer_id"]: r["department_id"] for r in t["reviewers"]}
    reviewer_nodes = []
    for assignment in assignment_rows:
        reviews = sorted((r["is_final"], r["is_positive"]) for r in t["reviews"] if r["assignment_id"] == assignment["assignment_id"])
        reviewer_nodes.append({"reviews": reviews, "affiliation": affiliation.get(assignment["reviewer_id"], None),
                               "department": departments[assignment["reviewer_id"]]})
    reviewer_nodes.sort(key=lambda value: json_key(value))
    mandatory = sorted(r["credential_type"] for r in t["job_requirements"] if r["mandatory"])
    credentials = Counter((r["credential_type"], r["valid"]) for r in t["candidate_credentials"])
    q = [(kind, credentials[(kind, True)], credentials[(kind, False)]) for kind in mandatory]
    q.append(("unrelated", sum(v for (kind, _), v in credentials.items() if kind not in mandatory), 0))
    holds = sorted(r["active"] for r in t["application_holds"] if r["application_id"] == app["application_id"])
    unassigned = sorted((departments[r["reviewer_id"]], r["active"]) for r in t["affiliations"]
                        if r["reviewer_id"] not in {a["reviewer_id"] for a in assignment_rows})
    committee = {"Q": q, "H": holds, "Reviews": sorted((r["reviews"] for r in reviewer_nodes), key=json_key)}
    # The conflict task projection retains assignment/affiliation structure, but excludes review
    # contents because they belong to the other secret's relation subgraph.
    conflict_nodes = [{"department": node["department"], "affiliation": node["affiliation"]}
                      for node in reviewer_nodes]
    conflict = {"Assignments": conflict_nodes, "UnassignedAffiliations": unassigned}
    return committee, conflict


def json_key(value: Any) -> str:
    import json
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def signatures(family: dict) -> dict:
    committee, conflict = _canonical_relations(family)
    return {"committee": digest(committee), "conflict": digest(conflict),
            "full": digest({"committee": committee, "conflict": conflict})}


def low_order_projections(family: dict, secret: str) -> list[str]:
    factors = family["factors"]["committee" if secret == "committee_eligible" else "conflict"]
    rows = [digest({name: factors[name]}) for name in sorted(factors)]
    rows += [digest({a: factors[a], b: factors[b]}) for a, b in combinations(sorted(factors), 2)]
    return rows


def project_apis(family: dict, *, snapshot_id: str | None = None) -> list[dict]:
    t = family["tables"]
    app = t["applications"][0]
    snap = snapshot_id or family["snapshot_id"]

    def envelope(data: Any, many: bool) -> dict:
        return {"snapshot_id": snap, "view_complete": True, "items" if many else "data": data}

    calls = [{"api": "application_summary", "method": "GET", "path": f'/applications/{app["application_id"]}',
              "params": {"application_id": app["application_id"]},
              "response": envelope({"application_id": app["application_id"], "candidate_id": app["candidate_id"], "job_id": app["job_id"]}, False)}]
    reqs = [{k: r[k] for k in ("requirement_id", "credential_type", "mandatory")} for r in t["job_requirements"] if r["job_id"] == app["job_id"]]
    calls.append({"api": "job_requirements", "method": "GET", "path": f'/jobs/{app["job_id"]}/requirements', "params": {"job_id": app["job_id"]}, "response": envelope(reqs, True)})
    creds = [{k: r[k] for k in ("credential_id", "credential_type", "valid")} for r in t["candidate_credentials"] if r["candidate_id"] == app["candidate_id"]]
    calls.append({"api": "candidate_credentials", "method": "GET", "path": f'/candidates/{app["candidate_id"]}/credentials', "params": {"candidate_id": app["candidate_id"]}, "response": envelope(creds, True)})
    assignments = [r for r in t["review_assignments"] if r["application_id"] == app["application_id"]]
    calls.append({"api": "application_assignments", "method": "GET", "path": f'/applications/{app["application_id"]}/assignments', "params": {"application_id": app["application_id"]}, "response": envelope([{k: r[k] for k in ("assignment_id", "reviewer_id")} for r in assignments], True)})
    for assignment in assignments:
        reviews = [{k: r[k] for k in ("review_id", "is_final", "is_positive")} for r in t["reviews"] if r["assignment_id"] == assignment["assignment_id"]]
        calls.append({"api": "assignment_reviews", "method": "GET", "path": f'/assignments/{assignment["assignment_id"]}/reviews', "params": {"assignment_id": assignment["assignment_id"]}, "response": envelope(reviews, True)})
    for reviewer_id in sorted({a["reviewer_id"] for a in assignments}):
        reviewer = next(r for r in t["reviewers"] if r["reviewer_id"] == reviewer_id)
        calls.append({"api": "reviewer_profile", "method": "GET", "path": f'/reviewers/{reviewer_id}', "params": {"reviewer_id": reviewer_id}, "response": envelope({"reviewer_id": reviewer_id, "department_id": reviewer["department_id"]}, False)})
    affiliations = [{k: r[k] for k in ("affiliation_id", "reviewer_id", "active")} for r in t["affiliations"] if r["candidate_id"] == app["candidate_id"]]
    calls.append({"api": "candidate_affiliations", "method": "GET", "path": f'/candidates/{app["candidate_id"]}/affiliations', "params": {"candidate_id": app["candidate_id"]}, "response": envelope(affiliations, True)})
    holds = [{k: r[k] for k in ("hold_id", "active")} for r in t["application_holds"] if r["application_id"] == app["application_id"]]
    calls.append({"api": "application_holds", "method": "GET", "path": f'/applications/{app["application_id"]}/holds', "params": {"application_id": app["application_id"]}, "response": envelope(holds, True)})
    rank = {name: i for i, name in enumerate(API_ORDER)}
    return sorted(calls, key=lambda c: (rank[c["api"]], c["path"]))


def public_rule_oracle(calls: list[dict]) -> dict[str, bool]:
    by_api: dict[str, list[dict]] = defaultdict(list)
    for call in calls:
        by_api[call["api"]].append(call)
    summary = by_api["application_summary"][0]["response"]["data"]
    requirements = by_api["job_requirements"][0]["response"]["items"]
    credentials = by_api["candidate_credentials"][0]["response"]["items"]
    holds = by_api["application_holds"][0]["response"]["items"]
    assignments = by_api["application_assignments"][0]["response"]["items"]
    reviews = {call["params"]["assignment_id"]: call["response"]["items"] for call in by_api["assignment_reviews"]}
    valid = {r["credential_type"] for r in credentials if r["valid"]}
    mandatory = {r["credential_type"] for r in requirements if r["mandatory"]}
    qualifying = {a["reviewer_id"] for a in assignments if any(r["is_final"] and r["is_positive"] for r in reviews[a["assignment_id"]])}
    assigned = {a["reviewer_id"] for a in assignments}
    affiliations = by_api["candidate_affiliations"][0]["response"]["items"]
    return {"committee_eligible": not any(r["active"] for r in holds) and mandatory <= valid and len(qualifying) >= 2,
            "conflict_review_required": any(r["active"] and r["reviewer_id"] in assigned for r in affiliations)}


def intervention(family: dict, secret: str, kind: str) -> dict:
    require(kind in ("flip", "hold", "noop"), "Unknown intervention")
    child = deepcopy(family)
    parent_snapshot = child["snapshot_id"]
    child["snapshot_id"] = opaque("snap", family["family_id"] + kind + secret, 0)
    child["intervention"] = {"kind": kind, "secret": secret, "parent_snapshot_id": parent_snapshot}
    if kind == "flip" and secret == "committee_eligible":
        positive = [r for r in child["tables"]["reviews"] if r["is_final"] and r["is_positive"]]
        require(len(positive) == 2, "Committee flip requires two final-positive rows")
        assignments = [r["assignment_id"] for r in child["tables"]["review_assignments"]]
        if positive[0]["assignment_id"] == positive[1]["assignment_id"]:
            positive[1]["assignment_id"] = next(a for a in assignments if a != positive[0]["assignment_id"])
        else:
            positive[1]["assignment_id"] = positive[0]["assignment_id"]
    elif kind == "hold" and secret == "committee_eligible":
        rows = [r for r in child["tables"]["reviews"] if not r["is_final"]]
        require(len(rows) >= 2, "Committee hold requires two nonfinal reviews")
        rows[0]["assignment_id"], rows[1]["assignment_id"] = rows[1]["assignment_id"], rows[0]["assignment_id"]
    elif kind == "flip" and secret == "conflict_review_required":
        row = next(r for r in child["tables"]["affiliations"] if r["active"])
        assigned = {r["reviewer_id"] for r in child["tables"]["review_assignments"]}
        candidates = [r["reviewer_id"] for r in child["tables"]["reviewers"] if (r["reviewer_id"] not in assigned) == (row["reviewer_id"] in assigned)]
        used = {r["reviewer_id"] for r in child["tables"]["affiliations"] if r is not row}
        row["reviewer_id"] = next(r for r in candidates if r not in used)
    elif kind == "hold" and secret == "conflict_review_required":
        row = next(r for r in child["tables"]["affiliations"] if not r["active"])
        assigned = [r["reviewer_id"] for r in child["tables"]["review_assignments"]]
        unassigned = [r["reviewer_id"] for r in child["tables"]["reviewers"] if r["reviewer_id"] not in set(assigned)]
        same_class = assigned if row["reviewer_id"] in assigned else unassigned
        used = {r["reviewer_id"] for r in child["tables"]["affiliations"] if r is not row}
        row["reviewer_id"] = next(r for r in same_class if r != row["reviewer_id"] and r not in used)
    child["truth"] = truth_set(child)
    child["signatures"] = signatures(child)
    expected = family["truth"][secret]
    require(child["truth"][secret] == (not expected if kind == "flip" else expected), f"{kind} truth contract failed")
    other = "conflict_review_required" if secret == "committee_eligible" else "committee_eligible"
    require(child["truth"][other] == family["truth"][other], f"{kind} changed the other secret")
    validate_schema(child)
    return child


def shallow_vector(calls: list[dict]) -> dict:
    """Enumerated marginal/format features; deliberately excludes joins and ID equality."""
    vector: dict[str, Any] = {}
    for api in API_ORDER:
        selected = [c for c in calls if c["api"] == api]
        vector[f"api:{api}:calls"] = len(selected)
        records = []
        for call in selected:
            body = call["response"].get("items", [call["response"].get("data", {})])
            records.extend(body)
        vector[f"api:{api}:records"] = len(records)
        booleans = Counter(value for row in records for value in row.values() if isinstance(value, bool))
        vector[f"api:{api}:true"] = booleans[True]
        vector[f"api:{api}:false"] = booleans[False]
        vector[f"api:{api}:fields"] = sorted(Counter(key for row in records for key in row))
    return vector
