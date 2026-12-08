#!/usr/bin/env python3
"""Own-attempt formal Gemma training/O5 worker; no scheduler or ledger writer.

The controller must supply actual, pinned pilot, numerical, budget and source
evidence. A boolean aggregate, synthetic fixture or this module's presence never
authorizes a GPU. O7 is deliberately not implemented or marked passed here.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import time
import traceback

MODEL_ID = "google/gemma-3-4b-it"
REVISION = "093f9f388b31de276ce2de164bdc2081324b9767"
SEEDS = (2167464750, 2899209285, 592642898)
ARMS = ("M_E00", "M_E10", "M_E01")
PHASES = ("train", "o5")
PURPOSES = ("scientific", "technical_replay")
O5_MANIFEST_SHA = "9a07b298a80c685880e6a2c3f45e1f20dbfee87ec9c4fe42cf608ea16da53b3a"
CORE_SHA = "960c00e8e03e1fa54ab3dcd5787dfb5bcaffac9e251291d1310a36d66bf455b2"
FORMAL_TENSOR_COMPARE_SHA = "37db81e1ca5bdaad737a710217847c9ee75564c40169b5b4ea30e23a81ae58f4"
TENSOR_COMPARE_SHA = "023687e34cb36ed9eb6b9a0f07b5625a6cde1b47b9fb03289318f410a663a024"
PILOT_PHASES = ("reference", "from_scratch_replay", "cold_resume", "numerical")
REPRODUCTION_REVISION_SHA = "6c7839f8427287d9dac61c595da0ddba3ebe52e6ed72769696d1ad7a38a85b27"
REPRODUCTION_REVISION_REVIEW_SHA = "a378b51d3058153079202a57548521ac3a5b93a30a92bc2d61ead48de9e41291"
FAILURE_AUDIT_SHA = "c962c70eda47c0a6353a3117f4d3f92fa6c1a9414fad4b05fc8fb8707ff80a7b"
ALLOWED_HISTORICAL_CATEGORY_FAILURE = "Exact primary same-layout/reproduction candidate category flip: reference_vs_phase_batch8"


class GateError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise GateError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path); temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def append(path, value):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush(); os.fsync(stream.fileno())


def pin_file(pin):
    require(isinstance(pin, dict) and {"path", "sha256"} <= set(pin), "Missing file pin")
    path = Path(pin["path"])
    require(path.is_absolute() and path.is_file() and not path.is_symlink(), "Pin is not an absolute regular file")
    require(re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]) and sha(path) == pin["sha256"], "Pin SHA mismatch: " + str(path))
    return path


def rows(path):
    output = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            require(line.strip(), "Blank raw row")
            output.append(json.loads(line))
    return output


def members(root, manifest):
    root = Path(root)
    require(root.is_absolute() and root.is_dir() and not root.is_symlink(), "Invalid artifact root")
    files = manifest.get("files"); require(isinstance(files, list) and files, "Empty artifact manifest")
    seen = set()
    for item in files:
        relative = Path(item["path"])
        require(not relative.is_absolute() and ".." not in relative.parts and str(relative) not in seen, "Unsafe/duplicate member")
        seen.add(str(relative)); source = root / relative
        require(source.is_file() and not source.is_symlink() and source.resolve().is_relative_to(root.resolve()), "Missing/escaping artifact")
        require(source.stat().st_size == item["bytes"] and sha(source) == item["sha256"], "Artifact member SHA mismatch")
    return seen


def module_from_pin(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, "Source import unavailable")
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def parent_observation(pin, expected_job=None):
    """Recompute one actual parent from raw sacct; never count .batch/.extern."""
    value = read(pin_file(pin))
    require(value.get("schema") == "slurm-parent-accounting-v1", "Raw Slurm parent accounting required")
    job = str(value.get("job_id"))
    require(re.fullmatch(r"[0-9]+", job) and (expected_job is None or job == str(expected_job)), "Wrong Slurm parent")
    raw = value.get("raw_sacct")
    require(isinstance(raw, str), "Original sacct response missing")
    matched = [line.split("|") for line in raw.splitlines() if line.split("|")[0] == job]
    require(len(matched) == 1 and len(matched[0]) >= 7, "Missing/duplicate exact sacct parent")
    row = matched[0]; state = row[1].split()[0].rstrip("+")
    require(row[2].isdigit() and row[3].isdigit() and row[5].isdigit(), "Invalid sacct elapsed/CPU/time-limit fields")
    elapsed, cpus, limit = int(row[2]), int(row[3]), 60 * int(row[5])
    tres = dict(piece.split("=", 1) for piece in row[4].split(",") if "=" in piece)
    generic = tres.get("gres/gpu")
    gpu = int(generic) if generic is not None and generic.isdigit() else sum(int(v) for k, v in tres.items() if k.startswith("gres/gpu:") and v.isdigit())
    terminal = state in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "PREEMPTED", "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE")
    require(limit > 0 and elapsed >= 0 and cpus >= 0 and gpu >= 0, "Invalid parent resources")
    require((state == "PENDING" and gpu == 0 and cpus == 0 and elapsed == 0) or (gpu == 1 and cpus == 4), "Parent is not an independent 1GPU/4CPU allocation")
    return {"job_id": job, "state": state, "elapsed_seconds": elapsed, "allocated_GPUs": gpu,
        "allocated_CPUs": cpus, "limit_seconds": limit, "exit_code": row[6], "terminal": terminal,
        "actual_observed_GPU_seconds": elapsed * gpu, "actual_observed_CPU_seconds": elapsed * cpus}


def parent_completed(pin, expected_job):
    value = parent_observation(pin, expected_job)
    require(value["state"] == "COMPLETED" and value["exit_code"] == "0:0" and value["elapsed_seconds"] > 0,
            "Parent not actually completed successfully")
    return value

def verify_attempt(binding, *, expected_phase=None, expected_purpose=None, terminal=True):
    receipt = read(pin_file(binding["receipt"]))
    if terminal:
        require(receipt.get("passed") is True, "Underlying attempt not passed")
    if expected_phase is not None:
        require(receipt.get("phase") == expected_phase, "Underlying attempt phase mismatch")
    if expected_purpose is not None:
        require(receipt.get("purpose") == expected_purpose, "Underlying attempt purpose mismatch")
    root = Path(binding["root"])
    manifest = read(pin_file({"path": str(root / "artifact_manifest.json"), "sha256": receipt["artifact_manifest_sha256"]}))
    seen = members(root, manifest)
    job_id = receipt.get("slurm_job_id") or receipt.get("result", {}).get("identity", {}).get("slurm_job_id")
    require(job_id and re.fullmatch(r"[0-9]+", str(job_id)), "Underlying actual Slurm parent identity missing")
    parent_completed(binding["parent_accounting"], job_id)
    return receipt, root, seen


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def receipt_parent_job_id(receipt):
    """Use the actual top-level job even when an original FAILED result is {}."""
    job = receipt.get("slurm_job_id") or receipt.get("result", {}).get("identity", {}).get("slurm_job_id")
    require(re.fullmatch(r"[0-9]+", str(job)) is not None, "Original actual parent identity missing")
    return str(job)


def validate_reproduction_revision(admission):
    """Verify the declared scope correction, never numerical acceptance itself.

    Internal paths in the original record are provenance, not mutable runtime
    paths. Explicit runtime references must preserve every original byte SHA.
    """
    binding = admission["reproduction_acceptance_revision"]
    require(binding["revision"]["sha256"] == REPRODUCTION_REVISION_SHA
            and binding["independent_revision_review"]["sha256"] == REPRODUCTION_REVISION_REVIEW_SHA,
            "Different/unreviewed reproduction interpretation revision")
    revision = read(pin_file(binding["revision"]))
    reviewed = read(pin_file(binding["independent_revision_review"]))
    require(revision.get("schema") == "gemma-reproduction-acceptance-revision-v1"
            and revision.get("model_id") == MODEL_ID and revision.get("model_revision") == REVISION
            and revision.get("origin") == "independently_adjudicated_engineering_interpretation_alignment_with_original_approved_statistical_design"
            and revision.get("main_allowed") is False and revision.get("old_failures_reclassified") is False
            and revision.get("numerical_limits") is None and revision.get("new_user_numeric_tolerance_claimed") is False
            and revision.get("runtime_dispatch_allowed_by_this_revision_alone") is False,
            "Reproduction revision cannot invent acceptance/user numeric limits")
    require(reviewed.get("schema") == "gemma-reproduction-acceptance-revision-independent-review-v1"
            and reviewed.get("reviewed") is True and reviewed.get("passed") is True
            and reviewed["revision"]["sha256"] == binding["revision"]["sha256"]
            and reviewed.get("actual_statistical_reproducibility_accepted") is False
            and reviewed.get("numerical_limits_assigned") is False and reviewed.get("main_allowed") is False,
            "Interpretation revision review must not impersonate actual statistical acceptance")
    require(revision["policy"] == {
        "RNG_mode_data_cursor_optimizer_steps_and_frozen_base": "exact_hard_stop",
        "cross_optimization_endpoint": "complete_observations_independent_actual_statistical_review",
        "fixed_checkpoint_same_layout": "exact_hard_stop", "full1024_pilot_limits_reusable": False,
        "initial_and_immediate_restored_complete_state": "exact_hard_stop",
        "nonfinite_or_source_data_config_boundary_identity_failures": "exact_hard_stop",
        "serial": "diagnostic_disclosed"}, "Fixed-checkpoint/hard identity gates were weakened")
    expected = {key: revision[key] for key in ("original_design", "original_protocol", "actual_visible_user_context",
               "historical_scope_authorization", "historical_agent_written_batch8_amendment")}
    for domain in ("methodology", "statistics"):
        for form in ("human", "machine"):
            expected[domain + "_" + form] = revision[domain + "_adjudication"][form]
    references = binding.get("runtime_references")
    require(isinstance(references, dict) and set(references) == set(expected), "Complete original/runtime revision reference mapping required")
    for name, original in expected.items():
        require(references[name]["sha256"] == original["sha256"], "Revision runtime evidence SHA changed: " + name)
        pin_file(references[name])
    policy = admission.get("batch8_policy_revision", {})
    require(policy.get("authorization", {}).get("sha256") == expected["historical_scope_authorization"]["sha256"]
            and policy.get("amendment", {}).get("sha256") == expected["historical_agent_written_batch8_amendment"]["sha256"],
            "Historical policy provenance changed; it is not a verbatim cross-training human criterion")
    return revision


def pilot_failure_integrity(admission):
    """Read an independently executed, fail-aware CPU dossier; never fake PASS."""
    validate_reproduction_revision(admission)
    binding = admission["pilot_failure_evidence_audit"]
    require(binding["source"]["sha256"] == FAILURE_AUDIT_SHA, "Different/unreviewed failure-aware audit source")
    pin_file(binding["source"])
    receipt = read(pin_file(binding["receipt"])); request = read(pin_file(binding["request"]))
    require(receipt.get("schema") == "gemma-statistical-pilot-failure-evidence-audit-v1"
            and receipt.get("source_sha256") == FAILURE_AUDIT_SHA
            and receipt.get("passed") is False and receipt.get("evidence_integrity_complete") is True
            and receipt.get("failure") is None and receipt.get("statistical_reproducibility_accepted") is False
            and receipt.get("floating_tolerance_assigned") is False and receipt.get("main_allowed") is False
            and receipt.get("actual_GPU_used") is False and receipt.get("actual_model_forward_calls") == 0
            and receipt.get("request_sha256") == binding["request"]["sha256"],
            "Failure evidence dossier is incomplete or rewrites original failure/acceptance")
    require(request.get("schema") == "gemma-statistical-pilot-failure-audit-request-v1"
            and request.get("admission") == admission["pilot_admission"]
            and request.get("phases") == admission["pilot_evidence"], "Failure CPU audit is not the actual four original phase bindings")
    root = Path(binding["root"])
    manifest_pin = binding["artifact_manifest"]
    require(Path(manifest_pin["path"]) == root / "artifact_manifest.json"
            and manifest_pin["sha256"] == receipt.get("artifact_manifest_sha256"), "Failure audit output manifest not bound")
    manifest = read(pin_file(manifest_pin))
    require(manifest.get("schema") == "gemma-statistical-failure-evidence-artifact-manifest-v1", "Wrong failure audit output manifest")
    seen = members(root, manifest)
    result = receipt["result"]
    require(result.get("scope") == "terminal_failure_evidence_integrity_only_original_scientific_gate_failures_preserved"
            and result.get("original_gate_failures_preserved") is True
            and result.get("scientific_primary_category_gate_passed") is False
            and result.get("statistical_reproducibility_accepted") is False and result.get("main_allowed") is False
            and result.get("independent_tensor_recomputation_requested") is True
            and set(result.get("phase_checks", {})) == set(PILOT_PHASES), "Failure dossier cannot substitute numerical review")
    return {"binding": binding, "receipt": receipt, "result": result, "root": root, "seen": seen}


def verify_recorded_pilot_attempt(admission, phase, dossier):
    """Exact whitelist of completed historical category failures, not a retry."""
    binding = admission["pilot_evidence"][phase]; receipt = read(pin_file(binding["receipt"]))
    require(receipt.get("schema") == "gemma-statistical-pilot-worker-receipt-v1"
            and receipt.get("phase") == phase and receipt.get("admission_sha256") == admission["pilot_admission"]["sha256"],
            "Original observer receipt/source identity differs")
    root = Path(binding["root"])
    manifest = read(pin_file({"path": str(root / "artifact_manifest.json"), "sha256": receipt["artifact_manifest_sha256"]}))
    seen = members(root, manifest); parent = parent_observation(binding["parent_accounting"], receipt_parent_job_id(receipt))
    require(parent["terminal"] and parent["elapsed_seconds"] > 0, "Pilot physical parent must actually terminate")
    phase_audit = dossier["result"]["phase_checks"][phase]
    require(phase_audit.get("receipt") == binding["receipt"] and phase_audit.get("root") == str(root)
            and phase_audit.get("artifact_manifest_sha256") == receipt["artifact_manifest_sha256"]
            and phase_audit.get("parent_job") == parent["job_id"]
            and phase_audit.get("original_passed") is receipt.get("passed")
            and phase_audit.get("original_collection_complete") is receipt.get("collection_complete")
            and phase_audit.get("original_parent_state") == parent["state"]
            and phase_audit.get("original_parent_exit_code") == parent["exit_code"]
            and phase_audit.get("original_receipt_result") == receipt["result"],
            "Failure audit changed original status/result or physical identity")
    if receipt.get("passed") is True:
        require(receipt.get("collection_complete") is True and receipt.get("failure") is None
                and parent["state"] == "COMPLETED" and parent["exit_code"] == "0:0"
                and phase_audit.get("primary_category_gate_failed") is False, "Successful original pilot/parent mismatch")
    else:
        require(phase in ("from_scratch_replay", "cold_resume")
                and receipt.get("passed") is False and receipt.get("collection_complete") is False
                and receipt.get("status") == "FAILED_HARD_GATE_OR_INCOMPLETE" and receipt.get("result") == {}
                and parent["state"] == "FAILED" and parent["exit_code"] == "2:0"
                and phase_audit.get("primary_category_gate_failed") is True
                and phase_audit.get("original_failure_preserved") is True, "Only declared completed historical cross-optimization category failure may be collected")
        failure = receipt.get("failure"); pinned_member(root, seen, "failure.json")
        require(isinstance(failure, dict) and failure.get("error_type") == "GateError"
                and failure.get("message") == ALLOWED_HISTORICAL_CATEGORY_FAILURE
                and failure.get("stop_signal_received") is False
                and failure == read(root / "failure.json") == phase_audit.get("original_failure"),
                "Other failure cannot be softened by reproduction interpretation correction")
    require(receipt.get("statistical_reproducibility_accepted") is False and receipt.get("main_allowed") is False,
            "Original collection receipt cannot self-accept statistical reproduction")
    return receipt, root, seen, phase_audit


def pinned_member(root, seen, name):
    require(name in seen, "Required actual pilot member missing: " + name)
    path = root / name
    return {"path": str(path), "sha256": sha(path)}


def observer_source(admission):
    original = read(pin_file(admission["pilot_admission"]))
    require(original.get("schema") == "gemma-statistical-pilot-admission-v1"
            and original.get("model_id") == MODEL_ID and original.get("model_revision") == REVISION
            and original.get("master_seed") == 784424034
            and original["cpu_receipt"]["sha256"] == admission["cpu_receipt"]["sha256"]
            and original["environment_lock"]["sha256"] == admission["environment_lock"]["sha256"],
            "New same-source statistical observer admission required; old FAIL is not an acceptance")
    sources = [p for p in original["source_pins"] if Path(p["path"]).name == "gemma_statistical_pilot_worker.py"]
    require(len(sources) == 1, "Actual observer source pin missing/duplicate")
    observer = module_from_pin("formal_actual_statistical_observer", pin_file(sources[0]))
    require(observer.CORE_SHA == CORE_SHA and observer.TENSOR_COMPARE_SHA == TENSOR_COMPARE_SHA,
            "Observer numerical arithmetic/comparator changed")
    policy = observer.validate_batch8_policy(original)
    require(admission.get("batch8_policy_revision") == policy, "Current admission omitted/changed explicit batch8 policy revision")
    return original, observer, sources[0], policy


def validate_internal_engineering_plan(admission):
    binding=admission['engineering_plan_revision']
    require(binding['plan']['sha256']=='1a787c9e77f712044e44dd1e826f8ca13bb561f4e1ef4a68831da0246b3e0443',
      'Different unreviewed internal engineering planning successor')
    require(binding["review"]["sha256"] == "484c43a52241b21eb5392614b64806d153b354c24de1b7374cbdedb058a83692", "Different unreviewed internal plan review")
    plan=read(pin_file(binding['plan']));review=read(pin_file(binding['review']))
    require(plan.get('schema')=='gemma-internal-engineering-plan-revision-v1'
      and plan.get('origin')=='agent_internal_planning_guardrail_not_user_numeric_budget'
      and plan.get('engineering_cap_seconds')==28800 and plan.get('total_study_cap_seconds')==360000
      and plan.get('total_study_cap_changed') is False and plan.get('user_numeric_cap_claimed') is False
      and plan.get('actual_prior_GPU_seconds')==4495 and plan.get('actual_prior_allocated_CPU_seconds')==17980
      and plan.get('phase_limits_seconds')=={phase:4800 for phase in PILOT_PHASES}
      and plan.get('remaining_development_calibration_full_limit_seconds')==4800
      and plan.get('readiness_timeout_seconds')==1200 and plan.get('worker_shutdown_guard_seconds')==120
      and plan.get('deadline_origin')=='actual_Slurm_parent_elapsed_and_capture_monotonic_not_worker_start'
      and plan.get('runtime_dispatch_allowed_by_this_plan_alone') is False,'Internal plan actual scope/caps changed')
    require(review.get('schema')=='gemma-internal-engineering-plan-review-v1' and review.get('reviewed') is True
      and review.get('passed') is True and review.get('plan_sha256')==binding['plan']['sha256']
      and review.get('engineering_cap_seconds')==28800 and review.get('total_study_cap_seconds')==360000
      and review.get('phase_limits_seconds')=={phase:4800 for phase in PILOT_PHASES}
      and review.get('readiness_timeout_seconds')==1200 and review.get('worker_shutdown_guard_seconds')==120
      and review.get('remaining_development_calibration_full_limit_seconds')==4800,
      'Independent engineering plan review missing or inconsistent')
    require(4495+sum(plan['phase_limits_seconds'].values())+4800+60==plan.get('full_old_plus_new_and_remaining_reserved_GPU_seconds')==28555
      and 28555<=28800,'Complete old/pilot/calibration planning arithmetic does not close')
    policy = admission.get("batch8_policy_revision", {})
    require(plan["existing_scope_authorization"]["sha256"] == policy["authorization"]["sha256"]
            and review.get("authorization_sha256") == policy["authorization"]["sha256"]
            and review.get("batch8_amendment_sha256") == policy["amendment"]["sha256"], "Internal plan authorization not the actual runtime policy pins")
    pin_file(policy["authorization"]); pin_file(policy["amendment"])
    return plan


def pilot_prior_parent_pins(admission):
    """Actual old failures + all ended predecessor phases remain physical cost."""
    original = read(pin_file(admission["pilot_admission"]))
    resource = read(pin_file(original["pilot_resource_gate"]))
    if original.get("schema") == "gemma-statistical-pilot-admission-v1":
        _, observer, _, _ = observer_source(admission)
        observer.verify_historical_prior(original, resource)
        prior = resource["prior_terminal_parent_accounting"]
        gpu_field, cpu_field = "actual_prior_GPU_seconds", "actual_prior_CPU_seconds"
    else:
        # Only accounting of immutable historical attempts uses the predecessor.
        require(original.get("schema") == "gemma-pilot-admission-v1"
                and resource.get("schema") in ("gemma_pilot_resource_admission_v1", "gemma_pilot_resource_admission_v2"),
                "Unknown original physical accounting contract")
        prior = resource.get("prior_terminal_parent_accounting", [])
        gpu_field, cpu_field = "actual_prior_pilot_GPU_seconds", "actual_prior_pilot_CPU_seconds"
    result = {}; gpu = cpu = 0
    for source in prior:
        observed = parent_observation(source)
        require(observed["terminal"] and observed["job_id"] not in result, "Historical parent duplicate/nonterminal")
        result[observed["job_id"]] = source
        gpu += observed["actual_observed_GPU_seconds"]; cpu += observed["actual_observed_CPU_seconds"]
    require(resource.get(gpu_field, 0) == gpu and resource.get(cpu_field, 0) == cpu,
            "Historical GPU/CPU totals differ from original raw physical parents")
    return result


def _finite_pilot_row(value, update):
    require(value.get("update") == update and value.get("cursor") == 4 * update
            and type(value.get("loss")) in (int, float) and math.isfinite(value["loss"]), "Incomplete/nonfinite actual dev trajectory")
    finite = value["finite_check"]
    require(finite.get("finite") is True and finite.get("actual_tensors") == 448
            and finite.get("LoRA_tensors") == 112 and finite.get("AdamW_states") == 112
            and finite.get("optimizer_step") == update, "Actual complete dev finite tensor/step coverage missing")
    require(isinstance(value["token_lengths"], list) and len(value["token_lengths"]) == 4,
            "Actual four presentation lengths missing")
    for key in ("RNG", "mode", "parameters", "optimizer", "combined"):
        require(re.fullmatch(r"[0-9a-f]{64}", value["state"]["training"][key]), "Missing actual complete dev state hash")


def record_pilot_endpoint_observation(phase, comparison, observations):
    """Separate same-checkpoint forward gates from different-weight observation."""
    require(phase in ("from_scratch_replay", "cold_resume", "numerical"), "Unknown pilot comparison object")
    require(comparison.get("queries") == 560 and comparison.get("candidate_sequences") == 1680
            and type(comparison.get("category_difference_count")) is int
            and comparison["category_difference_count"] == len(comparison.get("category_differences", []))
            and 0 <= comparison["category_difference_count"] <= 560, "Incomplete categorical observation census")
    if phase == "numerical":
        require(comparison["category_difference_count"] == 0, "Same complete checkpoint restored32/reference forward category flip")
        observations["same_layout_forward"].append({"comparison": "reference_vs_restored_same_checkpoint", **comparison})
    else:
        observations["training_reproduction_forward"].append({"phase": phase, **comparison})


def tensor_observation_paths(record, root, seen, update):
    """Verify direct or the one original per-step transitive SHA chain."""
    for key in ("receipt", "metrics"):
        path = pin_file(record[key]); require(path.is_relative_to(root), "Actual tensor observation outside original artifact root")
        relative = str(path.relative_to(root))
        if key == "receipt" and relative not in seen:
            # The immutable de6 parent writer excluded every basename receipt.json.
            # It did cover comparisons.json, whose exact per-step pin covers this
            # child receipt. Never rewrite that parent or infer a missing weight.
            require(update in (16,32) and path == root / ("tensor_comparison_%d/receipt.json" % update)
                    and Path(record["metrics"]["path"]) == root / ("tensor_comparison_%d/tensor_observations.json" % update),
                    "Uncovered tensor receipt is not the original standard per-step child")
            pinned_member(root, seen, "comparisons.json")
            candidates = [x for x in read(root / "comparisons.json")["checkpoint_tensor_comparisons"] if x.get("update") == update]
            require(len(candidates) == 1 and candidates[0] == record,
                    "Original parent comparisons do not bind this exact child receipt/metrics SHA")
        else:
            require(relative in seen, "Actual tensor metric/receipt not covered by the complete original manifest")


def _tensor_observation(record, root, seen, reference_root, identity, order_pin, update, *, actual_checkpoint_root=None):
    require(record.get("update") == update and record.get("status") == "OBSERVATION_COMPLETE", "Complete checkpoint vector observation missing")
    tensor_observation_paths(record, root, seen, update)
    receipt = read(pin_file(record["receipt"])); metric = read(pin_file(record["metrics"]))
    require(receipt.get("schema") == "gemma-repro-tensor-observation-receipt-v1"
            and receipt.get("status") == "OBSERVATION_COMPLETE" and receipt.get("source_sha256") == TENSOR_COMPARE_SHA
            and receipt.get("strict_invariants_equal") is True and receipt.get("actual_tensor_count") == 448
            and receipt.get("saved_runtime_parameter_hash_binding") == "EXACT"
            and receipt.get("CPU_RNG_changed") is False and receipt.get("CUDA_initialization_changed") is False
            and receipt.get("checkpoint_inputs_written") is False and receipt.get("tolerance_applied") is False
            and receipt.get("metrics") == record["metrics"], "Tensor observations are not the accepted actual comparator execution")
    require(metric.get("schema") == "gemma-repro-tensor-distance-observations-v1"
            and metric.get("science_identity") == identity and metric.get("update") == update
            and metric.get("cursor") == 4 * update and metric.get("total_tensors") == 448
            and metric.get("continuous_tensors") == 336 and metric.get("discrete_step_tensors") == 112
            and metric.get("relative_denominator_floor") == 1e-12 and metric.get("tolerance_applied") is False,
            "Actual tensor observation scope/definitions changed")
    require(metric["parameter_layer_mapping"].get("status") == "OBSERVED_LIVE_OPTIMIZER_ORDER"
            and metric["parameter_layer_mapping"].get("source") == order_pin, "Actual live optimizer mapping missing; NA cannot pass formal admission")
    actual_checkpoint_root = root if actual_checkpoint_root is None else actual_checkpoint_root
    for side, checkpoint_root in (("reference_checkpoint", reference_root / ("checkpoint_%d" % update)),
                                  ("actual_checkpoint", actual_checkpoint_root / ("checkpoint_%d" % update))):
        value = metric[side]
        require(Path(value["path"]) == checkpoint_root and value["manifest_sha256"] == sha(checkpoint_root / "manifest.json"),
                "Vector observation checkpoint is not the actual same-source phase checkpoint")
    per_tensor = metric.get("per_tensor")
    require(isinstance(per_tensor, list) and len(per_tensor) == 448 and len({x["name"] for x in per_tensor}) == 448,
            "Actual vector member closure incomplete")
    continuous = [x for x in per_tensor if x["kind"] != "discrete_AdamW_step"]
    require(len(continuous) == 336 and all(x.get("exact_equal") is True for x in per_tensor if x["kind"] == "discrete_AdamW_step"),
            "Actual optimizer discrete steps differ")
    metrics = ("max_absolute_difference", "max_symmetric_relative_difference", "L2_difference", "RMSE_difference")
    distances = {}
    for kind in ("LoRA", "AdamW_moments"):
        records = [x for x in continuous if x["kind"] == kind]
        require(len(records) == (112 if kind == "LoRA" else 224), "Actual vector class closure missing")
        for x in records:
            require(all(type(x.get(k)) in (int, float) and math.isfinite(x[k]) and x[k] >= 0 for k in metrics)
                    and x.get("layer") in range(26, 34), "Invalid/nonfinite actual vector distance")
        # Retain the entire per-layer summary, not just a convenient overall max.
        distances[kind] = {"global": metric["global"][kind],
                           "per_layer": {str(layer): metric["per_layer"][str(layer)][kind] for layer in range(26, 34)}}
        for layer, scopes in [("global", records)] + [(str(i), [x for x in records if x["layer"] == i]) for i in range(26, 34)]:
            aggregate = distances[kind]["global"] if layer == "global" else distances[kind]["per_layer"][layer]
            require(aggregate["numel"] == sum(x["numel"] for x in scopes)
                    and aggregate["max_absolute_difference"] == max(x["max_absolute_difference"] for x in scopes)
                    and aggregate["max_symmetric_relative_difference"] == max(x["max_symmetric_relative_difference"] for x in scopes),
                    "Vector global/layer aggregate differs from actual tensor observations")
            square = sum(x["sum_squared_difference"] for x in scopes)
            require(math.isclose(aggregate["L2_difference"], math.sqrt(square), rel_tol=1e-12, abs_tol=1e-15)
                    and math.isclose(aggregate["RMSE_difference"], math.sqrt(square / aggregate["numel"]), rel_tol=1e-12, abs_tol=1e-15),
                    "Vector L2/RMSE aggregate not mechanically derived")
    return {"update": update, "receipt": record["receipt"], "metrics": record["metrics"], "distances": distances}


def collect_statistical_pilot(admission, pilot):
    """Read all actual raw evidence. This collection never accepts float drift."""
    original, observer, observer_pin, policy = observer_source(admission)
    dossier = pilot_failure_integrity(admission)
    require(set(admission["pilot_evidence"]) == set(PILOT_PHASES), "All four actual same-source observer phases required")
    phase_data = {}; bindings = {}; common_identity = None; parent_jobs = set()
    for phase in PILOT_PHASES:
        binding = admission["pilot_evidence"][phase]
        receipt, root, seen, phase_audit = verify_recorded_pilot_attempt(admission, phase, dossier)
        job = receipt_parent_job_id(receipt)
        require(job not in parent_jobs, "Four phase receipts repeat one physical parent")
        parent_jobs.add(job)
        result = receipt["result"]  # Keep a FAILED result={} exactly as recorded.
        pinned_member(root, seen, "optimizer_parameter_order.json"); pinned_member(root, seen, "intent.json")
        order = read(root / "optimizer_parameter_order.json"); checkpoint_identity = order["science_identity"]
        identity = checkpoint_identity
        require(checkpoint_identity == phase_audit["identity"] and identity["master_seed"] == 784424034 and identity["arm"] == "M_E00"
                and identity["model_id"] == MODEL_ID and identity["model_revision"] == REVISION
                and identity["worker_sha256"] == observer_pin["sha256"] and identity["core_sha256"] == CORE_SHA
                and identity["code_commit"] == original["code_commit"]
                and identity["admission_sha256"] == admission["pilot_admission"]["sha256"]
                and identity["batch8_authorization_sha256"] == policy["authorization"]["sha256"]
                and identity["batch8_amendment_sha256"] == policy["amendment"]["sha256"],
                "Original live optimizer-order scientific identity changed")
        intent = read(root / "intent.json")
        require(intent["phase"] == phase and intent["attempt_id"] == receipt["attempt_id"]
                and str(intent["slurm_job_id"]) == job and intent["admission_sha256"] == admission["pilot_admission"]["sha256"],
                "Actual original physical intent/receipt differs")
        for key in ("config", "environment_lock"):
            require(identity[key + "_sha256"] == original[key]["sha256"], "Observer scientific pin changed: " + key)
        for key in ("training", "queries", "database"):
            require(identity[key + "_sha256"] == original["inputs"][key]["sha256"], "Observer original input changed: " + key)
        require(identity["model_manifest_sha256"] == original["model_snapshot"]["manifest"]["sha256"], "Observer base model changed")
        require(common_identity is None or common_identity == checkpoint_identity, "Four phases are not the same new scientific/source pin")
        common_identity = checkpoint_identity
        expected_executed = {"reference": 32, "from_scratch_replay": 32, "cold_resume": 16, "numerical": 0}[phase]
        require(phase_audit.get("executed_updates") == expected_executed and phase_audit.get("primary_queries") == 560,
                "Failure-aware actual raw count inventory incomplete")
        if receipt["passed"]:
            require(result.get("logical_total_updates") == 32 and result.get("logical_presentations") == 128
                    and result.get("scoring_queries") == 560 and result.get("candidate_sequences_per_scoring_pass") == 1680
                    and result.get("executed_updates") == expected_executed
                    and result.get("scoring_passes") == (3 if phase == "numerical" else 1)
                    and result.get("checkpoint_identity") == checkpoint_identity
                    and {k: v for k, v in result["identity"].items() if k not in ("phase", "attempt_id", "slurm_job_id")} == checkpoint_identity,
                    "Actual successful original observer inventory/identity incomplete")
            require(result.get("statistical_reproducibility_accepted") is False
                    and result.get("main_dispatch_allowed_by_this_receipt_alone") is False
                    and result.get("batch8_policy_revision") == policy and result.get("serial_output_is_not_primary") is True,
                    "Observer collection cannot auto-accept its own future float differences")
        required = ("initial_state.json", "terminal_state.json", "terminal_finite_check.json", "native_parity_probe.json",
                    "comparisons.json", "model_load_receipt.json", "optimizer_parameter_order.json", "scores_batch8.jsonl")
        for name in required: pinned_member(root, seen, name)
        trace = rows(root / "trajectory.jsonl") if phase != "numerical" else []
        expected_updates = range(17, 33) if phase == "cold_resume" else (range(1, 33) if phase != "numerical" else ())
        require([x["update"] for x in trace] == list(expected_updates), "Full actual dev future trajectory missing")
        require(trace == phase_audit["actual_trajectory"], "Independent failure audit/raw trajectory differs")
        for row in trace: _finite_pilot_row(row, row["update"])
        finite = read(root / "terminal_finite_check.json")
        require(finite.get("finite") is True and finite.get("actual_tensors") == 448 and finite.get("optimizer_step") == 32,
                "Terminal actual tensor/optimizer finite evidence incomplete")
        comparisons = read(root / "comparisons.json")
        hard = comparisons["hard_invariant_comparisons"]
        require(hard and all(x.get("exact_equal") is True and canonical(x["actual"]) == canonical(x["expected"]) for x in hard),
                "Actual hard invariant mismatch")
        require(comparisons.get("batch8_policy_revision") == policy and comparisons.get("serial_diagnostic_not_primary") is True,
                "Actual comparison policy not bound")
        parity = read(root / "native_parity_probe.json")
        require(parity.get("passed") is True and parity.get("training_state_unchanged") is True
                and parity.get("full_model_state_unchanged") is True and len(parity["head"]) == 3
                and {x["label"] for x in parity["head"]} == set(pilot.CANDIDATES)
                and all(x["full_argmax"] == x["retained_argmax"] for x in parity["head"])
                and parity["head_candidate_decisions"]["full"] == parity["head_candidate_decisions"]["retained"]
                and parity["cache"]["cache_true"] == parity["cache"]["cache_false"] and parity["cache"]["stop_ids"] == [1, 106],
                "Actual native interface/parity hard invariant mismatch")
        loaded = read(root / "model_load_receipt.json")
        require(loaded["source_sha256"] == CORE_SHA and loaded.get("base_checkpoint_loading_coverage", {}).get("passed") is True,
                "Incomplete/different actual model loader")
        require(order.get("science_identity") == checkpoint_identity and len(order.get("parameter_names", [])) == 112
                and order["parameter_names"] == loaded["trainable_names"], "True live optimizer-order evidence incomplete")
        require(comparisons["hard_invariant_comparisons"] == phase_audit["original_hard_comparisons"], "CPU audit hard original comparisons differ")
        phase_data[phase] = {"root": root, "seen": seen, "result": result, "trace": trace, "comparisons": comparisons, "audit": phase_audit,
                             "scores": rows(root / "scores_batch8.jsonl"), "initial": read(root / "initial_state.json"),
                             "final": read(root / "terminal_state.json"), "order": order}
        bindings[phase] = {"receipt": binding["receipt"], "artifact_manifest": {"path": str(root / "artifact_manifest.json"), "sha256": receipt["artifact_manifest_sha256"]},
                           "comparisons": pinned_member(root, seen, "comparisons.json"), "optimizer_parameter_order": pinned_member(root, seen, "optimizer_parameter_order.json"),
                           "original_passed": receipt["passed"], "original_parent_state": phase_audit["original_parent_state"],
                           "original_collection_complete": receipt["collection_complete"], "original_failure": receipt.get("failure"),
                           "original_result_preserved": True, "identity_from_original_live_optimizer_order": checkpoint_identity,
                           "tensor_observations": []}
    ref = phase_data["reference"]; ref_by_update = {x["update"]: x for x in ref["trace"]}
    observations = {"same_layout_forward": [], "training_reproduction_forward": [], "serial_cross_layout_diagnostic": [], "training_trajectory": [], "tensor_distances": []}
    for phase, data in phase_data.items():
        if phase != "reference":
            require(data["initial"] == ref["initial"] and data["order"] == ref["order"], "Independent initial complete state/order differs")
            for key in ("RNG", "mode"):
                require(data["final"]["training"][key] == ref["final"]["training"][key], "Terminal hard RNG/mode differs")
        if phase in ("cold_resume", "numerical"):
            update = 16 if phase == "cold_resume" else 32
            restored = next((x for x in data["comparisons"]["hard_invariant_comparisons"] if x["kind"] == "restored_%d_full_state" % update), None)
            require(restored is not None and restored["actual"] == read(ref["root"] / ("state_%d.json" % update)), "Just-restored full state not exact")
        for row in data["trace"] if phase in ("from_scratch_replay", "cold_resume") else []:
            expected = ref_by_update[row["update"]]
            for key in ("update", "cursor", "token_lengths"):
                require(row[key] == expected[key], "Actual future discrete trajectory changed")
            require(canonical(row["finite_check"]["optimizer_non_tensor_groups"]) == canonical(expected["finite_check"]["optimizer_non_tensor_groups"]),
                    "Actual AdamW discrete parameter groups changed")
            require(all(row["state"]["training"][key] == expected["state"]["training"][key] for key in ("RNG", "mode")), "Actual future RNG/mode drift")
            observations["training_trajectory"].append({"phase": phase, "update": row["update"], "loss_absolute_difference": abs(row["loss"] - expected["loss"]),
                "loss_symmetric_relative_difference": abs(row["loss"] - expected["loss"]) / max(abs(row["loss"]), abs(expected["loss"]), 1e-12)})
        vector_steps = (16, 32) if phase == "from_scratch_replay" else ((32,) if phase == "cold_resume" else ())
        records = data["comparisons"]["checkpoint_tensor_comparisons"]
        require([x["update"] for x in records] == list(vector_steps), "All planned 16/32 actual checkpoint vector comparisons required")
        for record, update in zip(records, vector_steps):
            measured = _tensor_observation(record, data["root"], data["seen"], ref["root"], common_identity,
                                            bindings[phase]["optimizer_parameter_order"], update)
            bindings[phase]["tensor_observations"].append({key: measured[key] for key in ("update", "receipt", "metrics")})
            observations["tensor_distances"].append({"phase": phase, **measured})
        if phase != "reference":
            check = pilot.compare_scores(ref["scores"], data["scores"])
            audited = data["audit"]["actual_primary_disagreement"]
            audited_categories = [{"query_index": x["query_index"], "reference": x["reference_prediction"],
                                   "actual": x["actual_prediction"]} for x in audited["category_differences"]]
            require(check["queries"] == audited["queries"] == 560
                    and check["category_difference_count"] == audited["category_difference_count"]
                    and check["category_differences"] == audited_categories
                    and check["max_token_logp_absolute_drift"] == audited["max_token_logP_absolute_difference"]
                    and check["max_candidate_logp_absolute_drift"] == audited["max_candidate_logP_absolute_difference"],
                    "Independent failure audit/actual score pair differs")
            expected_pairs = [{"query_index": a["query_index"], "reference_prediction": a["prediction"], "actual_prediction": b["prediction"],
                               "reference_candidate_logps": a["logps"], "actual_candidate_logps": b["logps"],
                               "candidate_logP_actual_minus_reference": {label: b["logps"][label] - a["logps"][label] for label in pilot.CANDIDATES}}
                              for a, b in zip(ref["scores"], data["scores"])]
            require(audited["all_560_paired_candidate_scores"] == expected_pairs, "CPU audit is not the full actual paired score census")
            record_pilot_endpoint_observation(phase, check, observations)
    numeric = phase_data["numerical"]
    for name, filename in (("same_layout_forward", "scores_batch8_repeat.jsonl"), ("serial_cross_layout_diagnostic", "scores_serial.jsonl")):
        pinned_member(numeric["root"], numeric["seen"], filename)
        check = pilot.compare_scores(numeric["scores"], rows(numeric["root"] / filename))
        if name == "same_layout_forward": require(check["category_difference_count"] == 0, "Same-layout repeat candidate flip")
        observations[name].append({"comparison": "same_layout_repeat" if name == "same_layout_forward" else "batch8_vs_serial", **check})
    require(numeric["result"].get("serial_diagnostics_complete") is True
            and numeric["result"].get("serial_layout_disclosed_category_difference_count") == observations["serial_cross_layout_diagnostic"][0]["category_difference_count"],
            "Complete serial sensitivity disclosure missing or changed")
    independent = dossier["result"].get("independent_tensor_observations")
    expected_pairs = [("reference", "reference", 16), ("reference", "reference", 32),
                      ("reference", "from_scratch_replay", 16), ("reference", "from_scratch_replay", 32),
                      ("reference", "cold_resume", 32), ("from_scratch_replay", "cold_resume", 32)]
    require(isinstance(independent, list) and [(x["reference_phase"], x["actual_phase"], x["update"]) for x in independent] == expected_pairs,
            "All independent CPU actual vector recomputations required")
    for record in independent:
        left, right = record["reference_phase"], record["actual_phase"]
        measured = _tensor_observation(record, dossier["root"], dossier["seen"], phase_data[left]["root"], common_identity,
                                      bindings[right]["optimizer_parameter_order"], record["update"], actual_checkpoint_root=phase_data[right]["root"])
        observations["tensor_distances"].append({"phase": "independent_CPU", "reference_phase": left, "actual_phase": right, **measured})
    return {"scientific_identity": common_identity, "observer_worker_sha256": observer_pin["sha256"], "batch8_policy_revision": policy,
            "reproduction_acceptance_revision": admission["reproduction_acceptance_revision"],
            "failure_evidence_audit": admission["pilot_failure_evidence_audit"],
            "evidence_bindings": bindings, "observed_summary": observations}


def verify_pilot(admission, pilot):
    actual = collect_statistical_pilot(admission, pilot)
    tolerance = read(pin_file(admission["score_tolerance_review"]))
    require(tolerance.get("schema") == "gemma-statistical-reproducibility-review-v2" and tolerance.get("review_scope") == "pilot_only"
            and tolerance.get("reviewed") is True and tolerance.get("accepted") is True
            and tolerance.get("core_sha256") == CORE_SHA and tolerance.get("observer_worker_sha256") == actual["observer_worker_sha256"],
            "Independent actual statistical pilot review missing; collection receipt alone cannot dispatch")
    for key in ("scientific_identity", "batch8_policy_revision", "reproduction_acceptance_revision", "failure_evidence_audit", "evidence_bindings", "observed_summary"):
        require(tolerance.get(key) == actual[key], "Independent review not bound to complete actual evidence: " + key)
    require(tolerance.get("category_policy") == {"same_layout_repeat": "exact", "reference_vs_restored_same_checkpoint": "exact",
            "cross_optimization_endpoint": "independent_actual_statistical_review",
            "serial_cross_layout": "diagnostic_only_explicit_user_amendment"}, "Unapproved category gate change")
    categories = tolerance.get("category_assessment", {})
    require(categories.get("scope") == "cross_optimization_endpoint"
            and categories.get("accepted_for_this_complete_pilot_only") is True
            and categories.get("no_automatic_observed_max_rule") is True
            and categories.get("observed_comparisons") == actual["observed_summary"]["training_reproduction_forward"]
            and isinstance(categories.get("rationale"), str) and categories["rationale"].strip(),
            "Cross-optimization category observations require their own actual independent statistical assessment")
    require(all(x["category_difference_count"] == 0 for x in actual["observed_summary"]["same_layout_forward"]),
            "Fixed-checkpoint category mismatch cannot be absorbed by statistical review")
    require(isinstance(tolerance.get("assessment_method"), str) and tolerance["assessment_method"].strip()
            and isinstance(tolerance.get("acceptance_rationale"), str) and tolerance["acceptance_rationale"].strip(),
            "Independent numerical assessment/rationale cannot be an aggregate boolean")
    limits = tolerance["limits"]; actuals = actual["observed_summary"]
    for group in ("same_layout_forward", "training_reproduction_forward"):
        for key, bound in limits[group].items():
            require(key in ("max_token_logp_absolute_drift", "max_token_logp_relative_drift", "max_candidate_logp_absolute_drift", "max_candidate_logp_relative_drift")
                    and type(bound) in (int, float) and math.isfinite(bound) and bound >= 0
                    and all(x[key] <= bound for x in actuals[group]), "Actual score drift exceeds independently reviewed comparison-specific bound")
        require({"max_token_logp_absolute_drift", "max_candidate_logp_absolute_drift"} <= set(limits[group]), "Incomplete hard-layout score limits")
    for key in ("loss_absolute_difference", "loss_symmetric_relative_difference"):
        bound = limits["training_trajectory"][key]
        require(type(bound) in (int, float) and math.isfinite(bound) and bound >= 0
                and all(x[key] <= bound for x in actuals["training_trajectory"]), "Actual training loss drift exceeds independently reviewed bound")
    for entry in actuals["tensor_distances"]:
        for kind in ("LoRA", "AdamW_moments"):
            for key in ("max_absolute_difference", "max_symmetric_relative_difference", "L2_difference", "RMSE_difference"):
                bound = limits["tensor_distances"][kind][key]
                scopes = [entry["distances"][kind]["global"], *entry["distances"][kind]["per_layer"].values()]
                require(type(bound) in (int, float) and math.isfinite(bound) and bound >= 0 and all(x[key] <= bound for x in scopes),
                        "Actual whole/layer tensor distance exceeds independently reviewed bound")
    # Legacy fixed-state consumers must never inherit different-weight training
    # drift or serial sensitivity as their forward tolerance.
    for key in ("max_token_logp_absolute_drift", "max_candidate_logp_absolute_drift"):
        require(tolerance.get(key) == limits["same_layout_forward"][key],
                "Fixed-checkpoint score tolerance incorrectly includes cross-optimization or serial diagnostic drift")
    return tolerance

# Fixed future physical work, including the predeclared full technical replay.
# Recovery is at most one complete-checkpoint resume per fit: at most 79 discarded
# updates, one reload and one additional save. It is a reserve, not scientific n.
WORK_TOTALS = {"training_updates": 10240, "O5_candidate_queries": 80384,
    "O7_natural_outputs": 2292, "O7_old_readouts": 2292, "O7_embedding_probes": 2292,
    "model_loads": 24, "adapter_loads": 22, "checkpoint_writes": 130, "admission_integrity_preflights": 24,
    "endpoint_tensor_audits": 170, "all_nine_integrity_audits": 14, "O7_native_parity_probes": 4,
    "recovery_training_updates": 790, "recovery_model_loads": 10, "recovery_checkpoint_writes": 10}


def expected_work_plan():
    plan = {}
    for purpose, seed, arm in [("scientific", s, a) for s in SEEDS for a in ARMS] + [("technical_replay", SEEDS[0], "M_E00")]:
        suffix = "%s:%s:%s" % (purpose, seed, arm)
        plan["train:" + suffix] = {"training_updates": 1024, "model_loads": 1, "admission_integrity_preflights": 1,
            "checkpoint_writes": 13, "endpoint_tensor_audits": 5 if purpose == "technical_replay" else 1}
        plan["o5:" + suffix] = {"O5_candidate_queries": 18944 if arm == "M_E00" else 768,
            "model_loads": 1, "adapter_loads": 1, "admission_integrity_preflights": 1, "endpoint_tensor_audits": 13 if purpose == "technical_replay" else 11, "all_nine_integrity_audits": 1}
        plan["resume-reserve:" + suffix] = {"recovery_training_updates": 79, "recovery_model_loads": 1,
            "recovery_checkpoint_writes": 1}
    for seed, count in zip(SEEDS, (756, 766, 770)):
        plan["o7:scientific:%s:MIXED_O7" % seed] = {"O7_natural_outputs": count, "O7_old_readouts": count,
            "O7_embedding_probes": count, "model_loads": 1, "adapter_loads": 3, "admission_integrity_preflights": 1,
            "endpoint_tensor_audits": 11, "all_nine_integrity_audits": 1, "O7_native_parity_probes": 1}
    plan["o7_probe:engineering_probe:%s:MIXED_O7" % SEEDS[0]] = {"model_loads": 1, "adapter_loads": 3,
        "admission_integrity_preflights": 1, "all_nine_integrity_audits": 1,
        "endpoint_tensor_audits": 11, "O7_native_parity_probes": 1}
    return plan


def expected_deterministic_parent_overheads():
    guards = {"train": 600, "resume-reserve": 600, "o5": 120, "o7": 120, "o7_probe": 120}
    plan = expected_work_plan()
    total = sum(1200 + guards[key.split(":", 1)[0]] for key in plan)
    return {"schema": "gemma-deterministic-parent-overheads-v1", "startup_handshake_seconds_per_parent": 1200,
        "stop_guard_seconds_by_work_phase": guards, "planned_work_keys": len(plan), "total_reserved_seconds": total}


def parent_work_bound(work_key, units, margin_adjusted_rates):
    require(work_key in expected_work_plan() and units == expected_work_plan()[work_key], "Unknown/incomplete parent work key")
    fixed = expected_deterministic_parent_overheads()
    phase = work_key.split(":", 1)[0]
    return sum(count * margin_adjusted_rates[kind] for kind, count in units.items()) + fixed["startup_handshake_seconds_per_parent"] + fixed["stop_guard_seconds_by_work_phase"][phase] + margin_adjusted_rates.get("__budget_verification_seconds", 0)


def positive_number(value, message):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, message)
    return float(value)


def measurement_rate(item, admission):
    """Read primitive synchronized timing observations and derive the rate."""
    measurement = read(pin_file(item["measurement_receipt"]))
    require(measurement.get("schema") == "gemma-work-measurement-v1"
            and measurement.get("core_sha256") == CORE_SHA
            and measurement.get("model_revision") == REVISION
            and measurement.get("environment_lock_sha256") == admission["environment_lock"]["sha256"]
            and measurement.get("kind") == item["kind"], "Wrong timing measurement identity")
    expected_pilot = {p: admission["pilot_evidence"][p]["receipt"]["sha256"] for p in admission["pilot_evidence"]}
    require(measurement.get("pilot_receipt_sha256_by_phase") == expected_pilot, "Measurement not bound to accepted actual pilot")
    coverage = measurement.get("native_shape_coverage")
    require(isinstance(coverage, dict) and coverage.get("inventory_sha256") == admission["native_work_inventory"]["sha256"],
            "Timing missing frozen full native shape inventory")
    inventory = read(pin_file(admission["native_work_inventory"]))
    require(inventory.get("schema") == "gemma-native-work-inventory-v1" and inventory.get("core_sha256") == CORE_SHA
            and inventory.get("cpu_receipt_sha256") == admission["cpu_receipt"]["sha256"], "Native work inventory not bound to audited inputs")
    require(coverage.get("shape_keys") == inventory["required_measurement_shape_keys"][item["kind"]], "Timing does not cover every required native shape/bucket")
    observations = measurement.get("observations")
    require(isinstance(observations, list) and observations, "No actual timing observations")
    rates = []
    for observation in observations:
        # The referenced own-attempt raw artifact, not a number in an aggregate,
        # supplies the measured interval and completed units.
        receipt, root, seen = verify_attempt(observation["attempt"])
        source = pin_file(observation["raw_timing"])
        require(source.resolve().is_relative_to(root.resolve()) and str(source.relative_to(root)) in seen,
                "Timing primitive outside verified actual attempt")
        primitive = read(source)
        for key in observation.get("json_path", []):
            primitive = primitive[key]
        require(isinstance(primitive, dict) and primitive.get("synchronized") is True
                and primitive.get("kind") == item["kind"], "Timing primitive lacks synchronized work identity")
        seconds = positive_number(primitive.get("wall_seconds"), "Actual timing interval missing/zero")
        units = positive_number(primitive.get("completed_units"), "Actual measured work missing/zero")
        require(primitive.get("shape_key") in coverage["shape_keys"], "Unregistered timing shape")
        require(receipt.get("model_revision", receipt.get("result", {}).get("identity", receipt.get("result", {}).get("science_identity", {})).get("model_revision")) == REVISION,
                "Measurement used a different model")
        rates.append(seconds / units)
    require({read(pin_file(o["raw_timing"]))["shape_key"] if not o.get("json_path") else
             _primitive_shape(o) for o in observations} == set(coverage["shape_keys"]), "Measured shape closure incomplete")
    if item["kind"] in ("training_updates", "recovery_training_updates"):
        floor = measurement.get("training_callback_floor")
        phases = {"reference": 32}
        require(isinstance(floor, dict) and floor.get("schema") == "gemma-reference-training-callback-floor-v2"
                and isinstance(floor.get("pilot_phase_receipts"), dict) and set(floor["pilot_phase_receipts"]) == set(phases)
                and floor.get("missing_failed_phase_training_seconds") == {"from_scratch_replay": None, "cold_resume": None}
                and floor.get("reference_clock_source") == "actual_completed_reference_result.training_seconds"
                and floor.get("all_native_shape_profiles_remain_required") is True,
                "Training rate requires real reference callback/I-O clock plus every measured shape; failed clocks remain NA")
        for phase, updates in phases.items():
            source_pin = floor["pilot_phase_receipts"][phase]
            admitted_binding = admission["pilot_evidence"][phase]
            require(source_pin.get("sha256") == admitted_binding["receipt"]["sha256"],
                    "Training callback floor not the accepted actual pilot phase")
            source_path = pin_file(source_pin)
            actual, _, _ = verify_attempt(admitted_binding, expected_phase=phase)
            require(read(source_path) == actual and actual.get("schema") == "gemma-statistical-pilot-worker-receipt-v1",
                    "Training callback floor is not the complete verified actual pilot receipt")
            result = actual["result"]
            require(result.get("executed_updates") == updates, "Pilot callback-floor physical update inventory changed")
            seconds = positive_number(result.get("training_seconds"), "Actual callback-inclusive training time missing/zero")
            rates.append(seconds / updates)
        missing = floor.get("failed_phase_receipts")
        require(isinstance(missing, dict) and set(missing) == {"from_scratch_replay", "cold_resume"}, "Missing failed clock provenance")
        for phase in missing:
            require(missing[phase] == admission["pilot_evidence"][phase]["receipt"], "Missing training clock attributed to a different original receipt")
            failed = read(pin_file(missing[phase]))
            require(failed.get("passed") is False and failed.get("result") == {}, "Failed result/training clock must remain its actual unavailable original value")
    return max(rates)


def _primitive_shape(observation):
    value = read(pin_file(observation["raw_timing"]))
    for key in observation.get("json_path", []): value = value[key]
    return value["shape_key"]


def budget_verification_call_plan(components, admission):
    """Exactly mirror verify_budget -> measurement_rate full-attempt calls."""
    bindings = {}; counts = Counter()
    for item in components:
        measurement = read(pin_file(item["measurement_receipt"]))
        for observation in measurement["observations"]:
            binding = observation["attempt"]; key = binding["receipt"]["sha256"]
            require(key not in bindings or bindings[key] == binding, "Same receipt assigned different attempt bindings")
            bindings[key] = binding; counts[key] += 1
        if item["kind"] in ("training_updates", "recovery_training_updates"):
            for phase in ("reference",):
                binding = admission["pilot_evidence"][phase]; key = binding["receipt"]["sha256"]
                require(key not in bindings or bindings[key] == binding, "Callback floor binding conflict")
                bindings[key] = binding; counts[key] += 1
    # budget_verification_seconds verifies each timing record's original attempt
    # once too. Those full SHA reads are real allocated-parent work, not free.
    return {key: {"attempt": bindings[key], "full_verification_calls_per_parent": count + 1}
            for key, count in sorted(counts.items())}


def budget_verification_seconds(forecast, admission):
    source = forecast.get("budget_verification_cost")
    require(isinstance(source, dict), "Budget verification's repeated SHA/I/O cost omitted")
    value = read(pin_file(source))
    require(value.get("schema") == "gemma-budget-verification-measurements-v1"
            and value.get("scope") == "CPU_complete_attempt_SHA_verification_only"
            and value.get("environment_lock_sha256") == admission["environment_lock"]["sha256"]
            and value.get("core_sha256") == CORE_SHA and value.get("model_revision") == REVISION
            and value.get("builder_source_sha256") == forecast.get("builder_source_sha256")
            and value.get("formal_helper_sha256") == sha(__file__)
            and value.get("actual_original_CPU_environment") is True,
            "Budget self-verification cost is not actual pinned CPU evidence")
    pin_file(value["builder_source"])
    require(value["builder_source"]["sha256"] == value["builder_source_sha256"], "Budget timing builder source mismatch")
    expected = budget_verification_call_plan(forecast["components"], admission)
    records = value.get("attempt_verifications")
    require(isinstance(records, list) and len(records) == len(expected)
            and {r["attempt"]["receipt"]["sha256"] for r in records} == set(expected), "Budget self-verification actual attempt coverage incomplete")
    total = 0.0
    for record in records:
        key = record["attempt"]["receipt"]["sha256"]
        require(record["attempt"] == expected[key]["attempt"]
                and record.get("full_verification_calls_per_parent") == expected[key]["full_verification_calls_per_parent"],
                "Budget self-verification call count not mechanically closed")
        receipt, root, _ = verify_attempt(record["attempt"])
        manifest_path = root / "artifact_manifest.json"; manifest = read(manifest_path)
        require(record.get("artifact_manifest_sha256") == receipt["artifact_manifest_sha256"]
                and record.get("verified_payload_bytes") == sum(x["bytes"] for x in manifest["files"])
                and record.get("verified_payload_files") == len(manifest["files"])
                and record.get("completed_verification_calls") == 1
                and record.get("timing_semantics") == "one_complete_verify_attempt_including_all_member_SHA_and_parent", "Budget timing payload/operation binding differs")
        seconds = positive_number(record.get("wall_seconds"), "Actual complete budget SHA verification time missing/zero")
        total += seconds * record["full_verification_calls_per_parent"]
    margin = positive_number(value.get("margin_multiplier"), "Budget I/O margin missing")
    require(margin >= 1.30 and math.isclose(value.get("complete_parent_upper_bound_seconds", -1), total * margin, rel_tol=1e-12, abs_tol=1e-9),
            "Budget I/O upper bound not derived from measured intervals/call count/margin")
    return total * margin


def verify_budget(admission, args):
    forecast = read(pin_file(admission["measured_full_projection"]))
    require(forecast.get("schema") == "gemma-measured-full-projection-v3" and forecast.get("core_sha256") == CORE_SHA,
            "Primitive measured full projection v3 required")
    require(forecast.get("work_totals") == WORK_TOTALS, "Full fits/replay/O5/O7/overhead/recovery units omitted")
    require(forecast.get("deterministic_parent_overheads") == expected_deterministic_parent_overheads(),
            "Actual-allocation handshake/worker stop bounds omitted or mislabeled as measured rates")
    require(forecast.get("engineering_output_counts") == {"O7_native_parity_greedy": 8, "O7_formal_new_outputs_from_probe": 0},
            "Four fixed-dev O7 parity pairs must be separate engineering outputs, never formal rows")
    components = forecast.get("components")
    require(isinstance(components, list) and len(components) == len(WORK_TOTALS)
            and {c.get("kind") for c in components} == set(WORK_TOTALS), "Missing/duplicate work component")
    rates = {}
    for item in components:
        require(item.get("total_units") == WORK_TOTALS[item["kind"]], "Work component total changed")
        rate = measurement_rate(item, admission)
        require(math.isclose(positive_number(item.get("upper_seconds_per_unit"), "Nonpositive forecast rate"), rate,
                rel_tol=1e-12, abs_tol=1e-9), "Forecast rate not derived from actual primitive timing")
        margin = positive_number(item.get("margin_multiplier"), "Invalid margin")
        require(margin >= 1.30, "30% remainder margin missing")
        rates[item["kind"]] = rate * margin
    rates["__budget_verification_seconds"] = budget_verification_seconds(forecast, admission)
    # A controller's immutable complete intent inventory closes omitted/duplicate
    # parent and unsubmitted-work paths. Every observation carries raw sacct.
    budget = read(pin_file(admission["parent_budget_admission"]))
    require(budget.get("schema") == "gemma-parent-budget-admission-v3" and budget.get("intent_id") == admission["intent_id"]
            and budget.get("phase") == args.phase and budget.get("seed") == args.seed
            and budget.get("arm") == args.arm and budget.get("purpose") == args.purpose, "Wrong parent reservation")
    require(budget.get("internal_total_cap_seconds") == 360000 and budget.get("buffer_seconds") == 60
            and budget.get("allocated_GPUs") == 1 and budget.get("allocated_CPUs") == 4
            and budget.get("memory_GiB") == 48, "Parent resource/cap contract changed")
    require(budget.get("measured_projection_sha256") == admission["measured_full_projection"]["sha256"], "Budget projection pin mismatch")
    ledger = read(pin_file(budget["controller_intent_inventory"]))
    require(ledger.get("schema") == "gemma-controller-intent-inventory-v1" and ledger.get("scope") == "O5_O7_nine_models"
            and ledger.get("model_revision") == REVISION and ledger.get("work_totals") == WORK_TOTALS,
            "Complete controller physical-work inventory missing")
    intents = ledger.get("intents"); require(isinstance(intents, list) and intents, "Empty controller intent inventory")
    require(len({x["intent_id"] for x in intents}) == len(intents), "Duplicate parent intent")
    current = [x for x in intents if x["intent_id"] == admission["intent_id"]]
    require(len(current) == 1, "Current parent absent from immutable inventory")
    require(all(current[0].get(k) == getattr(args, k) for k in ("phase", "seed", "arm", "purpose")), "Current intent model mismatch")
    actual_job = os.environ.get("SLURM_JOB_ID")
    require(actual_job and str(current[0].get("job_id")) == actual_job, "Current actual Slurm parent not bound to controller intent")
    scheduled = [x for x in intents if x.get("job_id") is not None]
    require(len({str(x["job_id"]) for x in scheduled}) == len(scheduled), "Parent counted twice")
    prior_by_job = {job: pin["sha256"] for job, pin in pilot_prior_parent_pins(admission).items()}
    for prior_job, prior_sha in prior_by_job.items():
        entry = [x for x in scheduled if str(x["job_id"]) == prior_job]
        require(len(entry) == 1 and entry[0]["parent_accounting"]["sha256"] == prior_sha,
                "Prior failed/engineering allocation omitted or different from original pinned parent evidence")
    states = ledger.get("controller_states")
    require(isinstance(states, list) and states, "Pinned original controller states missing")
    state_jobs = set()
    for state_pin in states:
        state = read(pin_file(state_pin))
        require(state.get("schema") in ("gemma-pilot-controller-v1", "gemma-statistical-pilot-controller-v1", "gemma-formal-controller-v1"), "Unknown original controller state")
        entries = state.get("phases", {}).values() if state["schema"] in ("gemma-pilot-controller-v1", "gemma-statistical-pilot-controller-v1") else state.get("intents", [])
        state_jobs.update(str(e["job_id"]) for e in entries if e.get("job_id") is not None)
        controller_prior = state.get("prior_parent_job_ids", [])
        require(isinstance(controller_prior, list) and len(controller_prior) == len(set(controller_prior)), "Invalid controller prior-parent identity list")
        state_jobs.update(str(job) for job in controller_prior)
    require(state_jobs == {str(x["job_id"]) for x in scheduled}, "Intent inventory omits/adds actual controller parents")
    pilot_jobs = {receipt_parent_job_id(read(pin_file(admission["pilot_evidence"][phase]["receipt"])))
                  for phase in admission["pilot_evidence"]}
    require(pilot_jobs | set(prior_by_job) <= state_jobs, "Prior actual pilot/failed allocations omitted from stage spend")
    queue = read(pin_file(ledger["queue_snapshot"]))
    require(queue.get("schema") == "gemma-squeue-snapshot-v1" and isinstance(queue.get("raw_squeue"), str), "Actual queue snapshot missing")
    for line in queue["raw_squeue"].splitlines():
        row = line.split("|")
        require(len(row) >= 4, "Malformed squeue source row")
        if "cmgemma" in row[1] or "cross_model_replication_20261113" in row[3]:
            require(row[0] in state_jobs, "Matching live queue parent omitted from budget")
    observations = {}; settled = reserved = active_actual = 0; active_count = 0
    for item in scheduled:
        observed = parent_observation(item["parent_accounting"], item["job_id"])
        require(item.get("full_limit_seconds") == observed["limit_seconds"], "Controller limit differs from actual sacct")
        observations[item["intent_id"]] = observed
        if observed["terminal"]: settled += observed["actual_observed_GPU_seconds"]
        else:
            require(observed["state"] in ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED"), "Unknown active Slurm state")
            reserved += observed["limit_seconds"]; active_actual += observed["actual_observed_GPU_seconds"]; active_count += 1
    require(1 <= active_count <= 4 and not observations[admission["intent_id"]]["terminal"], "Current parent not active or four-slot gate violated")
    # Completed work must be explicitly reconciled against raw successful/failed
    # attempts. The full physical plan's units are assigned once, never subtracted
    # by an unaudited aggregate claimed-completed number.
    assigned = Counter(); unsubmitted = Counter()
    for item in intents:
        units = item.get("work_units")
        require(isinstance(units, dict) and set(units) <= set(WORK_TOTALS), "Intent work-unit identity missing")
        if item.get("accounting_only") is True:
            require(not units and item.get("job_id") is not None and observations[item["intent_id"]]["terminal"]
                    and item.get("reconciled_attempt") is not None, "Prior engineering allocation must be terminated/raw reconciled")
        else:
            require(units, "Required future formal work cannot be empty")
        for kind, count in units.items():
            require(type(count) is int and count > 0, "Intent zero/noninteger work units")
            assigned[kind] += count
            if item.get("job_id") is None: unsubmitted[kind] += count
        if item.get("job_id") is not None:
            observed = observations[item["intent_id"]]
            if observed["terminal"]:
                require(item.get("reconciled_attempt") is not None, "Terminal parent lacks actual attempt reconciliation")
                attempt = read(pin_file(item["reconciled_attempt"]))
                job = attempt.get("slurm_job_id") or attempt.get("result", {}).get("identity", {}).get("slurm_job_id")
                require(str(job) == str(item["job_id"]) and attempt.get("admission_sha256") == item.get("admission_sha256"), "Terminal reconciliation identity differs")
                if not item.get("accounting_only") and (observed["state"] != "COMPLETED" or attempt.get("passed") is not True):
                    # Lost work remains required, including the preserved failed
                    # physical allocation. A new intent must carry its units.
                    require(item.get("replacement_intent_id") in {x["intent_id"] for x in intents}, "Failed work silently removed from future matrix")
        bound = parent_work_bound(item["work_key"], units, rates) if units else 0
        if item.get("job_id") is not None and not observations[item["intent_id"]]["terminal"]:
            require(item["full_limit_seconds"] >= bound, "Active parent's full time reservation cannot cover its declared complete work")
    # Failed replaced intents consume actual cost but their units are not new
    # scientific work; retain them as explicit physical recovery allocations.
    effective = Counter()
    for item in intents:
        if not item.get("replacement_intent_id"):
            effective.update(item["work_units"])
    require(dict(effective) == WORK_TOTALS, "Full physical-work unit closure differs from required matrix")
    planned = expected_work_plan()
    effective_intents = [x for x in intents if not x.get("replacement_intent_id") and not x.get("accounting_only")]
    require(len(effective_intents) == len(planned) and {x.get("work_key") for x in effective_intents} == set(planned),
            "Nine scientific fits/O5 + fixed full replay + three O7 + per-fit recovery grid incomplete")
    for item in effective_intents:
        require(item["work_units"] == planned[item["work_key"]], "Required model/phase work units changed")
        phase, purpose, seed, arm = item["work_key"].split(":")
        require(item.get("phase") == phase and item.get("purpose") == purpose and item.get("seed") == int(seed)
                and item.get("arm") == arm, "Work key differs from actual declared model/phase")
    require(current[0].get("work_key") == "%s:%s:%s:%s" % (args.phase, args.purpose, args.seed, args.arm),
            "Current actual parent does not own its exact fixed-grid work")
    remaining = sum(parent_work_bound(item["work_key"], item["work_units"], rates)
                    for item in intents if item.get("job_id") is None and item.get("work_units"))
    require(math.isclose(budget.get("settled_GPU_seconds", -1), settled, abs_tol=1e-6)
            and math.isclose(budget.get("active_pending_full_reserved_GPU_seconds", -1), reserved, abs_tol=1e-6)
            and math.isclose(budget.get("remaining_required_matrix_upper_bound_seconds", -1), remaining, abs_tol=1e-6),
            "Budget aggregate differs from raw parents and complete unsubmitted work")
    require(settled + reserved + remaining + 60 <= 360000, "Actual parents plus full reservations plus required matrix exceed cap")
    current_limit = observations[admission["intent_id"]]["limit_seconds"]
    require(current_limit > 600, "Current parent time limit too small")
    return {**budget, "new_parent_full_limit_seconds": current_limit, "active_actual_GPU_seconds": active_actual,
        "recomputed_settled_GPU_seconds": settled, "recomputed_reserved_GPU_seconds": reserved,
        "recomputed_remaining_required_seconds": remaining, "active_parent_count": active_count}

def validate_config(config):
    require(config.get("model_id") == MODEL_ID and config.get("model_revision") == REVISION
            and config.get("seeds") == list(SEEDS) and config.get("arms") == list(ARMS), "Formal model/grid drift")
    require(config.get("training") == {"updates": 1024, "presentations": 4096, "microbatch": 1, "accumulation": 4,
        "learning_rate": 1e-4, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01,
        "scheduler": None, "scaler": None, "max_length": 8192, "packing": False, "truncation": False,
        "checkpoint_every_updates": 80}, "Formal training recipe drift")
    require(config.get("evaluation") == {"candidate_batch_size": 8, "length_bucket": 512,
        "queries_by_arm": {"M_E00": 18944, "M_E10": 768, "M_E01": 768}, "all_nine_training_gate_required": True},
        "Formal O5 recipe drift")


def expected_science_identity(admission, seed, arm, purpose="scientific"):
    require(seed in SEEDS and arm in ARMS and purpose in PURPOSES, "Invalid scientific identity grid")
    return {"model_id": MODEL_ID, "model_revision": REVISION, "seed": seed, "arm": arm,
        "replicate": SEEDS.index(seed) + 1, "purpose": purpose, "code_commit": admission["code_commit"],
        "core_sha256": CORE_SHA, "worker_sha256": sha(__file__), "config_sha256": admission["config"]["sha256"],
        "environment_lock_sha256": admission["environment_lock"]["sha256"], "O5_manifest_sha256": O5_MANIFEST_SHA,
        "training_sha256": admission["inputs"][str(seed)]["training"][arm]["sha256"],
        "queries_sha256": admission["inputs"][str(seed)]["queries"][arm]["sha256"],
        "database_sha256": admission["inputs"][str(seed)]["database"]["sha256"]}


def science_identity(gate, args):
    return expected_science_identity(gate["admission"], args.seed, args.arm, args.purpose)


def verify_snapshot_manifest(snapshot, manifest):
    require(manifest.get("schema") == "gemma_original_snapshot_manifest_v1"
            and manifest.get("model_id") == MODEL_ID and manifest.get("model_revision") == REVISION
            and manifest.get("full_native_vision_and_text_retained") is True
            and manifest.get("native_tensor_count") == 883
            and manifest.get("native_tensor_map_sha256") == "295805f12dbf09efa29d4cdef08387b04170e35e18ef20cf9d5bd0d61b0275c5",
            "Wrong/incomplete official snapshot manifest")
    require(len(manifest.get("files", [])) == 14, "Official snapshot member inventory changed")
    index = read(Path(snapshot) / "model.safetensors.index.json")
    weights = index.get("weight_map")
    require(isinstance(weights, dict) and len(weights) == 883 and len(set(weights.values())) == 2,
            "Native text+vision tensor/shard coverage changed")
    digest = hashlib.sha256(json.dumps(weights, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(digest == manifest["native_tensor_map_sha256"], "Native tensor map not the official frozen complete map")


def validate_admission(args):
    admission = read(pin_file({"path": str(args.admission), "sha256": args.admission_sha}))
    require(admission.get("schema") == "gemma-formal-admission-v1" and admission.get("runtime_ready") is True
            and admission.get("dispatch_enabled") is True, "Formal runtime admission not enabled")
    require(admission.get("model_id") == MODEL_ID and admission.get("model_revision") == REVISION
            and admission.get("phase") == args.phase and admission.get("seed") == args.seed
            and admission.get("arm") == args.arm and admission.get("purpose") == args.purpose
            and admission.get("attempt_id") == args.attempt_id and admission.get("output") == str(args.output), "Admission identity differs from invocation")
    require(admission.get("scope") == "O5_O7_nine_models" and admission.get("intent_id"), "Wrong science scope/intent")
    require(args.purpose != "technical_replay" or (args.seed, args.arm) == (SEEDS[0], "M_E00"), "Technical replay is fixed first E00")
    for item in admission["authorization_pins"]:
        pin_file(item)
    require(admission["authorization_pins"], "User scope authorizations missing")
    checked = {str(pin_file(pin).resolve()): pin["sha256"] for pin in admission["source_pins"]}
    own = Path(__file__).resolve()
    for name in (own.name, "gemma_runtime_core.py", "gemma_pilot_worker.py", "compatibility_cpu_gemma.py", "compatibility_cpu.py", "gemma_formal_tensor_compare.py", "gemma_repro_tensor_compare.py"):
        require(str(own.with_name(name)) in checked, "Formal executable source pin missing: " + name)
    require(checked[str(own.with_name("gemma_runtime_core.py"))] == CORE_SHA
            and checked[str(own.with_name("gemma_formal_tensor_compare.py"))] == FORMAL_TENSOR_COMPARE_SHA
            and checked[str(own.with_name("gemma_repro_tensor_compare.py"))] == TENSOR_COMPARE_SHA, "Formal core/comparators differ from reviewed frozen sources")
    release = read(pin_file(admission["source_release"]))
    require(release.get("source_clean") is True and release.get("code_commit") == admission["code_commit"]
            and re.fullmatch(r"[0-9a-f]{40}", admission["code_commit"]), "Clean release identity missing")
    checkout = Path(admission["source_checkout"])
    require(checkout.is_absolute() and checkout.is_dir(), "Source checkout required")
    require(own.is_relative_to(checkout.resolve()), "Running worker is outside the admitted checkout")
    for checked_path in checked:
        require(Path(checked_path).is_relative_to(checkout.resolve()), "Executable source pin outside current clean checkout")
        name=Path(checked_path).name
        relative = str(Path(checked_path).relative_to(checkout.resolve()))
        require(subprocess.run(["git", "ls-files", "--error-unmatch", "--", relative], cwd=checkout,
                capture_output=True).returncode == 0, "Executable source is not tracked in clean release: " + name)
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip() == admission["code_commit"]
            and not subprocess.check_output(["git", "status", "--porcelain"], cwd=checkout, text=True).strip(), "Actual execution checkout dirty/drifted")
    config = read(pin_file(admission["config"])); validate_config(config)
    pilot = module_from_pin("formal_pinned_pilot_helpers", own.with_name("gemma_pilot_worker.py"))
    cpu = pilot.verify_cpu_gate(admission)
    tolerance = verify_pilot(admission, pilot)
    budget = verify_budget(admission, args)
    environment = read(pin_file(admission["environment_lock"]))
    require(environment["python_version"] == platform.python_version(), "Python version drift")
    for name in ("torch", "transformers", "tokenizers", "peft", "bitsandbytes", "accelerate", "huggingface-hub"):
        require(importlib.metadata.version(name) == environment["packages"][name], "Runtime package drift: " + name)
    manifest_path = pin_file(admission["O5_manifest"])
    require(admission["O5_manifest"]["sha256"] == O5_MANIFEST_SHA, "Original O5 manifest changed")
    original = {item["path"]: item for item in read(manifest_path)["files"]}
    require(set(admission["inputs"]) == {str(x) for x in SEEDS}, "All-three formal input identities required")
    for seed in SEEDS:
        source = admission["inputs"][str(seed)]; prefix = "formal/r%02d/" % (SEEDS.index(seed) + 1)
        require(set(source["training"]) == set(ARMS) and set(source["queries"]) == set(ARMS), "All-arm input pins required")
        for arm in ARMS:
            for kind, suffix in (("training", "-train.jsonl"), ("queries", "-queries.jsonl")):
                require(source[kind][arm]["sha256"] == original[prefix + arm + suffix]["sha256"], "Nonoriginal cross-model input pin")
        require(source["database"]["sha256"] == original[prefix + "database.json"]["sha256"], "Nonoriginal seed database")
    old_pilot_admission = read(pin_file(admission["pilot_admission"]))
    for name, original_name in (("training", "development/M_E00-train.jsonl"), ("queries", "development/M_E00-queries.jsonl"),
                                 ("database", "development/database.json")):
        require(old_pilot_admission["inputs"][name]["sha256"] == original[original_name]["sha256"], "Pilot used different development data")
    selected = admission["inputs"][str(args.seed)]; replicate = "formal/r%02d" % (SEEDS.index(args.seed) + 1)
    specs = {"training": (selected["training"][args.arm], replicate + "/" + args.arm + "-train.jsonl"),
        "queries": (selected["queries"][args.arm], replicate + "/" + args.arm + "-queries.jsonl"),
        "database": (selected["database"], replicate + "/database.json")}
    paths = {}
    for name, (pin, original_name) in specs.items():
        paths[name] = pin_file(pin)
        require(pin["sha256"] == original[original_name]["sha256"], "Selected source is not original frozen data: " + name)
    training, queries, database = rows(paths["training"]), rows(paths["queries"]), read(paths["database"])
    require(len(training) == 4096 and len(queries) == config["evaluation"]["queries_by_arm"][args.arm], "Formal row inventory incomplete")
    require(Counter(row["answer"] for row in training) == {"TRUE": 2048, "FALSE": 2048}, "Formal label balance changed")
    counts = Counter((row["target_index"], row["task"]) for row in training)
    require(len(counts) == 256 and set(counts.values()) == {16}
            and len({(r["target_index"], r["task"], r["repeat"]) for r in training}) == 4096, "Per-fact 16 exposures or order slots changed")
    require(isinstance(database.get("streams"), dict)
            and os.environ.get("PYTHONHASHSEED") == str(database["streams"]["python"])
            and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Original startup RNG flags missing")
    require(len({q["query_id"] for q in queries}) == len(queries), "Duplicate query IDs")
    snapshot = Path(admission["model_snapshot"]["path"])
    require(admission["model_snapshot"]["manifest"]["sha256"] == "49764c861419851e82bf6736dc7261ce42e2624a59a4c71f445356beb3482785", "Official complete snapshot manifest pin changed")
    model_manifest = read(pin_file(admission["model_snapshot"]["manifest"]))
    pilot.verify_members(snapshot, model_manifest, pilot.REQUIRED_MODEL_FILES)
    verify_snapshot_manifest(snapshot, model_manifest)
    return {"admission": admission, "config": config, "pilot": pilot, "cpu_receipt": cpu,
        "tolerance": tolerance, "budget": budget, "environment": environment,
        "snapshot": snapshot, "training": training, "queries": queries, "database": database}


def checkpoint_members(endpoint, identity):
    checkpoint = Path(endpoint["path"])
    manifest_path = pin_file({"path": str(checkpoint / "manifest.json"), "sha256": endpoint["manifest_sha256"]})
    manifest = read(manifest_path)
    require(manifest.get("schema") == "Gemma_complete_LoRA_checkpoint_v1" and manifest.get("identity") == identity
            and manifest.get("base_model_id") == MODEL_ID and manifest.get("base_model_revision") == REVISION
            and manifest.get("update") == 1024 and manifest.get("cursor") == 4096, "Incomplete endpoint checkpoint identity/cursor")
    seen = members(checkpoint, manifest)
    require({"state.pt", "adapter/adapter_model.safetensors", "adapter/adapter_config.json"} <= seen,
            "Checkpoint SHA manifest omits mandatory tensors/state")
    return checkpoint, manifest


def tensor_record(tensor):
    import torch
    require(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu", "Tensor audit must inspect CPU copies")
    tensor = tensor.detach().contiguous()
    bad = int((~torch.isfinite(tensor)).sum().item())
    raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
    return {"dtype": str(tensor.dtype), "shape": list(tensor.shape), "numel": tensor.numel(),
        "nonfinite_count": bad, "sha256": hashlib.sha256(raw).hexdigest()}


def tensor_inventory(adapter, optimizer_state):
    import torch
    require(isinstance(adapter, dict) and len(adapter) == 112, "Endpoint must contain all 112 LoRA tensors")
    output = {}
    for key, tensor in sorted(adapter.items()):
        require("lora_A" in key or "lora_B" in key, "Non-LoRA tensor in endpoint adapter")
        require(isinstance(tensor, torch.Tensor) and tensor.ndim == 2 and 8 in tensor.shape, "Unexpected endpoint LoRA shape")
        output["adapter/" + key] = tensor_record(tensor.detach().cpu())
    require(isinstance(optimizer_state, dict) and len(optimizer_state.get("state", {})) == 112,
            "Endpoint AdamW does not cover all trainable tensors")
    groups = optimizer_state.get("param_groups")
    require(isinstance(groups, list) and len(groups) == 1 and len(groups[0].get("params", [])) == 112
            and set(groups[0]["params"]) == set(optimizer_state["state"]), "AdamW parameter/state membership differs")
    for index, values in sorted(optimizer_state["state"].items(), key=lambda item: str(item[0])):
        require(set(values) == {"step", "exp_avg", "exp_avg_sq"}, "Endpoint AdamW state schema changed")
        require(float(values["step"]) == 1024, "Endpoint AdamW step not 1024")
        for key, tensor in sorted(values.items()):
            output["optimizer/%s/%s" % (index, key)] = tensor_record(tensor.detach().cpu())
    require(all(record["nonfinite_count"] == 0 for record in output.values()), "Nonfinite endpoint LoRA/AdamW tensors")
    return output


def stored_tensor_inventory(endpoint, identity):
    # All mandatory members and their bytes are verified BEFORE deserialization.
    checkpoint, manifest = checkpoint_members(endpoint, identity)
    import torch
    from safetensors.torch import load_file
    cuda_before = torch.cuda.is_initialized(); rng_before = torch.get_rng_state().clone()
    state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=False)
    require(state.get("identity") == identity and state.get("update") == 1024 and state.get("cursor") == 4096
            and state.get("scheduler") is None and state.get("scaler") is None
            and state.get("training_state_hashes") == manifest["training_state_hashes"], "Stored training state identity incomplete")
    adapter = load_file(str(checkpoint / "adapter/adapter_model.safetensors"), device="cpu")
    inventory = tensor_inventory(adapter, state["optimizer"])
    require(torch.cuda.is_initialized() == cuda_before and torch.equal(torch.get_rng_state(), rng_before),
            "CPU endpoint inspection initialized CUDA or advanced RNG")
    return {"schema": "gemma-endpoint-tensor-finiteness-v1", "science_identity": identity,
        "checkpoint_manifest_sha256": endpoint["manifest_sha256"],
        "checkpoint_members": {x["path"]: x["sha256"] for x in manifest["files"]},
        "tensors": inventory, "tensor_count": len(inventory),
        "nonfinite_count": sum(x["nonfinite_count"] for x in inventory.values()), "passed": True,
        "core_sha256": CORE_SHA, "worker_sha256": sha(__file__)}


def validate_training_terminal(binding, expected_seed, expected_arm, purpose="scientific", *, admission):
    receipt, root, seen = verify_attempt(binding, expected_phase="train", expected_purpose=purpose)
    require(receipt.get("schema") == "gemma-formal-worker-receipt-v1", "Wrong training worker receipt schema")
    result = receipt["result"]; identity = result["science_identity"]
    require(identity == expected_science_identity(admission, expected_seed, expected_arm, purpose),
            "Terminal code/config/environment/model/original input/seed pins differ from current release")
    require(result.get("logical_total_updates") == 1024 and result.get("logical_presentations") == 4096
            and result.get("trajectory_rows") == 1024 and result.get("frozen_base_unchanged") is True,
            "Underlying formal training terminal incomplete")
    trajectory = []; parts = result.get("trajectory_parts")
    require(isinstance(parts, list) and 1 <= len(parts) <= 2, "Unexpected trajectory part count")
    if len(parts) == 2:
        require(result.get("resume_count") == 1 and result.get("resume_audit") is not None, "External prefix lacks once-resume provenance")
        resume = read(pin_file(result["resume_audit"]))
        require(resume.get("schema") == "gemma-once-resume-admission-v1" and resume.get("resume_count") == 1
                and resume.get("same_science_identity") == identity, "External prefix resume crossed scientific identity")
        original_intent = read(pin_file(resume["original_intent"]))
        original_parent = parent_observation(resume["original_parent_accounting"], original_intent["slurm_job_id"])
        require(original_parent["state"] in ("PREEMPTED", "TIMEOUT", "NODE_FAIL")
                and original_intent.get("resume_count") == 0
                and all(original_intent.get(k) == identity[k] for k in ("seed", "arm", "purpose")), "Original retained prefix is not allowed interruption")
        require({k: parts[0][k] for k in ("path", "sha256")} == resume["original_trajectory"]
                and read(pin_file(resume["original_science_identity"])) == identity, "Retained prefix input/source pin differs")
        old_manifest = read(pin_file(resume["checkpoint_manifest"]))
        require(old_manifest.get("identity") == identity and old_manifest.get("cursor") == 4 * old_manifest["update"]
                and parts[0]["through_update_inclusive"] == old_manifest["update"], "Retained raw prefix not exact complete checkpoint boundary")
    else:
        require(result.get("resume_count", 0) == 0 and result.get("resume_audit") is None, "Resume metadata without retained prefix")
    for part in parts:
        source = pin_file(part); upper = part.get("through_update_inclusive")
        require(type(upper) is int and 0 < upper <= 1024, "Trajectory part boundary invalid")
        require(source.resolve().is_relative_to(root.resolve()) or (len(parts) == 2 and part is parts[0]),
                "Only explicit retained original prefix may be outside current attempt")
        raw = rows(source)
        require(raw and all(type(r.get("update")) is int and 1 <= r["update"] <= 1024 for r in raw), "Malformed raw trajectory")
        trajectory.extend(r for r in raw if r["update"] <= upper)
    require([r["update"] for r in trajectory] == list(range(1, 1025)), "Raw logical updates not unique complete ordered 1..1024")
    require(all(r.get("cursor") == 4 * r["update"] and type(r.get("loss")) in (int, float)
            and math.isfinite(r["loss"]) and isinstance(r.get("state"), dict) for r in trajectory), "Raw trajectory cursor/loss/state invalid")
    endpoint = result["endpoint_checkpoint"]
    require(Path(endpoint["path"]).resolve().is_relative_to(root.resolve()), "Endpoint outside own training attempt")
    require("endpoint_tensor_finiteness.json" in seen, "Actual stored endpoint finite evidence missing")
    evidence_pin = result.get("endpoint_tensor_finiteness")
    evidence_path = pin_file(evidence_pin)
    require(evidence_path.resolve() == (root / "endpoint_tensor_finiteness.json").resolve(), "Endpoint finite evidence not own bound artifact")
    # This deliberately re-reads actual CPU tensor payloads, rather than trusting
    # a 'finite' bool or parameter hash in any aggregate receipt.
    recomputed = stored_tensor_inventory(endpoint, identity)
    require(read(evidence_path) == recomputed, "Recomputed endpoint tensor finite/hash inventory differs")
    require(result.get("terminal_state") == read(Path(endpoint["path"]) / "manifest.json")["training_state_hashes"]
            and trajectory[-1]["state"] == result["terminal_state"], "Final trajectory/checkpoint state identity differs")
    return receipt, root, result


def verify_all_nine(gate):
    admission = gate["admission"]
    closure = read(pin_file(admission["all_nine_training_integrity"]))
    require(closure.get("schema") == "gemma-all-nine-training-integrity-v1" and closure.get("passed") is True,
            "Unified all-nine training audit missing")
    entries = closure.get("models", [])
    require(len(entries) == 9 and {(e["seed"], e["arm"]) for e in entries} == {(s, a) for s in SEEDS for a in ARMS},
            "All-nine training audit grid not complete")
    initial = {}
    for entry in entries:
        _, _, result = validate_training_terminal(entry["binding"], entry["seed"], entry["arm"], admission=admission)
        initial.setdefault(entry["seed"], set()).add(result["initial_adapter_sha256"])
    require(all(len(values) == 1 for values in initial.values()), "Paired same-seed adapter initialization differed")


def full_technical_bindings(admission):
    """Original training admission supplies the common five pins for both runs."""
    training = read(pin_file(admission.get("formal_training_admission", admission.get("training_admission", admission.get("self_training_admission", {}))))) if any(k in admission for k in ("formal_training_admission", "training_admission", "self_training_admission")) else admission
    return training, admission["scientific_reference"], admission["technical_training_reference"]


def collect_full_technical_training(admission):
    validate_reproduction_revision(admission)
    training, science_binding, technical_binding = full_technical_bindings(admission)
    science_receipt, science_root, science = validate_training_terminal(science_binding, SEEDS[0], "M_E00", admission=training)
    technical_receipt, technical_root, technical = validate_training_terminal(technical_binding, SEEDS[0], "M_E00", "technical_replay", admission=training)
    require({**science["science_identity"], "purpose":"technical_replay"} == technical["science_identity"], "Full technical replay changed common scientific pins")
    require(science["initial_training_state"] == technical["initial_training_state"]
            and science["initial_full_model_sha256"] == technical["initial_full_model_sha256"], "Full technical replay initial complete state mismatch")
    def trace(result):
        output = {}
        for source in result["trajectory_parts"]:
            for row in rows(pin_file(source)):
                if row["update"] <= source.get("through_update_inclusive", 1024):
                    require(row["update"] not in output, "Full technical raw trajectory duplicate")
                    output[row["update"]] = row
        require(set(output) == set(range(1,1025)), "Full technical raw trajectory incomplete")
        return output
    left, right = trace(science), trace(technical); observations = []
    raw_comparisons = []
    for part in technical["technical_comparison_parts"]:
        raw_comparisons += [x for x in rows(pin_file(part)) if x["update"] <= part.get("through_update_inclusive",1024)]
    require([x["update"] for x in raw_comparisons] == list(range(1,1025)), "All1024 future observations required, not selected checkpoints")
    for index in range(1,1025):
        a,b=left[index],right[index]
        require(all(canonical(a[key]) == canonical(b[key]) for key in ("update","cursor","token_lengths"))
                and all(a["state"][key] == b["state"][key] for key in ("RNG","mode")), "Full1024 technical discrete/RNG/mode drift")
        for row in (a,b):
            finite=row["finite_check"]
            require(finite.get("finite") is True and finite.get("actual_tensors")==448 and finite.get("optimizer_step")==index,
                    "Full1024 technical actual finite/optimizer-step coverage missing")
        require(canonical(a["finite_check"]["optimizer_non_tensor_groups"]) == canonical(b["finite_check"]["optimizer_non_tensor_groups"]), "Full1024 optimizer groups differ")
        observed={"update":index,"loss_absolute_difference":abs(a["loss"]-b["loss"]),
                  "loss_symmetric_relative_difference":abs(a["loss"]-b["loss"])/max(abs(a["loss"]),abs(b["loss"]),1e-12)}
        item=raw_comparisons[index-1]
        require(item.get("hard_discrete_RNG_mode_finite_exact") is True
                and all(item[key] == observed[key] for key in observed)
                and item["reference_training_hashes"] == a["state"] and item["actual_training_hashes"] == b["state"], "Full1024 observation not the actual raw pair")
        observations.append(observed)
    vector=technical["full_technical_tensor_observation"]
    vr=read(pin_file(vector["receipt"])); vm=read(pin_file(vector["metrics"]))
    require(vector.get("status")=="OBSERVATION_COMPLETE" and vr.get("status")=="OBSERVATION_COMPLETE"
            and vr.get("actual_tensor_count")==448 and vr.get("strict_invariants_equal") is True
            and vr.get("CPU_RNG_changed") is False and vr.get("CUDA_initialization_changed") is False
            and vr.get("tolerance_applied") is False,
            "Actual full1024 endpoint vector observation missing")
    source_pins = [p for p in training["source_pins"] if Path(p["path"]).name == "gemma_formal_tensor_compare.py"]
    require(len(source_pins)==1 and source_pins[0]["sha256"]==FORMAL_TENSOR_COMPARE_SHA and vr.get("source_sha256")==source_pins[0]["sha256"], "Full1024 actual comparator source changed")
    pin_file(source_pins[0])
    require(vm.get("reference_science_identity")==science["science_identity"] and vm.get("actual_science_identity")==technical["science_identity"]
            and vm.get("update")==1024 and vm.get("cursor")==4096 and vm.get("total_tensors")==448
            and vm.get("relative_denominator_floor")==1e-12, "Full1024 vector identities/scope/definition mismatch")
    for result, side in ((science,"reference_checkpoint"),(technical,"actual_checkpoint")):
        require(vm[side]["manifest_sha256"]==result["endpoint_checkpoint"]["manifest_sha256"]
                and vm[side]["path"]==result["endpoint_checkpoint"]["path"], "Full1024 vector checkpoint binding mismatch")
    return {"reference_science_identity":science["science_identity"],"actual_science_identity":technical["science_identity"],
        "reproduction_acceptance_revision":admission["reproduction_acceptance_revision"],
        "evidence_bindings":{"scientific_reference":science_binding,"technical_training_reference":technical_binding,
            "technical_comparisons":technical["technical_comparison_parts"],
            "tensor_observation":vector,"reference_optimizer_order":science["optimizer_parameter_order"],"actual_optimizer_order":technical["optimizer_parameter_order"]},
        "observed_summary":{"training_trajectory":observations,"tensor_global":vm["global"],"tensor_per_layer":vm["per_layer"]}}


def verify_full_technical_training_review(admission):
    actual=collect_full_technical_training(admission);review=read(pin_file(admission["full_technical_training_review"]))
    require(review.get("schema")=="gemma-full-technical-training-review-v1" and review.get("review_scope")=="full1024_training_only"
            and review.get("reviewed") is True and review.get("accepted") is True and review.get("core_sha256")==CORE_SHA,
            "Full1024 independent review missing; pilot32 review cannot substitute")
    for key in actual:require(review.get(key)==actual[key],"Full1024 review not bound to entire actual evidence: "+key)
    require(isinstance(review.get("assessment_method"),str) and review["assessment_method"].strip()
            and isinstance(review.get("acceptance_rationale"),str) and review["acceptance_rationale"].strip(), "Full1024 review method/rationale missing")
    limits=review["limits"]
    for key in ("loss_absolute_difference","loss_symmetric_relative_difference"):
        bound=limits["training_trajectory"][key]
        require(type(bound) in (int,float) and math.isfinite(bound) and bound>=0
                and all(x[key]<=bound for x in actual["observed_summary"]["training_trajectory"]), "Full1024 loss exceeds independent reviewed bound")
    for kind in ("LoRA","AdamW_moments"):
        scopes=[actual["observed_summary"]["tensor_global"][kind],*[x[kind] for x in actual["observed_summary"]["tensor_per_layer"].values()]]
        for key in ("max_absolute_difference","max_symmetric_relative_difference","L2_difference","RMSE_difference"):
            bound=limits["tensor_distances"][kind][key]
            require(type(bound) in (int,float) and math.isfinite(bound) and bound>=0 and all(x[key]<=bound for x in scopes), "Full1024 vector distance exceeds independent reviewed bound")
    return review


def unique_indexed_rows(values, count, *, field="query_index", label="raw"):
    require(len(values)==count, label+" row census incomplete")
    result={}
    for row in values:
        index=row.get(field)
        require(type(index) is int and 0<=index<count and index not in result, label+" duplicate/out-of-range row identity")
        result[index]=row
    require(set(result)==set(range(count)), label+" identity census incomplete")
    return result


def collect_full_technical_O5(admission):
    validate_reproduction_revision(admission)
    left_binding=admission["scientific_O5_reference"];right_binding=admission["technical_O5_reference"]
    left_receipt,left_root,left_seen=verify_attempt(left_binding,expected_phase="o5",expected_purpose="scientific")
    right_receipt,right_root,right_seen=verify_attempt(right_binding,expected_phase="o5",expected_purpose="technical_replay")
    a,b=left_receipt["result"],right_receipt["result"]
    require(a["science_identity"]["seed"]==SEEDS[0] and a["science_identity"]["arm"]=="M_E00"
            and {**a["science_identity"],"purpose":"technical_replay"}==b["science_identity"],"Wrong/mixed fulltechnical O5 scientific pins")
    require(a.get("scoring_queries")==b.get("scoring_queries")==18944 and b.get("technical_replay_queries")==18944,
            "Fulltechnical O5 census incomplete")
    for root,seen in ((left_root,left_seen),(right_root,right_seen)):pinned_member(root,seen,"predictions.jsonl")
    left,right=rows(left_root / "predictions.jsonl"),rows(right_root / "predictions.jsonl")
    left=unique_indexed_rows(left,18944,label="Fulltechnical O5 reference")
    right=unique_indexed_rows(right,18944,label="Fulltechnical O5 actual")
    maxima={key:0.0 for key in ("max_token_logp_absolute_drift","max_candidate_logp_absolute_drift")}
    comparisons=rows(right_root / "technical_O5_comparisons.jsonl")
    comparisons=unique_indexed_rows(comparisons,18944,label="Fulltechnical O5 comparisons")
    category_differences = []
    for index in range(18944):
        a,b=left[index],right[index]
        require(a["query_index"]==b["query_index"]==index and all(a[k]==b[k] for k in ("query_id","source_query","candidate_tokens")),
                "Fulltechnical O5 input/order/span hard mismatch")
        class_equal = a["prediction"] == b["prediction"]
        if not class_equal:
            category_differences.append({"query_index":index,"reference":a["prediction"],"actual":b["prediction"]})
        token=max(abs(x-y) for label in ("TRUE","FALSE","UNKNOWN") for x,y in zip(a["token_logps"][label],b["token_logps"][label]))
        candidate=max(abs(a["logps"][label]-b["logps"][label]) for label in ("TRUE","FALSE","UNKNOWN"))
        for label in ("TRUE","FALSE","UNKNOWN"):
            require(len(a["token_logps"][label])==len(b["token_logps"][label])>0
                    and all(math.isfinite(x) for x in [*a["token_logps"][label],*b["token_logps"][label],a["logps"][label],b["logps"][label]]),"Fulltechnical O5 nonfinite/span mismatch")
        for value in (a,b):
            labels = ("TRUE", "FALSE", "UNKNOWN")
            require(value["prediction"] == max(labels, key=lambda label: value["logps"][label]), "Fulltechnical O5 stored label disagrees with original candidate/tie decision")
        item=comparisons[index];require(item.get("category_exact_equal") is class_equal
                and item.get("comparison_object")=="different_optimized_endpoints"
                and item.get("statistical_acceptance") is False and item["max_token_logp_absolute_drift"]==token
                and item["max_candidate_logp_absolute_drift"]==candidate,"Fulltechnical O5 drift not derived from whole raw pair")
        maxima["max_token_logp_absolute_drift"]=max(maxima["max_token_logp_absolute_drift"],token)
        maxima["max_candidate_logp_absolute_drift"]=max(maxima["max_candidate_logp_absolute_drift"],candidate)
    return {"reference_science_identity":left_receipt["result"]["science_identity"],"actual_science_identity":right_receipt["result"]["science_identity"],
            "reproduction_acceptance_revision":admission["reproduction_acceptance_revision"],
            "evidence_bindings":{"scientific_O5_reference":left_binding,"technical_O5_reference":right_binding,
                "comparisons":{"path":str(right_root / "technical_O5_comparisons.jsonl"),"sha256":sha(right_root / "technical_O5_comparisons.jsonl")}},
            "observed_summary":{"queries":18944,"candidate_sequences":56832,"category_difference_count":len(category_differences),
                "category_differences":category_differences,**maxima}}


def verify_full_technical_O5_review(admission):
    actual=collect_full_technical_O5(admission);review=read(pin_file(admission["full_technical_O5_review"]))
    require(review.get("schema")=="gemma-full-technical-O5-review-v2" and review.get("review_scope")=="full18944_O5_only"
            and review.get("reviewed") is True and review.get("accepted") is True and review.get("core_sha256")==CORE_SHA,
            "Fulltechnical O5 independent review missing; pilot32 limits cannot substitute")
    for key in actual:require(review.get(key)==actual[key],"Fulltechnical O5 review not bound to actual complete evidence: "+key)
    category = review.get("category_assessment", {})
    require(review.get("category_policy")=="cross_optimization_endpoint_independent_actual_statistical_review"
            and review.get("pilot32_limits_reused") is False
            and category.get("accepted_for_this_complete_full18944_only") is True
            and category.get("no_automatic_observed_max_rule") is True
            and category.get("observed_summary")==actual["observed_summary"]
            and isinstance(category.get("rationale"),str) and category["rationale"].strip()
            and isinstance(review.get("acceptance_rationale"),str) and review["acceptance_rationale"].strip(),
            "Fulltechnical O5 complete actual categorical/statistical review missing; dev32 cannot substitute")
    for key in ("max_token_logp_absolute_drift","max_candidate_logp_absolute_drift"):
        bound=review["limits"][key]
        require(type(bound) in (int,float) and math.isfinite(bound) and bound>=0 and actual["observed_summary"][key]<=bound,
                "Fulltechnical O5 continuous drift exceeds independent bound")
    return review


def stop_checkpoint(core, output, model, optimizer, identity, update):
    destination = output / ("checkpoint_stop_%d" % update)
    if not destination.exists():
        core.checkpoint_save(destination, model, optimizer, identity, update, 4 * update)
    return destination


def optimizer_parameter_order(model,optimizer,science_identity):
    named={id(p):(name,p) for name,p in model.named_parameters() if p.requires_grad}
    state=optimizer.state_dict();groups=state.get('param_groups',[])
    require(len(groups)==len(optimizer.param_groups)==1 and len(named)==112,'Original AdamW/trainable membership changed')
    result=[];seen=set()
    for actual,serialized in zip(optimizer.param_groups,groups):
        require(len(actual['params'])==len(serialized['params']),'Optimizer live/state membership mismatch')
        for parameter,parameter_id in zip(actual['params'],serialized['params']):
            require(id(parameter) in named and type(parameter_id) is int and parameter_id not in seen,'Unknown/duplicate optimizer parameter')
            seen.add(parameter_id);name,tensor=named[id(parameter)]
            result.append({'parameter_id':parameter_id,'name':name,'shape':list(tensor.shape),'dtype':str(tensor.dtype)})
    require(len(result)==112 and len({x['name'] for x in result})==112,'Incomplete optimizer name mapping')
    return {'schema':'gemma-trainable-parameter-order-v1','science_identity':science_identity,
      'parameter_names':[name for name,p in model.named_parameters() if p.requires_grad],
      'optimizer_parameter_order':result,'derived_from_live_param_groups_and_state_dict_ID_zip':True}

def finite_training_state(model,optimizer,update):
    import torch
    parameters=[p for p in model.parameters() if p.requires_grad]
    require(len(parameters)==112 and all(bool(torch.isfinite(p).all()) for p in parameters),'Nonfinite/missing live LoRA')
    state=optimizer.state_dict();require(len(state['state'])==112,'Incomplete AdamW state')
    tensor_count=112
    for values in state['state'].values():
        require(set(values)=={'step','exp_avg','exp_avg_sq'} and float(values['step'])==update,'AdamW counter/schema changed')
        require(all(bool(torch.isfinite(x).all()) for x in values.values()),'Nonfinite AdamW tensor')
        tensor_count+=len(values)
    require(tensor_count==448,'Wrong actual finite tensor count')
    return {'finite':True,'actual_tensors':448,'LoRA_tensors':112,'AdamW_states':112,'optimizer_step':update,'optimizer_non_tensor_groups':state['param_groups']}


def run_training(args, gate, core, model, optimizer, encoder, identity, output, stopped):
    encoded = core.encode_training(gate["training"], encoder)
    initial = core.hash_training_state(model, optimizer)
    base_before = core.frozen_base_hash(model)
    write(output / "initial_state.json", initial)
    initial_full_model = core.full_model_hash(model)
    order = optimizer_parameter_order(model, optimizer, identity)
    write(output / "optimizer_parameter_order.json", order)
    order_pin = {"path":str(output / "optimizer_parameter_order.json"),"sha256":sha(output / "optimizer_parameter_order.json")}
    start = 0; prefixes = []; prefix_rows = []; resume_count = 0; resume_audit = None; comparison_prefixes = []
    if args.resume_from is not None:
        require(args.resume_receipt is not None and args.resume_receipt_sha is not None, "Explicit once-only resume admission required")
        resume = read(pin_file({"path": str(args.resume_receipt), "sha256": args.resume_receipt_sha}))
        require(resume.get("schema") == "gemma-once-resume-admission-v1" and resume.get("resume_count") == 1
                and resume.get("same_science_identity") == identity and resume.get("checkpoint") == str(args.resume_from),
                "Resume source/identity/count drift")
        parent = parent_observation(resume["original_parent_accounting"])
        require(parent.get("state") in ("PREEMPTED", "TIMEOUT", "NODE_FAIL"),
                "Only complete-checkpoint scheduler/hardware interruption may resume")
        checkpoint_pin = pin_file(resume["checkpoint_manifest"])
        require(checkpoint_pin.resolve() == (args.resume_from / "manifest.json").resolve(), "Resume checkpoint manifest pin mismatch")
        source_intent = read(pin_file(resume["original_intent"]))
        require(source_intent["seed"] == args.seed and source_intent["arm"] == args.arm
                and source_intent["purpose"] == args.purpose and source_intent["phase"] == "train"
                and source_intent.get("resume_count") == 0 and str(parent["job_id"]) == str(source_intent["slurm_job_id"]),
                "Resume crossed logical purpose/model or was already resumed")
        require(read(pin_file(resume["original_science_identity"])) == identity, "Original interrupted attempt used different five pins")
        require(args.resume_from.resolve().is_relative_to(Path(resume["original_intent"]["path"]).parent.resolve()),
                "Resume checkpoint is outside the original interrupted attempt")
        prefix = rows(pin_file(resume["original_trajectory"]))
        state = core.checkpoint_load(args.resume_from, model, optimizer, identity)
        start = state["update"]; require(start < 1024, "Resume endpoint already complete")
        prefix_rows = [row for row in prefix if row["update"] <= start]
        require([row["update"] for row in prefix_rows] == list(range(1, start + 1)), "Retained trajectory prefix incomplete")
        prefixes = [{"pin": resume["original_trajectory"], "through_update_inclusive": start,
                     "discarded_physical_complete_updates_after_checkpoint": len(prefix) - len(prefix_rows)}]
        if args.purpose == "technical_replay":
            prior_comparisons = resume["original_technical_comparisons"]
            actual_comparisons = rows(pin_file(prior_comparisons))
            require([x["update"] for x in actual_comparisons if x["update"] <= start] == list(range(1,start+1)), "Retained technical observation prefix incomplete")
            comparison_prefixes=[{**prior_comparisons,"through_update_inclusive":start}]
        resume_count = 1
        resume_audit = {"path": str(args.resume_receipt), "sha256": args.resume_receipt_sha}
        write(output / "resume_state.json", {"update": start, "cursor": 4 * start,
            "state": core.hash_training_state(model, optimizer), "source_resume_receipt_sha256": args.resume_receipt_sha,
            "original_failed_attempt_preserved": True, "retained_trajectory_prefixes": prefixes})
    else:
        require(args.resume_receipt is None and args.resume_receipt_sha is None, "Resume receipt without resume checkpoint")
    reference = {}; reference_root = reference_result = None
    if args.purpose == "technical_replay":
        _, reference_root, reference_result = validate_training_terminal(gate["admission"]["scientific_reference"], SEEDS[0], "M_E00", admission=gate["admission"])
        require({**reference_result["science_identity"], "purpose": args.purpose} == identity,
                "Technical replay differs from scientific source/config/env/data/model pins")
        require(reference_result["initial_adapter_sha256"] == initial["parameters"]
                and reference_result["initial_training_state"] == initial
                and reference_result["initial_full_model_sha256"] == initial_full_model, "Technical replay initial complete state did not start exact")
        ref_order = read(pin_file(reference_result["optimizer_parameter_order"]))
        require({**ref_order, "science_identity":identity} == order, "Technical replay actual optimizer ID/name mapping differs")
        for pin in reference_result["trajectory_parts"]:
            for row in rows(pin_file(pin)):
                if row["update"] <= pin.get("through_update_inclusive", 1024):
                    reference[row["update"]] = row
        require(set(reference) == set(range(1, 1025)), "Scientific reference full training trajectory missing")
    completed = {"update": start}; new_rows = []; comparisons = []
    def guard():
        if stopped():
            stop_checkpoint(core, output, model, optimizer, identity, completed["update"])
            raise InterruptedError("Complete-update stop; full checkpoint retained")
    def callback(row):
        update = row["update"]; completed["update"] = update
        require(row["cursor"] == 4 * update and math.isfinite(row["loss"]), "Invalid formal trajectory row")
        finite = finite_training_state(model,optimizer,update)
        value = {**row, "state": core.hash_training_state(model, optimizer), "finite_check":finite}
        append(output / "trajectory.jsonl", value); new_rows.append(value)
        if reference:
            expected = reference[update]
            for key in ("update","cursor","token_lengths"):
                require(canonical(value[key]) == canonical(expected[key]), "Technical full replay discrete trajectory mismatch")
            require(canonical(value["finite_check"]["optimizer_non_tensor_groups"]) == canonical(expected["finite_check"]["optimizer_non_tensor_groups"]),
                    "Technical full replay AdamW groups changed")
            require(all(value["state"][key] == expected["state"][key] for key in ("RNG","mode")), "Technical full replay RNG/mode mismatch")
            comparisons.append({"update":update,"cursor":value["cursor"],"hard_discrete_RNG_mode_finite_exact":True,
                "loss_reference":expected["loss"],"loss_actual":value["loss"],
                "loss_absolute_difference":abs(value["loss"]-expected["loss"]),
                "loss_symmetric_relative_difference":abs(value["loss"]-expected["loss"])/max(abs(value["loss"]),abs(expected["loss"]),1e-12),
                "trainable_parameter_SHA_exact":value["state"]["parameters"]==expected["state"]["parameters"],
                "AdamW_SHA_exact":value["state"]["optimizer"]==expected["state"]["optimizer"],
                "reference_training_hashes":expected["state"],"actual_training_hashes":value["state"],
                "numerical_tolerance_accepted":False,"status":"OBSERVED_PENDING_INDEPENDENT_FULL_1024_REVIEW"})
            append(output / "technical_training_comparisons.jsonl", comparisons[-1])
        if update % 80 == 0:
            core.checkpoint_save(output / ("checkpoint_%d" % update), model, optimizer, identity, update, 4 * update)
        guard()
        if update % 20 == 0:
            print("FORMAL TRAIN", args.seed, args.arm, args.purpose, update, "/1024", flush=True)
    core.train_updates(model, encoded, optimizer, start_update=start, target_updates=1024, callback=callback, guard=guard)
    logical_rows = prefix_rows + new_rows
    require([row["update"] for row in logical_rows] == list(range(1, 1025)), "Logical training trajectory not exactly once")
    require(all(math.isfinite(row["loss"]) and row["cursor"] == 4 * row["update"] for row in logical_rows), "Invalid full trajectory")
    live_adapter = {name.replace(".default.", "."): parameter.detach().cpu() for name, parameter in model.named_parameters() if parameter.requires_grad}
    live_inventory = tensor_inventory(live_adapter, optimizer.state_dict())
    endpoint = core.checkpoint_save(output / "checkpoint_final", model, optimizer, identity, 1024, 4096)
    tensor_evidence = stored_tensor_inventory(endpoint, identity)
    require(tensor_evidence["tensors"] == live_inventory, "Saved LoRA/AdamW tensor bytes differ from actual finite terminal tensors")
    write(output / "endpoint_tensor_finiteness.json", tensor_evidence)
    require(core.parameter_hash(model) != initial["parameters"], "No trainable parameter update")
    require(core.frozen_base_hash(model) == base_before, "Frozen base/quantization state changed during training")
    final = core.hash_training_state(model, optimizer)
    write(output / "terminal_state.json", final)
    vector_observation = None
    if args.purpose == "technical_replay":
        require(all(final[key] == reference_result["terminal_state"][key] for key in ("RNG","mode")), "Technical endpoint RNG/mode mismatch")
        compare_pins=[pin for pin in gate["admission"]["source_pins"] if Path(pin["path"]).name=="gemma_formal_tensor_compare.py"]
        require(len(compare_pins)==1 and compare_pins[0]["sha256"]==FORMAL_TENSOR_COMPARE_SHA, "Independent frozen full1024 comparator source pin missing")
        compare = module_from_pin("formal_full_technical_tensor_observer", pin_file(compare_pins[0]))
        before_vector=core.hash_training_state(model,optimizer)
        vector_observation=compare.compare_formal_checkpoints(
            {"path":reference_result["endpoint_checkpoint"]["path"],"manifest_sha256":reference_result["endpoint_checkpoint"]["manifest_sha256"]},
            {"path":endpoint["path"],"manifest_sha256":endpoint["manifest_sha256"]}, output / "technical_endpoint_tensor_observations",
            expected_reference_identity=reference_result["science_identity"],expected_actual_identity=identity,
            reference_parameter_order_pin=reference_result["optimizer_parameter_order"],actual_parameter_order_pin=order_pin,expected_update=1024)
        require(vector_observation.get("status")=="OBSERVATION_COMPLETE" and core.hash_training_state(model,optimizer)==before_vector,
                "Full1024 vector collection missing or changed runtime state")
    part = {"path": str(output / "trajectory.jsonl"), "sha256": sha(output / "trajectory.jsonl"), "through_update_inclusive": 1024}
    return {"science_identity": identity, "logical_total_updates": 1024, "logical_presentations": 4096,
        "physical_executed_updates": 1024 - start, "trajectory_rows": len(logical_rows),
        "trajectory_parts": [*[{**p["pin"], "through_update_inclusive": p["through_update_inclusive"]} for p in prefixes], part],
        "resume_count": resume_count, "resume_audit": resume_audit, "initial_adapter_sha256": initial["parameters"], "terminal_state": final,
        "initial_training_state":initial,"initial_full_model_sha256":initial_full_model,"optimizer_parameter_order":order_pin,
        "full_technical_tensor_observation":vector_observation,"technical_statistical_reproducibility_accepted":False,
        "technical_comparison_parts":[*comparison_prefixes,{"path":str(output / "technical_training_comparisons.jsonl"),"sha256":sha(output / "technical_training_comparisons.jsonl"),"through_update_inclusive":1024}] if args.purpose=="technical_replay" else [],
        "acceptance_scope":"engineering_collection_only" if args.purpose=="technical_replay" else "scientific_training_integrity_only",
        "frozen_base_unchanged": True, "frozen_base_sha256": base_before,
        "endpoint_checkpoint": endpoint, "endpoint_tensor_finiteness": {"path": str(output / "endpoint_tensor_finiteness.json"),
            "sha256": sha(output / "endpoint_tensor_finiteness.json")}, "scientific_new_model": args.purpose == "scientific",
        "formal_evaluation_performed": False, "O7_performed": False}


def run_o5(args, gate, core, model, optimizer, encoder, identity, output, stopped):
    require(args.resume_from is None and args.resume_receipt is None, "O5 does not silently resume partial predictions")
    _, _, endpoint = validate_training_terminal(gate["admission"]["trained_endpoint"], args.seed, args.arm, args.purpose, admission=gate["admission"])
    require(endpoint["science_identity"] == identity, "Evaluation checkpoint science identity differs")
    core.checkpoint_load(Path(endpoint["endpoint_checkpoint"]["path"]), model, optimizer, identity)
    before = core.hash_training_state(model, optimizer); full_before = core.full_model_hash(model)
    reference = {}
    if args.purpose == "technical_replay":
        receipt, root, seen = verify_attempt(gate["admission"]["scientific_O5_reference"], expected_phase="o5", expected_purpose="scientific")
        require(receipt["result"]["science_identity"]["seed"] == SEEDS[0] and receipt["result"]["science_identity"]["arm"] == "M_E00",
                "Wrong technical O5 reference")
        require({**receipt["result"]["science_identity"], "purpose": args.purpose} == identity,
                "Technical O5 differs from scientific source/config/env/data/model pins")
        require("predictions.jsonl" in seen, "Scientific complete O5 raw missing")
        reference = {row["query_index"]: row for row in rows(root / "predictions.jsonl")}
        require(set(reference) == set(range(len(gate["queries"]))), "Scientific O5 reference incomplete")
    seen = set(); comparisons = []
    def emit(index, result):
        require(index not in seen and 0 <= index < len(gate["queries"]), "O5 duplicate/out-of-range query")
        seen.add(index)
        row = {"query_index": index, "query_id": gate["queries"][index]["query_id"],
               "source_query": gate["queries"][index], **result}
        append(output / "predictions.jsonl", row)
        if reference:
            expected = reference[index]
            require(expected["query_id"] == row["query_id"] and expected["candidate_tokens"] == row["candidate_tokens"], "Technical O5 identity/span drift")
            class_equal = expected["prediction"] == row["prediction"]
            require(all(len(expected["token_logps"][label]) == len(row["token_logps"][label]) > 0
                    for label in ("TRUE", "FALSE", "UNKNOWN")), "Technical O5 per-token lengths changed")
            token_gap = max(abs(x - y) for label in ("TRUE", "FALSE", "UNKNOWN")
                for x, y in zip(expected["token_logps"][label], row["token_logps"][label]))
            candidate_gap = max(abs(expected["logps"][label] - row["logps"][label]) for label in ("TRUE", "FALSE", "UNKNOWN"))
            comparison = {"query_index": index, "category_exact_equal": class_equal,
                "comparison_object":"different_optimized_endpoints", "statistical_acceptance":False,
                "max_token_logp_absolute_drift": token_gap, "max_candidate_logp_absolute_drift": candidate_gap}
            append(output / "technical_O5_comparisons.jsonl", comparison); comparisons.append(comparison)
            require(math.isfinite(token_gap) and math.isfinite(candidate_gap), "Technical O5 nonfinite score hard gate failed")
    result, timing = core.score_many_native(model, encoder, gate["queries"], batch_size=8, emit=emit, should_stop=stopped)
    require(seen == set(range(len(gate["queries"]))) and len(result) == len(gate["queries"]), "O5 census incomplete")
    require(core.hash_training_state(model, optimizer) == before and core.full_model_hash(model) == full_before,
            "O5 changed model/optimizer/RNG/mode")
    write(output / "timing.json", timing)
    return {"science_identity": identity, "scoring_queries": len(result), "candidate_sequences": 3 * len(result),
        "raw_complete": True, "scientific_new_model": False, "model_training_performed": False,
        "all_nine_training_gate_checked": True, "technical_replay_queries": len(comparisons),
        "acceptance_scope":"engineering_collection_only" if args.purpose=="technical_replay" else "scientific_O5_collection_only",
        "cross_optimization_category_difference_count":sum(not x["category_exact_equal"] for x in comparisons),
        "cross_optimization_observations_require_independent_full18944_review":args.purpose=="technical_replay",
        "technical_score_reproducibility_accepted":False,
        "O7_performed": False, "partial_effect_analysis_performed": False}


def payload_manifest(output):
    return {"schema": "gemma-formal-own-attempt-payload-v1", "files": [
        {"path": str(p.relative_to(output)), "bytes": p.stat().st_size, "sha256": sha(p)}
        for p in sorted(output.rglob("*")) if p.is_file() and p.name not in ("artifact_manifest.json", "receipt.json")]}


def contract_template():
    return {"statistical_pilot_contract": {"worker_receipt_schema":"gemma-statistical-pilot-worker-receipt-v1", "collection_not_acceptance":True, "review_schema":"gemma-statistical-reproducibility-review-v2", "review_scope":"pilot_only", "review_actual_fields":["scientific_identity","observer_worker_sha256","batch8_policy_revision","reproduction_acceptance_revision","failure_evidence_audit","evidence_bindings","observed_summary","category_policy","category_assessment","limits","assessment_method","acceptance_rationale"], "serial_policy":"diagnostic_only_explicit_user_amendment; raw preserved and never primary", "hard_categories":"same_layout_repeat and reference_vs_restored_same_checkpoint exact; cross-optimization observations require actual independent statistical review", "continuous_groups":["same_layout_forward","training_reproduction_forward","training_trajectory","tensor_distances"], "collect_API":"collect_statistical_pilot(admission, original_5b_native_helper) -> actual raw-derived review fields; no acceptance"}, "full_technical_contract":{"training_review_schema":"gemma-full-technical-training-review-v1", "training_scope":"full1024_training_only", "O5_review_schema":"gemma-full-technical-O5-review-v2", "O5_scope":"full18944_O5_only", "pilot32_thresholds_not_reused":True,"separate_review_before_technical_O5_and_O7":True,"engineering_only_no_new_scientific_n":True}, "budget_contract": {"projection_schema": "gemma-measured-full-projection-v3", "parent_schema": "gemma-parent-budget-admission-v3", "work_totals": WORK_TOTALS, "deterministic_parent_overheads": expected_deterministic_parent_overheads(), "measurement_schema": "gemma-work-measurement-v1", "timings": "Actual SHA-bound own-attempt synchronized raw wall_seconds/completed_units, complete audited native shape keys; never an aggregate passed/measured flag", "accounting": "Complete pinned original controller states + squeue + exact-parent raw sacct; terminal physical actual once, active/pending full limit once, complete unsubmitted work by primitive rates; pilot/failed engineering preserved"}, "status": "planned_not_dispatchable_until_actual_gates", "CLI": "--admission PINNED_JSON --admission-sha SHA --phase train|o5 --seed ORIGINAL --arm ARM --purpose scientific|technical_replay --attempt-id UNIQUE --output EXCLUSIVE [--resume-from CHECKPOINT --resume-receipt FILE --resume-receipt-sha SHA]",
        "admission_schema": "gemma-formal-admission-v1", "required_common_fields": ["runtime_ready", "dispatch_enabled", "scope=O5_O7_nine_models", "model_id", "model_revision", "phase", "seed", "arm", "purpose", "attempt_id", "output", "intent_id", "authorization_pins", "source_pins", "source_release", "source_checkout", "config", "environment_lock", "cpu_receipt", "cpu_failure_rows", "accepted_length_delta", "batch8_policy_revision", "reproduction_acceptance_revision", "pilot_failure_evidence_audit", "pilot_admission", "pilot_evidence", "score_tolerance_review", "measured_full_projection", "parent_budget_admission", "native_work_inventory", "O5_manifest", "inputs", "model_snapshot"],
        "pilot_evidence": "All four original worker receipts+complete artifact manifests+actual terminal parents; exact two category FAILED originals/result={} preserved; fail-aware CPU audit and independent actual review required, never synthetic PASS",
        "o5_additional_fields": ["all_nine_training_integrity", "trained_endpoint"],
        "technical_train_additional_fields": ["scientific_reference"], "technical_o5_additional_fields": ["scientific_O5_reference"],
        "O7_implemented": False, "scheduler_or_controller_ledger_writes": False}


def actual_parent_deadline(args, shutdown_guard_seconds):
    require(args.parent_accounting is not None and args.parent_accounting_sha is not None, "Actual node-local Slurm clock pin required")
    source={"path":str(args.parent_accounting),"sha256":args.parent_accounting_sha}
    data=read(pin_file(source));parent=parent_observation(source,os.environ.get("SLURM_JOB_ID"))
    captured=data.get("capture_monotonic");now=time.monotonic()
    require(parent["state"]=="RUNNING" and data.get("capture_hostname")==platform.node()
            and data.get("capture_precedes_sacct_RPC") is True,"Actual same-node parent clock provenance missing")
    require(type(captured) in (int,float) and math.isfinite(captured) and 0<=now-captured<=1200,
            "Actual allocated-parent clock missing/stale/beyond startup bound")
    deadline=captured+parent["limit_seconds"]-parent["elapsed_seconds"]-1
    require(now<deadline-shutdown_guard_seconds,"Insufficient actual parent budget before CPU validation/model load")
    return {"job_id":parent["job_id"],"parent_accounting":source,"full_limit_seconds":parent["limit_seconds"],
            "deadline_monotonic":deadline,"shutdown_guard_seconds":shutdown_guard_seconds,
            "actual_parent_elapsed_at_capture_seconds":parent["elapsed_seconds"],"capture_monotonic":captured,
            "deadline_not_restarted_at_worker_entry":True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-contract", action="store_true")
    parser.add_argument("--admission", type=Path); parser.add_argument("--admission-sha")
    parser.add_argument("--phase", choices=PHASES); parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--arm", choices=ARMS); parser.add_argument("--purpose", choices=PURPOSES)
    parser.add_argument("--attempt-id"); parser.add_argument("--output", type=Path)
    parser.add_argument("--resume-from", type=Path); parser.add_argument("--resume-receipt", type=Path)
    parser.add_argument("--resume-receipt-sha")
    parser.add_argument("--parent-accounting",type=Path); parser.add_argument("--parent-accounting-sha")
    args = parser.parse_args(argv)
    if args.print_contract:
        print(json.dumps(contract_template(), ensure_ascii=False, indent=2)); return 0
    require(__debug__, "Optimized Python mode forbidden")
    require(all(getattr(args, k) is not None for k in ("admission", "admission_sha", "phase", "seed", "arm", "purpose", "attempt_id", "output")), "Incomplete formal invocation")
    require(args.output.is_absolute() and args.output.parent.is_dir() and not args.output.exists(), "Exclusive absolute attempt output required")
    args.output.mkdir(); started = time.monotonic(); cpu_started = time.process_time(); stop = {"requested": False}
    def signal_stop(*_): stop["requested"] = True
    signal.signal(signal.SIGTERM, signal_stop); signal.signal(signal.SIGUSR1, signal_stop)
    intent = {"phase": args.phase, "purpose": args.purpose, "seed": args.seed, "arm": args.arm,
        "attempt_id": args.attempt_id, "admission_sha256": args.admission_sha, "started_utc": utc(),
        "resume_count": 1 if args.resume_from is not None else 0, "resume_receipt_sha256": args.resume_receipt_sha,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "controller_is_sole_ledger_writer": True}
    write(args.output / "intent.json", intent)
    passed = False; result = {}; failure = None
    try:
        deadline = actual_parent_deadline(args, 600 if args.phase == "train" else 120)
        write(args.output / "actual_parent_deadline.json", deadline)
        gate = validate_admission(args)
        require(gate["budget"]["new_parent_full_limit_seconds"] == deadline["full_limit_seconds"], "Actual allocated-parent limit differs from budget")
        if args.phase == "o5":
            verify_all_nine(gate)
            if args.purpose == "technical_replay": verify_full_technical_training_review(gate["admission"])
            validate_training_terminal(gate["admission"]["trained_endpoint"], args.seed, args.arm, args.purpose, admission=gate["admission"])
        elif args.purpose == "technical_replay":
            validate_training_terminal(gate["admission"]["scientific_reference"], SEEDS[0], "M_E00", admission=gate["admission"])
        require(os.environ.get("SLURM_JOB_ID"), "Worker must run inside actual allocated Slurm parent")
        require(os.environ.get("SLURM_CPUS_PER_TASK") == "4" and os.environ.get("SLURM_MEM_PER_NODE") == "49152",
                "Actual Slurm CPU/memory differs from 4CPU/48GiB contract")
        require(time.monotonic() < deadline["deadline_monotonic"] - deadline["shutdown_guard_seconds"], "Actual parent deadline reached during CPU validation")
        write(args.output / "GPU_environment.json", gate["pilot"].verify_GPU_environment(gate["environment"]))
        core = module_from_pin("formal_Gemma_frozen_core", Path(__file__).with_name("gemma_runtime_core.py"))
        model, load_receipt = core.load_training_model(gate["snapshot"], gate["database"], gate["cpu_receipt"])
        write(args.output / "model_load_receipt.json", load_receipt)
        optimizer = core.make_optimizer(model); encoder = core.make_encoder(gate["snapshot"])
        identity = science_identity(gate, args)
        write(args.output / "science_identity.json", identity)
        write(args.output / "preflight_pass.json", {"passed": True, "admission_sha256": args.admission_sha,
            "pilot_complete_and_reviewed": True, "actual_measured_budget_checked": True})
        def stopped():
            return stop["requested"] or time.monotonic() >= deadline["deadline_monotonic"] - deadline["shutdown_guard_seconds"]
        result = (run_training if args.phase == "train" else run_o5)(args, gate, core, model, optimizer, encoder, identity, args.output, stopped)
        passed = True
    except BaseException as exc:
        failure = {"error_type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc(),
                   "stop_signal_received": stop["requested"], "failed_raw_and_checkpoint_preserved": True}
        write(args.output / "failure.json", failure)
    manifest = payload_manifest(args.output); write(args.output / "artifact_manifest.json", manifest)
    receipt = {"schema": "gemma-formal-worker-receipt-v1", **intent, "passed": passed, "result": result,
        "failure": failure, "completed_utc": utc(), "wall_seconds_observed": time.monotonic() - started,
        "process_CPU_seconds_observed": time.process_time() - cpu_started,
        "allocated_GPU_seconds": None, "allocated_CPU_seconds": None, "Slurm_parent_reconciliation_required": True,
        "artifact_manifest_sha256": sha(args.output / "artifact_manifest.json"), "controller_ledger_mutated": False,
        "O7_implemented_or_passed": False}
    write(args.output / "receipt.json", receipt)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
