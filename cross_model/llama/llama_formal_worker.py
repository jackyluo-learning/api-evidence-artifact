#!/usr/bin/env python3
"""Llama formal training/O5 worker. Source preparation alone cannot dispatch.

Numerical training/scoring and complete endpoint collection are copied from the
frozen formal provider. Llama-specific metadata gates require its own complete
CPU audit, four-phase pilot review and actual measured whole-study resource plan.
No Gemma token exception, historical failure acceptance or floating bound applies.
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

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
REVISION = "0cb88a4f764b7a12671c53f0838cd831a0843b95"
SEEDS = (2167464750, 2899209285, 592642898)
ARMS = ("M_E00", "M_E10", "M_E01")
PHASES = ("train", "o5")
PURPOSES = ("scientific", "technical_replay")
PILOT_PHASES = ("reference", "from_scratch_replay", "cold_resume", "numerical")
O5_MANIFEST_SHA = "9a07b298a80c685880e6a2c3f45e1f20dbfee87ec9c4fe42cf608ea16da53b3a"
CORE_SHA = "b6bd040f019c1601c96a2420bb8f0961e38c36ed8007f4ca15572f28ddb83b95"
PILOT_SHA = "3a895961ca3d82dcfe8a753eb5a731621b8aa23f82c8a15ab0adebde5fd13546"
PILOT_CONTROLLER_SHA = "f74cdbdb1d8f6fe64e06ded66aee1ff2f0abaf21743cef4d9ee23b0779ae8ea7"
FORMAL_TENSOR_COMPARE_SHA = "072647b4188b37122c44b5746ed277c7e11da7ac34b82a45c7bd622949ff25f1"
TENSOR_COMPARE_SHA = "79def6158eef47c6d8696624efaef772e1cc28b773f4328a6a3cb86968a868c2"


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


def pinned_member(root, seen, name):
    require(name in seen, "Required actual pilot member missing: " + name)
    path = root / name
    return {"path": str(path), "sha256": sha(path)}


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


def validate_admission(args):
    admission = read(pin_file({"path": str(args.admission), "sha256": args.admission_sha}))
    require(admission.get("schema") == "llama-formal-admission-v1" and admission.get("runtime_ready") is True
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
    for name in (own.name, "llama_runtime_core.py", "llama_pilot_worker.py", "llama_pilot_controller.py", "compatibility_cpu.py", "llama_formal_tensor_compare.py", "llama_repro_tensor_compare.py"):
        require(str(own.with_name(name)) in checked, "Formal executable source pin missing: " + name)
    require(checked[str(own.with_name("llama_runtime_core.py"))] == CORE_SHA
            and checked[str(own.with_name("llama_formal_tensor_compare.py"))] == FORMAL_TENSOR_COMPARE_SHA
            and checked[str(own.with_name("llama_repro_tensor_compare.py"))] == TENSOR_COMPARE_SHA, "Formal core/comparators differ from reviewed frozen sources")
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
    pilot = module_from_pin("formal_pinned_pilot_helpers", own.with_name("llama_pilot_worker.py"))
    cpu = pilot.verify_cpu_gate(admission)
    require(sha(own.with_name("llama_pilot_worker.py")) == PILOT_SHA
        and checked[str(own.with_name("llama_pilot_controller.py"))] == PILOT_CONTROLLER_SHA, "Original Llama pilot helper/parser changed")
    pilot.verify_source_git(admission, checked)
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
    model_manifest = read(pin_file(admission["model_snapshot"]["manifest"]))
    pilot.verify_members(snapshot, model_manifest, pilot.REQUIRED_MODEL_FILES)
    verify_snapshot_manifest(snapshot, model_manifest)
    official = read(pin_file(admission["official_snapshot_fetch_receipt"]))
    require(official.get("passed") is True and official.get("weights_complete") is True
        and official.get("model_id") == MODEL_ID and official.get("model_revision") == REVISION
        and official.get("manifest_sha256") == admission["model_snapshot"]["manifest"]["sha256"], "Original official full snapshot fetch receipt differs")
    core = module_from_pin("llama_formal_native_dependencies", own.with_name("llama_runtime_core.py"))
    dependency = Path(admission["dependency_root"])
    require(dependency.is_absolute() and dependency.is_dir(), "Original numerical dependencies missing")
    for relative, expected in core.ORIGINAL_ARITHMETIC_PINS.items():
        path = dependency / relative
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(dependency.resolve())
            and sha(path) == expected, "Original math source missing/different: " + relative)
    return {"admission": admission, "config": config, "pilot": pilot, "cpu_receipt": cpu,
        "tolerance": tolerance, "budget": budget, "environment": environment,
        "snapshot": snapshot, "training": training, "queries": queries, "database": database}


def checkpoint_members(endpoint, identity):
    checkpoint = Path(endpoint["path"])
    manifest_path = pin_file({"path": str(checkpoint / "manifest.json"), "sha256": endpoint["manifest_sha256"]})
    manifest = read(manifest_path)
    require(manifest.get("schema") == "Llama_complete_LoRA_checkpoint_v1" and manifest.get("identity") == identity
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
    return {"schema": "llama-endpoint-tensor-finiteness-v1", "science_identity": identity,
        "checkpoint_manifest_sha256": endpoint["manifest_sha256"],
        "checkpoint_members": {x["path"]: x["sha256"] for x in manifest["files"]},
        "tensors": inventory, "tensor_count": len(inventory),
        "nonfinite_count": sum(x["nonfinite_count"] for x in inventory.values()), "passed": True,
        "core_sha256": CORE_SHA, "worker_sha256": sha(__file__)}


def validate_training_terminal(binding, expected_seed, expected_arm, purpose="scientific", *, admission):
    receipt, root, seen = verify_attempt(binding, expected_phase="train", expected_purpose=purpose)
    require(receipt.get("schema") == "llama-formal-worker-receipt-v1", "Wrong training worker receipt schema")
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
        require(resume.get("schema") == "llama-once-resume-admission-v1" and resume.get("resume_count") == 1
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
    require(closure.get("schema") == "llama-all-nine-training-integrity-v1" and closure.get("passed") is True,
            "Unified all-nine training audit missing")
    entries = closure.get("models", [])
    require(len(entries) == 9 and {(e["seed"], e["arm"]) for e in entries} == {(s, a) for s in SEEDS for a in ARMS},
            "All-nine training audit grid not complete")
    initial = {}
    initial_full = {}
    initial_state = {}
    for entry in entries:
        _, _, result = validate_training_terminal(entry["binding"], entry["seed"], entry["arm"], admission=admission)
        initial.setdefault(entry["seed"], set()).add(result["initial_adapter_sha256"])
        initial_full.setdefault(entry["seed"], set()).add(result["initial_full_model_sha256"])
        initial_state.setdefault(entry["seed"], set()).add(canonical(result["initial_training_state"]))
    require(all(len(values) == 1 for collection in (initial, initial_full, initial_state) for values in collection.values()),
            "Paired same-seed initial adapter/full-model/optimizer/RNG/mode differed")


def full_technical_bindings(admission):
    """Original training admission supplies the common five pins for both runs."""
    training = read(pin_file(admission.get("formal_training_admission", admission.get("training_admission", admission.get("self_training_admission", {}))))) if any(k in admission for k in ("formal_training_admission", "training_admission", "self_training_admission")) else admission
    return training, admission["scientific_reference"], admission["technical_training_reference"]


def collect_full_technical_training(admission):
    validate_reproduction_policy(admission)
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
    source_pins = [p for p in training["source_pins"] if Path(p["path"]).name == "llama_formal_tensor_compare.py"]
    require(len(source_pins)==1 and source_pins[0]["sha256"]==FORMAL_TENSOR_COMPARE_SHA and vr.get("source_sha256")==source_pins[0]["sha256"], "Full1024 actual comparator source changed")
    pin_file(source_pins[0])
    require(vm.get("reference_science_identity")==science["science_identity"] and vm.get("actual_science_identity")==technical["science_identity"]
            and vm.get("update")==1024 and vm.get("cursor")==4096 and vm.get("total_tensors")==448
            and vm.get("relative_denominator_floor")==1e-12, "Full1024 vector identities/scope/definition mismatch")
    for result, side in ((science,"reference_checkpoint"),(technical,"actual_checkpoint")):
        require(vm[side]["manifest_sha256"]==result["endpoint_checkpoint"]["manifest_sha256"]
                and vm[side]["path"]==result["endpoint_checkpoint"]["path"], "Full1024 vector checkpoint binding mismatch")
    return {"reference_science_identity":science["science_identity"],"actual_science_identity":technical["science_identity"],
        "reproduction_policy":admission["reproduction_policy"],
        "evidence_bindings":{"scientific_reference":science_binding,"technical_training_reference":technical_binding,
            "technical_comparisons":technical["technical_comparison_parts"],
            "tensor_observation":vector,"reference_optimizer_order":science["optimizer_parameter_order"],"actual_optimizer_order":technical["optimizer_parameter_order"]},
        "observed_summary":{"training_trajectory":observations,"tensor_global":vm["global"],"tensor_per_layer":vm["per_layer"]}}


def verify_full_technical_training_review(admission):
    actual=collect_full_technical_training(admission);review=read(pin_file(admission["full_technical_training_review"]))
    require(review.get("schema")=="llama-full-technical-training-review-v1" and review.get("review_scope")=="full1024_training_only"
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
    validate_reproduction_policy(admission)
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
            "reproduction_policy":admission["reproduction_policy"],
            "evidence_bindings":{"scientific_O5_reference":left_binding,"technical_O5_reference":right_binding,
                "comparisons":{"path":str(right_root / "technical_O5_comparisons.jsonl"),"sha256":sha(right_root / "technical_O5_comparisons.jsonl")}},
            "observed_summary":{"queries":18944,"candidate_sequences":56832,"category_difference_count":len(category_differences),
                "category_differences":category_differences,**maxima}}


def verify_full_technical_O5_review(admission):
    actual=collect_full_technical_O5(admission);review=read(pin_file(admission["full_technical_O5_review"]))
    require(review.get("schema")=="llama-full-technical-O5-review-v2" and review.get("review_scope")=="full18944_O5_only"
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
    return {'schema':'llama-trainable-parameter-order-v1','science_identity':science_identity,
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
        require(resume.get("schema") == "llama-once-resume-admission-v1" and resume.get("resume_count") == 1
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
        compare_pins=[pin for pin in gate["admission"]["source_pins"] if Path(pin["path"]).name=="llama_formal_tensor_compare.py"]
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
    return {"schema": "llama-formal-own-attempt-payload-v1", "files": [
        {"path": str(p.relative_to(output)), "bytes": p.stat().st_size, "sha256": sha(p)}
        for p in sorted(output.rglob("*")) if p.is_file() and p.name not in ("artifact_manifest.json", "receipt.json")]}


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


def parent_observation(pin, expected_job=None):
    value = read(pin_file(pin))
    require(value.get('schema') == 'slurm-parent-accounting-v1', 'Actual raw parent accounting required')
    job = str(value.get('job_id'))
    require(re.fullmatch('[0-9]+', job) and (expected_job is None or job == str(expected_job)), 'Wrong actual parent')
    source = Path(__file__).with_name('llama_pilot_controller.py')
    require(sha(source) == PILOT_CONTROLLER_SHA, 'Reviewed strict parent parser source changed')
    controller = module_from_pin('llama_formal_parent_parser', source)
    return controller.parse_parent(job, value['raw_sacct'])


def validate_reproduction_policy(admission):
    policy = admission['reproduction_policy']
    require(policy == {'design': admission['design'], 'fixed_checkpoint_same_layout': 'exact',
        'initial_and_immediate_restored_complete_state': 'exact',
        'RNG_mode_cursor_optimizer_steps_frozen_base': 'exact',
        'cross_optimization_full_replay': 'complete_actual_observations_independent_review',
        'serial': 'diagnostic_only', 'Gemma_exception_or_numerical_bound_inherited': False},
        'Llama reproduction policy differs from approved design')
    pin_file(policy['design'])
    return policy


def verify_pilot(admission, pilot):
    """Verify original Llama four-process evidence, not a generic passed flag."""
    original = read(pin_file(admission['pilot_admission']))
    require(original.get('schema') == 'llama-pilot-admission-v1' and original.get('passed') is True
        and original.get('model_id') == MODEL_ID and original.get('model_revision') == REVISION,
        'Original Llama development admission missing')
    evidence = admission['pilot_evidence']
    require(set(evidence) == set(PILOT_PHASES), 'All four actual Llama pilot bindings required')
    summary = {}; initial = None
    for phase in PILOT_PHASES:
        receipt, root, seen = verify_attempt(evidence[phase], expected_phase=phase)
        require(receipt.get('schema') == 'llama-pilot-worker-receipt-v1'
            and receipt.get('worker_sha256') == PILOT_SHA
            and receipt.get('admission_sha256') == admission['pilot_admission']['sha256']
            and receipt.get('failure') is None, 'Pilot source/admission/failure identity differs')
        result = receipt['result']
        require(result.get('logical_total_updates') == 32 and result.get('logical_presentations') == 128
            and result.get('scoring_queries') == 560 and result.get('candidate_sequences_per_scoring_pass') == 1680
            and result.get('scientific_new_seed') is False and result.get('score_tolerance_frozen') is False,
            'Llama pilot development scope incomplete')
        require({'initial_state.json', 'terminal_state.json', 'native_parity_probe.json', 'comparisons.json',
                 'model_load_receipt.json', 'scores_batch8.jsonl'} <= seen, 'Complete pilot payload missing')
        loaded = read(root/'model_load_receipt.json')
        require(loaded.get('source_sha256') == CORE_SHA and loaded.get('native_cpu_source_sha256') == pilot.CPU_SOURCE_SHA
            and loaded.get('base_checkpoint_loading_coverage', {}).get('passed') is True,
            'Pilot ran different/missing Llama native loader')
        parity = read(root/'native_parity_probe.json')
        require(parity.get('passed') is True and parity.get('training_state_unchanged') is True
            and parity.get('full_model_state_unchanged') is True, 'Pilot native/cache/state check failed')
        scored = unique_indexed_rows(rows(root/'scores_batch8.jsonl'), 560, label='Pilot batch8')
        for row in scored.values():
            require(row['prediction'] in ('TRUE','FALSE','UNKNOWN') and set(row['token_logps']) == {'TRUE','FALSE','UNKNOWN'}
                and all(row['token_logps'][label] and all(math.isfinite(x) for x in row['token_logps'][label])
                        for label in ('TRUE','FALSE','UNKNOWN')), 'Pilot raw score nonfinite/incomplete')
        comparisons = read(root/'comparisons.json')
        require(all(x.get('exact_equal') is True for x in comparisons['exact_state_comparisons']),
            'Original exact fresh/cold state gates did not pass')
        expected_updates = {'reference':32,'from_scratch_replay':32,'cold_resume':16,'numerical':0}[phase]
        require(result.get('executed_updates') == expected_updates, 'Pilot phase update count changed')
        if phase != 'numerical':
            trace = rows(root/'trajectory.jsonl')
            expected = list(range(17 if phase == 'cold_resume' else 1,33))
            require([x['update'] for x in trace] == expected and all(x['cursor'] == 4*x['update']
                and math.isfinite(x['loss']) for x in trace), 'Pilot raw trajectory incomplete')
        else:
            checks = {x['comparison']:x for x in comparisons['scores']}
            same = checks['same_layout_repeat']
            require(same['category_difference_count'] == 0 and same['max_token_logp_absolute_drift'] == 0
                and same['max_candidate_logp_absolute_drift'] == 0, 'Fixed-checkpoint primary layout is not exact')
            require('scores_batch8_repeat.jsonl' in seen and 'scores_serial.jsonl' in seen,
                'Pilot complete numerical diagnostics missing')
        summary[phase] = {'receipt_sha256': evidence[phase]['receipt']['sha256'],
            'parent_sha256': evidence[phase]['parent_accounting']['sha256'], 'executed_updates': expected_updates,
            'scoring_queries': 560, 'candidate_sequences_per_pass': 1680}
    review = read(pin_file(admission['pilot_reproducibility_review']))
    require(review.get('schema') == 'llama-pilot-reproducibility-review-v1' and review.get('reviewed') is True
        and review.get('accepted') is True and review.get('scope') == 'pilot_only'
        and review.get('model_id') == MODEL_ID and review.get('model_revision') == REVISION
        and review.get('core_sha256') == CORE_SHA and review.get('worker_sha256') == PILOT_SHA
        and review.get('pilot_admission') == admission['pilot_admission']
        and review.get('evidence_bindings') == evidence and review.get('observed_summary') == summary
        and review.get('Gemma_tolerance_inherited') is False
        and review.get('full1024_or_full18944_accepted_by_this_review') is False,
        'Independent actual Llama pilot-only review missing or not the complete actual evidence')
    validate_reproduction_policy(admission)
    return review


def verify_snapshot_manifest(snapshot, manifest):
    require(manifest.get('schema') == 'llama-fixed-official-snapshot-manifest-v1'
        and manifest.get('model_id') == MODEL_ID and manifest.get('model_revision') == REVISION
        and manifest.get('weights_complete') is True and manifest.get('full_HF_safetensors_snapshot') is True,
        'Complete official Llama snapshot missing')
    weights = read(Path(snapshot)/'model.safetensors.index.json').get('weight_map')
    require(isinstance(weights,dict) and len(weights) == manifest.get('native_tensor_count')
        and len(set(weights.values())) == 2
        and hashlib.sha256(json.dumps(weights,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            == manifest.get('weight_map_sha256'), 'Complete official native tensor-map identity changed')
    require(set(weights.values()) <= {x['path'] for x in manifest['files']}, 'Indexed official shard omitted')


def budget_work_key(args):
    purpose = 'technical' if args.purpose == 'technical_replay' else args.purpose
    if args.phase == 'o7': return 'o7:scientific:%s' % args.seed
    require(args.phase in ('train','o5') and purpose in ('scientific','technical'), 'Unknown formal resource work')
    return '%s:%s:%s:%s' % (args.phase,purpose,args.seed,args.arm)


def projection_output(expected_pin, input_pin, module, data):
    actual = module.audit_projection(data, verify_evidence=True)
    expected = read(pin_file(expected_pin))
    # The standalone arithmetic CLI may add only its exact input provenance.
    extra = set(expected) - set(actual)
    require(extra <= {'input'} and all(expected.get(k) == v for k,v in actual.items()),
        'Stored measured projection differs from mechanical recomputation')
    if extra:
        source = expected['input']; pin_file(source)
        require(source['path'] == input_pin['path'] and source['sha256'] == input_pin['sha256'],
            'Projection CLI provenance differs from actual input')
    require(actual.get('passed') is True and actual.get('evidence_SHA_verified') is True,
        'Whole measured resource projection is incomplete or exceeds cap')
    return actual


def verify_budget(admission, args):
    source_pin = admission['resource_projection_source']; source = pin_file(source_pin)
    require(source.resolve().is_relative_to(Path(admission['source_checkout']).resolve())
        and any(x['path'] == source_pin['path'] and x['sha256'] == source_pin['sha256'] for x in admission['source_pins']),
        'Actual budget calculator must be tracked in this complete clean release')
    module = module_from_pin('llama_actual_resource_projection', source)
    parent = read(pin_file(admission['parent_budget_admission']))
    static = getattr(args,'validate_admission_only',False)
    require(parent.get('schema') == 'llama-formal-parent-budget-v1'
        and parent.get('new_work_key') == budget_work_key(args), 'Complete parent resource work identity differs')
    require(parent.get('is_static_projection',False) is static, 'Static/GPU resource admission crossed scopes')
    review = read(pin_file(parent['resource_projection_review']))
    require(review.get('schema') == 'llama-measured-resource-projection-independent-review-v1'
        and review.get('reviewed') is True and review.get('accepted') is True
        and review.get('model_id') == MODEL_ID and review.get('model_revision') == REVISION
        and review.get('projection_source') == source_pin, 'Independent Llama measured-basis review missing')
    baseline = read(pin_file(review['projection_input']))
    projection_output(review['projection_output'],review['projection_input'],module,baseline)
    current = read(pin_file(parent['resource_projection_input']))
    require(set(current) == set(baseline)
        and {k:v for k,v in current.items() if k != 'actual_parents'}
            == {k:v for k,v in baseline.items() if k != 'actual_parents'},
        'Current ledger changed independently reviewed native lengths/rates/overheads/full work units')
    intents = parent.get('actual_parent_intents'); prior = parent.get('prior_parent_accounting')
    require(isinstance(intents,list) and isinstance(prior,list), 'Complete physical parent/intent lists required')
    records = current.get('actual_parents',[])
    require(isinstance(records,list) and len({x.get('job_id') for x in records}) == len(records), 'Duplicate actual parent')
    by_job = {x['job_id']:x for x in records}; known = {}; prior_jobs = set()
    mandatory = {value['parent_accounting']['sha256'] for value in admission['pilot_evidence'].values()}
    require(mandatory <= {value['sha256'] for value in prior}, 'Actual pilot or failed engineering costs omitted')
    for value in prior:
        observed = parent_observation(value); job = observed['job_id']
        require(observed['terminal'] and job not in known, 'Prior parent duplicated/nonterminal')
        known[job] = (observed,value,None); prior_jobs.add(job)
    for intent in intents:
        job = str(intent['job_id']); observed = parent_observation(intent['parent_accounting'],job)
        require(job not in known and intent.get('work_key') in module.required_work_units(), 'Unknown/duplicate scheduled work')
        known[job] = (observed,intent['parent_accounting'],intent)
    require(set(known) == set(by_job), 'Projection omitted or invented a physical parent')
    for job,(observed,accounting,intent) in known.items():
        row = by_job[job]
        require(row.get('parent_accounting') == accounting
            and all(row.get(a) == observed[b] for a,b in (('state','state'),('elapsed_seconds','elapsed_seconds'),
              ('allocated_GPUs','allocated_GPUs'),('allocated_CPUs','allocated_CPUs'),
              ('full_limit_seconds','limit_seconds'),('exit_code','exit_code')))
            and row.get('requested_GPUs') == 1 and row.get('requested_CPUs') == 4,
            'Normalized actual parent differs from original strict ReqTRES/raw clock')
        require(row.get('work_key') == (intent['work_key'] if intent else None), 'Physical/logical work binding changed')
        if row.get('work_succeeded') is True:
            require(observed['state'] == 'COMPLETED' and observed['exit_code'] == '0:0', 'Failed parent retires future work')
            receipt = read(pin_file(row['success_receipt']))
            require(receipt.get('passed') is True and receipt_parent_job_id(receipt) == job, 'Work-success receipt belongs to another/failed job')
            if intent:
                require(intent.get('worker_receipt') == row['success_receipt'] and intent.get('status') == 'complete',
                    'Completed work not bound to immutable original receipt')
                result = receipt['result']; key = intent['work_key'].split(':')
                expected_worker = 'llama_o7_worker.py' if key[0] == 'o7' else 'llama_formal_worker.py'
                expected_pin = [x for x in admission['source_pins'] if Path(x['path']).name == expected_worker]
                require(len(expected_pin) == 1 and receipt.get('schema') == ('llama-o7-worker-receipt-v1' if key[0]=='o7' else 'llama-formal-worker-receipt-v1'),
                    'Completed work has unrecognized physical worker identity')
                if key[0] == 'o7':
                    require(receipt.get('worker_sha256') == expected_pin[0]['sha256']
                        and result.get('training_seed') == int(key[2])
                        and result.get('natural_outputs') == {str(s):n for s,n in zip(SEEDS,(756,766,770))}[key[2]],
                        'O7 work is not complete original census')
                else:
                    identity = result['science_identity']
                    require(identity.get('worker_sha256') == expected_pin[0]['sha256']
                        and identity.get('seed') == int(key[2]) and identity.get('arm') == key[3]
                        and receipt.get('phase') == key[0]
                        and identity.get('purpose') == ('technical_replay' if key[1] == 'technical' else 'scientific')
                        and receipt.get('purpose') == identity['purpose'], 'Training/O5 completed work binding differs')
                    require((result.get('logical_total_updates') == 1024 and result.get('logical_presentations') == 4096)
                        if key[0] == 'train' else result.get('scoring_queries') == (18944 if key[3] == 'M_E00' else 768),
                        'Training/O5 work retired before complete census')
            else:
                phase = row.get('pilot_phase'); require(phase in PILOT_PHASES, 'Unknown completed engineering phase')
                require(admission['pilot_evidence'][phase]['receipt'] == row['success_receipt']
                    and admission['pilot_evidence'][phase]['parent_accounting'] == accounting,
                    'Pilot retirement not bound to actual accepted four-phase evidence')
        else:
            require(row.get('work_succeeded') is False and (not intent or intent.get('status') != 'complete'),
                'Parent success flag/ledger status inconsistent')
    queue = read(pin_file(parent['queue_snapshot']))
    require(queue.get('schema') == 'slurm-queue-snapshot-v1' and isinstance(queue.get('raw_squeue'),str),
        'Original queue snapshot missing')
    stamp = queue.get('observed_unix_time')
    require(type(stamp) in (int,float) and math.isfinite(stamp) and 0 <= time.time()-stamp <= 1200,
        'Queue/full-reservation snapshot is stale or future dated')
    for line in queue['raw_squeue'].splitlines():
        row = line.split('|'); require(len(row) >= 4, 'Malformed actual queue row')
        if 'cross_model_llama_replication_20261116' in row[3] or row[1].startswith('cmllama'):
            require(row[0].isdigit() and row[0] in known and not known[row[0]][0]['terminal'], 'Unreconciled actual Llama queue parent')
    actual = projection_output(parent['resource_projection_output'],parent['resource_projection_input'],module,current)
    for field in ('completed_work_keys','settled_GPU_seconds','scheduled_full_reservations_seconds',
                  'future_remaining_work_full_reservation_seconds','total_bound_seconds','internal_cap_seconds','buffer_seconds'):
        require(parent.get(field) == actual[field], 'Parent budget aggregate differs from exact recomputation: '+field)
    require(parent.get('full33_parent_limits_seconds') == actual['parent_limits_seconds'], 'Full33 reservations changed')
    full = actual['parent_limits_seconds'][budget_work_key(args)]
    require(parent.get('new_parent_full_limit_seconds') == full, 'New complete parent limit changed')
    if static:
        require(not os.environ.get('SLURM_JOB_ID') and parent.get('current_job_id') is None
            and parent.get('current_parent_accounting') is None, 'Static validation invented an allocated job')
    else:
        job = os.environ.get('SLURM_JOB_ID')
        require(job and parent.get('current_job_id') == job and job in known and known[job][2] is not None
            and known[job][2]['work_key'] == budget_work_key(args), 'Current actual parent/intent missing')
        observed = parent_observation(parent['current_parent_accounting'],job)
        require(observed['state'] == 'RUNNING' and observed['limit_seconds'] == full,
            'Actual current parent is not RUNNING with complete measured limit')
    return {**actual,'new_parent_full_limit_seconds':full,'static_validation_only':static}



def contract_template():
    return {'schema':'llama-formal-worker-contract-v1','admission_schema':'llama-formal-admission-v1',
        'receipt_schema':'llama-formal-worker-receipt-v1','scope':'O5_O7_nine_models','seeds':list(SEEDS),'arms':list(ARMS),
        'training':{'models':9,'updates_per_model':1024,'presentations_per_model':4096},
        'O5':{'queries':61440,'candidate_sequences':184320},'O7':{'natural_outputs':2292,'old_readouts':2292},
        'runtime_ready':False,'actual_gates_required':['full_Llama_CPU_PASS','four_actual_pilot_processes_and_independent_review',
          'actual_measured_complete_resource_projection','all_nine_training_for_O5_and_O7'],
        'O7_does_not_wait_for_O5_or_full18944_collection':True,
        'final_analysis_still_requires_full1024_full18944_and_all_raw':True,
        'main_dispatch_allowed_by_this_contract':False}



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-contract", action="store_true")
    parser.add_argument("--validate-admission-only", action="store_true")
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
        if args.validate_admission_only:
            require(not os.environ.get("SLURM_JOB_ID") and not os.environ.get("SLURM_JOBID"), "Static CPU check cannot occupy Slurm")
            gate = validate_admission(args)
            require("torch" not in sys.modules or not sys.modules["torch"].cuda.is_initialized(), "Static check initialized CUDA")
            write(args.output / "receipt.json", {"schema":"llama-formal-static-admission-receipt-v1","passed":True,
                "admission_sha256":args.admission_sha,"worker_sha256":sha(__file__),"CUDA_initialized":False,
                "GPU_used":False,"model_weights_loaded":False,"allocated_GPU_seconds":None,"allocated_CPU_seconds":None,
                "actual_parent_clock_checked":False,"full_measured_static_projection_checked":True,
                "wall_seconds_observed":time.monotonic()-started,"main_dispatch_allowed_by_this_receipt_alone":False})
            return 0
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
        core = module_from_pin("formal_Llama_frozen_core", Path(__file__).with_name("llama_runtime_core.py"))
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
    receipt = {"schema": "llama-formal-worker-receipt-v1", **intent, "passed": passed, "result": result,
        "worker_sha256": sha(__file__),
        "failure": failure, "completed_utc": utc(), "wall_seconds_observed": time.monotonic() - started,
        "process_CPU_seconds_observed": time.process_time() - cpu_started,
        "allocated_GPU_seconds": None, "allocated_CPU_seconds": None, "Slurm_parent_reconciliation_required": True,
        "artifact_manifest_sha256": sha(args.output / "artifact_manifest.json"), "controller_ledger_mutated": False,
        "O7_implemented_or_passed": False}
    write(args.output / "receipt.json", receipt)
    return 0 if passed else 2

if __name__ == "__main__":
    raise SystemExit(main())
