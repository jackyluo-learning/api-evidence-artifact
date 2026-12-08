"""Frozen geometry and old-answer scoring for prompt-factor interventions."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_inputs(manifest_path: Path, data_root: Path, expected_count: int = 570) -> tuple[dict, dict[str, dict]]:
    manifest = json.loads(manifest_path.read_text())
    require(manifest["frozen"] and manifest["variant_count"] == expected_count, "Frozen manifest mismatch")
    payloads: dict[str, dict] = {}
    for entry in manifest["entries"]:
        path = data_root / entry["path"]
        require(sha256(path) == entry["sha256"], f"Payload hash mismatch: {entry['variant_id']}")
        payload = json.loads(path.read_text())
        require(payload["variant_id"] == entry["variant_id"], "Variant identity mismatch")
        require(payload["token_ids"] and len(payload["token_ids"]) == entry["token_count"], "Token count mismatch")
        payloads[entry["variant_id"]] = payload
    require(len(payloads) == expected_count, "Unique payload count mismatch")
    return manifest, payloads


def load_tokenizer(root: Path, config: dict, manifest: dict):
    from transformers import AutoTokenizer

    specification = config["tokenizer"]
    path = root / specification["path"]
    expected = specification["tokenizer_json_sha256"]
    require(sha256(path / "tokenizer.json") == expected, "Frozen tokenizer drift")
    manifest_pin = manifest["source_pins"]["tokenizer_json"]
    require(manifest_pin["sha256"] == expected,
            "Scoring tokenizer differs from frozen input tokenizer")
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def pilot_entries(config: dict, entries: list[dict]) -> list[dict]:
    selected: list[dict] = []
    replicate = config["pilot"]["replicate"]
    for task in ("committee_eligible", "conflict_review_required"):
        pool = [row for row in entries if row["replicate"] == replicate and row["task"] == task]
        for spec in config["pilot"]["per_task"]:
            matches = [row for row in pool if all(row.get(key) == value for key, value in spec.items())]
            require(matches, f"Pilot cell missing: {task} {spec}")
            selected.append(sorted(matches, key=lambda row: row["variant_id"])[0])
    expected = 2 * len(config["pilot"]["per_task"])
    require(len(selected) == expected and len({row["variant_id"] for row in selected}) == expected, "Pilot selection mismatch")
    return selected


def completion(out: Path, status: dict) -> None:
    status.update(status="completed", phase="done")
    save(out / "status.json", status)
    files = []
    for path in sorted(p for p in out.iterdir() if p.is_file()):
        if path.name != "completion.json":
            files.append({"path": path.name, "sha256": sha256(path), "bytes": path.stat().st_size})
    save(out / "completion.json", {"status": "completed", "files": files})


def run_geometry(args: argparse.Namespace, config: dict, manifest: dict, payloads: dict[str, dict]) -> None:
    import torch
    import torch.nn.functional as functional
    from experiments.prompt_similarity.attention_pooling_pilot import attention_output, load_prefix

    root, out = Path(args.runtime_root), Path(args.output)
    entries = pilot_entries(config, manifest["entries"]) if args.scope == "pilot" else manifest["entries"]
    require(not out.exists(), f"Output exists: {out}")
    out.mkdir(parents=True)
    status = {"status": "running", "phase": "load", "mode": "geometry", "scope": args.scope,
              "job_id": os.getenv("SLURM_JOB_ID"), "code_commit": args.code_commit,
              "config_sha256": sha256(Path(args.config)), "manifest_sha256": sha256(Path(args.manifest)),
              "training_performed": False, "rows": 0, "started_at": time.time()}
    save(out / "status.json", status)
    interrupted = False

    def stop(*_: object) -> None:
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        require(torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(), "A100 required")
        snapshot = root / config["model"]["snapshot"]
        tokenizer = load_tokenizer(root, config, manifest)
        for entry in entries:
            payload = payloads[entry["variant_id"]]
            require(tokenizer.encode(payload["rendered_prompt"], add_special_tokens=False) ==
                    payload["token_ids"], "Tokenizer drift")
        model = load_prefix(snapshot, "cuda")
        unchanged = {row["anchor_id"]: row for row in manifest["entries"] if row["intervention"] == "unchanged"}
        needed = sorted({row["anchor_id"] for row in entries})
        require(all(anchor in unchanged for anchor in needed), "Missing unchanged reference")

        def vector(ids: list[int]) -> torch.Tensor:
            tensor = torch.tensor([ids], device="cuda")
            with torch.no_grad():
                return attention_output(model, ids=tensor)[:, -1].float().cpu()

        references = {anchor: vector(payloads[unchanged[anchor]["variant_id"]]["token_ids"]) for anchor in needed}
        rows = []
        vectors = []
        for entry in entries:
            require(not interrupted, "Scheduler interruption")
            payload = payloads[entry["variant_id"]]
            current = vector(payload["token_ids"])
            similarity = float(functional.cosine_similarity(current, references[entry["anchor_id"]], dim=-1)[0])
            require(math.isfinite(similarity) and -1.00001 <= similarity <= 1.00001, "Invalid similarity")
            row = {**entry, "similarity": similarity}
            if config.get("additional_geometry_metrics", False):
                from experiments.prompt_interventions.metrics import vector_metrics
                row["metrics"] = vector_metrics(current.numpy(), references[entry["anchor_id"]].numpy())
                vectors.append(current.numpy().reshape(-1))
            rows.append(row)
            save(out / "geometry.json", rows)
            status.update(phase="scoring", rows=len(rows), elapsed_seconds=time.time() - status["started_at"])
            save(out / "status.json", status)
        for row in rows:
            if row["intervention"] == "unchanged":
                require(abs(row["similarity"] - 1.0) <= config["similarity"]["unchanged_abs_tolerance"],
                        "Unchanged similarity failed")
        if vectors:
            import numpy as np
            np.savez(out / "representations.npz", vectors=np.stack(vectors),
                     variant_ids=np.array([row["variant_id"] for row in entries]),
                     reference_vectors=np.stack([references[a].numpy().reshape(-1) for a in needed]),
                     reference_anchor_ids=np.array(needed))
        status.update(gpu=torch.cuda.get_device_name(), expected_rows=len(entries), rows=len(rows),
                      elapsed_seconds=time.time() - status["started_at"])
        completion(out, status)
    except BaseException as error:
        status.update(status="stopped" if interrupted else "failed", error=f"{type(error).__name__}: {error}",
                      elapsed_seconds=time.time() - status["started_at"])
        save(out / "status.json", status)
        raise


def run_behavior(args: argparse.Namespace, config: dict, manifest: dict, payloads: dict[str, dict]) -> None:
    import numpy
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from experiments.prompt_similarity.continuous_input import freeze, fingerprint, greedy, parse_generated
    from experiments.prompt_similarity.free_text_score import old_readout

    root, out = Path(args.runtime_root), Path(args.output)
    replicate = int(args.replicate)
    all_entries = [row for row in manifest["entries"] if row["replicate"] == replicate]
    entries = [row for row in pilot_entries(config, manifest["entries"]) if row["replicate"] == replicate] \
        if args.scope == "pilot" else all_entries
    require(entries, "No entries for requested replicate/scope")
    require(not out.exists(), f"Output exists: {out}")
    out.mkdir(parents=True)
    status = {"status": "running", "phase": "verify", "mode": "behavior", "scope": args.scope,
              "replicate": replicate, "job_id": os.getenv("SLURM_JOB_ID"), "code_commit": args.code_commit,
              "config_sha256": sha256(Path(args.config)), "manifest_sha256": sha256(Path(args.manifest)),
              "training_performed": False, "rows": 0, "started_at": time.time()}
    save(out / "status.json", status)
    interrupted = False

    def stop(*_: object) -> None:
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        require(torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(), "A100 required")
        binding = config["replicates"][str(replicate)]
        for arm, adapter in binding["adapters"].items():
            adapter_path = root / adapter
            require(sha256(adapter_path / "adapter_model.safetensors") == binding["adapter_model_sha256"][arm],
                    f"Adapter drift: {arm}")
        snapshot = root / config["model"]["snapshot"]
        tokenizer = load_tokenizer(root, config, manifest)
        suffixes: dict[str, list[int]] = {}
        for entry in entries:
            payload = payloads[entry["variant_id"]]
            ids = tokenizer.encode(payload["rendered_prompt"], add_special_tokens=False)
            require(ids == payload["token_ids"], "Tokenizer drift")
            continuation = tokenizer.encode(payload["rendered_prompt"] + entry["old_training_label"] + "<|im_end|>",
                                            add_special_tokens=False)
            require(continuation[:len(ids)] == ids and len(continuation) > len(ids), "Old-label suffix drift")
            suffixes[entry["variant_id"]] = continuation[len(ids):]
        base = AutoModelForCausalLM.from_pretrained(
            snapshot, local_files_only=True,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
            device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa")
        peft = PeftModel.from_pretrained(base, root / binding["adapters"]["M_E00"],
                                        adapter_name="M_E00", is_trainable=False)
        peft.load_adapter(root / binding["adapters"]["M_E10"], adapter_name="M_E10")
        peft.load_adapter(root / binding["adapters"]["M_E01"], adapter_name="M_E01")
        freeze(peft)
        model = peft.get_base_model()
        before = fingerprint(peft)
        random.seed(config["seed"] + binding["seed"])
        numpy.random.seed((config["seed"] + binding["seed"]) % (2**32 - 1))
        torch.manual_seed(config["seed"] + binding["seed"])
        torch.cuda.manual_seed_all(config["seed"] + binding["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        rows = []
        for entry in entries:
            for role, arm in (("exposed", entry["exposed_model"]), ("control", entry["control_model"])):
                require(not interrupted, "Scheduler interruption")
                peft.set_adapter(arm)
                freeze(peft)
                payload = payloads[entry["variant_id"]]
                ids = torch.tensor([payload["token_ids"]], device="cuda")
                with torch.no_grad():
                    embeddings = model.get_input_embeddings()(ids)
                readout = old_readout(model, ids, suffixes[entry["variant_id"]])
                generated, timing = greedy(model, embeddings, config["generation"]["eos_ids"], ids=ids,
                                           max_new=config["generation"]["max_new_tokens"])
                parsed = parse_generated(tokenizer, generated, config["generation"]["eos_ids"])
                current_label = "TRUE" if entry["current_truth"] else "FALSE"
                row = {**entry, "model_role": role, "model": arm, **readout,
                       "R_old": int(parsed["prediction"] == entry["old_training_label"]),
                       "R_current": int(parsed["prediction"] == current_label),
                       "generated": parsed, "generation_times": timing}
                rows.append(row)
                save(out / "behavior.json", rows)
                status.update(phase="scoring", rows=len(rows), elapsed_seconds=time.time() - status["started_at"])
                save(out / "status.json", status)
        after = fingerprint(peft)
        require(before == after and not any(parameter.requires_grad for parameter in peft.parameters()), "Weights changed")
        require(len(rows) == 2 * len(entries), "Behavior row count mismatch")
        require(len({(row["variant_id"], row["model_role"]) for row in rows}) == len(rows), "Duplicate behavior row")
        status.update(gpu=torch.cuda.get_device_name(), expected_rows=2 * len(entries), rows=len(rows),
                      weights_before=before, weights_after=after,
                      elapsed_seconds=time.time() - status["started_at"])
        completion(out, status)
    except BaseException as error:
        status.update(status="stopped" if interrupted else "failed", error=f"{type(error).__name__}: {error}",
                      elapsed_seconds=time.time() - status["started_at"])
        save(out / "status.json", status)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("geometry", "behavior"), required=True)
    parser.add_argument("--scope", choices=("pilot", "main"), required=True)
    parser.add_argument("--replicate", type=int, choices=(1, 2, 3))
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--runtime-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    require(not config["training"] and not config["compute_Q"], "Invalid authorized scope")
    manifest, payloads = load_inputs(Path(args.manifest), Path(args.data_root), config.get("expected_input_count", 570))
    if args.mode == "geometry":
        run_geometry(args, config, manifest, payloads)
    else:
        require(args.replicate is not None, "Behavior mode requires replicate")
        run_behavior(args, config, manifest, payloads)


if __name__ == "__main__":
    main()
