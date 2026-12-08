#!/usr/bin/env python3
"""CPU-only Gemma native audit; no weights, CUDA initialization or network.

Reuse only the pinned, model-independent O5/O7 audit implementation. The Llama
CLI, encoder, static inventory, metadata and model-specific PASS are not reused.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback
from typing import Any


STUDY_ROOT = Path(__file__).resolve().parents[1]
SHARED_PATH = Path(__file__).with_name("compatibility_cpu.py")
SHARED_SHA = "b58aefd896c1f1d4fe5b30a8ef8f50fd0d4e9de3921b96f5ace2645ee6b26c42"
if hashlib.sha256(SHARED_PATH.read_bytes()).hexdigest() != SHARED_SHA:
    raise RuntimeError("Pinned model-independent audit source changed; refuse import")
SPEC = importlib.util.spec_from_file_location("crossmodel_pinned_shared_cpu_b58a", SHARED_PATH)
shared = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = shared
SPEC.loader.exec_module(shared)

MODEL_ID = "google/gemma-3-4b-it"
MODEL_REVISION = "093f9f388b31de276ce2de164bdc2081324b9767"
MODEL_SELECTION_SHA = "2ca5948c5aa439a7ae103bbd0b5f800298af676dd6438981b631db18f5356c75"
CONFIG_RESOLUTION_TRANSFORMERS_VERSION = "5.16.1"
METADATA_SHA = {
    "config.json": "9059f680f4dbd1957f35cb44b9fdd6948f4792db7a7a35ee353ea42e68adf7ff",
    "generation_config.json": "fd9324becc53c4be610db39e13a613006f09fd6ef71a95fb6320dc33157490a3",
    "chat_template.json": "fe16baf728db49457cde32802cd7efc0ac8a7a9877dbe22fe3322b2d9dc6ccd9",
}
NativeContractError = shared.NativeContractError


@dataclass
class GemmaOptions:
    turn_end: str = "<end_of_turn>"
    max_length: int = 8192
    generation_max_new_tokens: int = 32


class GemmaEncoder:
    """Official system->first-user/model-role mapping, exact source bodies."""
    def __init__(self, tokenizer: Any, options: GemmaOptions, template: str, *, image_token_ids: tuple[int, ...] = ()):
        self.tokenizer, self.options, self.template = tokenizer, options, template
        self.image_token_ids = image_token_ids
        self.kwargs = {"chat_template": template}
        self.end_ids = shared.ids_list(tokenizer.encode(options.turn_end, add_special_tokens=False))
        if len(self.end_ids) != 1 or self.end_ids[0] == tokenizer.unk_token_id:
            raise NativeContractError("native_turn_end_not_single_known_special", end_ids=self.end_ids)
        if tokenizer.convert_tokens_to_ids(options.turn_end) != self.end_ids[0]:
            raise NativeContractError("native_turn_end_special_mapping_drift")
        if tokenizer.bos_token_id is None or not tokenizer.bos_token:
            raise NativeContractError("Gemma_native_BOS_missing")
        if shared.ids_list(tokenizer.encode(tokenizer.bos_token, add_special_tokens=False)) != [tokenizer.bos_token_id]:
            raise NativeContractError("Gemma_native_BOS_mapping_drift")

    def encode(self, system: str, user: str, *, user_length: bool = False) -> dict:
        if not isinstance(system, str) or not isinstance(user, str) or not system or not user:
            raise NativeContractError("empty_or_invalid_source_message")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prefix_text = self.tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, **self.kwargs)
        prefix = shared.ids_list(self.tokenizer.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=True, **self.kwargs))
        if prefix != shared.ids_list(self.tokenizer.encode(prefix_text, add_special_tokens=False)):
            raise NativeContractError("native_prefix_render_vs_tokenize_drift")
        expected = (self.tokenizer.bos_token + "<start_of_turn>user\n" + system + "\n\n" + user
                    + self.options.turn_end + "\n<start_of_turn>model\n")
        if prefix_text != expected:
            trimmed_expected = (self.tokenizer.bos_token + "<start_of_turn>user\n" + system + "\n\n"
                + user.strip() + self.options.turn_end + "\n<start_of_turn>model\n")
            raise NativeContractError("source_body_or_Gemma_native_mapping_not_preserved",
                source_system_sha256=hashlib.sha256(system.encode()).hexdigest(),
                source_user_sha256=hashlib.sha256(user.encode()).hexdigest(),
                native_rendered_sha256=hashlib.sha256(prefix_text.encode()).hexdigest(),
                source_user_has_edge_whitespace=user != user.strip(),
                native_equals_only_user_trimmed=prefix_text == trimmed_expected)
        if not prefix or prefix[0] != self.tokenizer.bos_token_id or prefix.count(self.tokenizer.bos_token_id) != 1:
            raise NativeContractError("Gemma_BOS_must_appear_exactly_once_at_start")
        if any(value in prefix for value in self.image_token_ids):
            raise NativeContractError("Gemma_image_special_token_in_text_only_input")
        candidates = {}
        for answer in shared.CANDIDATES:
            full_messages = messages + [{"role": "assistant", "content": answer}]
            rendered = self.tokenizer.apply_chat_template(full_messages, tokenize=False,
                add_generation_prompt=False, **self.kwargs)
            complete = shared.ids_list(self.tokenizer.apply_chat_template(full_messages, tokenize=True,
                add_generation_prompt=False, **self.kwargs))
            if not rendered.startswith(prefix_text) or complete[:len(prefix)] != prefix:
                raise NativeContractError("candidate_prefix_boundary_drift", answer=answer)
            if complete != shared.ids_list(self.tokenizer.encode(rendered, add_special_tokens=False)):
                raise NativeContractError("native_complete_render_vs_tokenize_drift", answer=answer)
            end = shared.first_sequence(complete, self.end_ids, len(prefix))
            if end < len(prefix):
                raise NativeContractError("candidate_native_turn_end_missing", answer=answer)
            suffix = complete[len(prefix):end + len(self.end_ids)]
            decoded = self.tokenizer.decode(complete[len(prefix):end], skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False)
            post_end = self.tokenizer.decode(complete[end + len(self.end_ids):], skip_special_tokens=False,
                                             clean_up_tokenization_spaces=False)
            if decoded != answer:
                raise NativeContractError("candidate_supervised_label_drift", answer=answer, decoded=decoded)
            if post_end.strip() or rendered[len(prefix_text):] != answer + self.options.turn_end + post_end:
                raise NativeContractError("candidate_completion_text_contract", answer=answer)
            score_ids = complete[:end + len(self.end_ids)]
            labels = [-100] * len(prefix) + suffix
            if len(labels) != len(score_ids) or labels[len(prefix):] != suffix:
                raise NativeContractError("loss_mask_boundary_drift", answer=answer)
            candidates[answer] = {"suffix_ids": suffix, "full_length": len(score_ids),
                "prefix_length": len(prefix), "supervised_tokens": len(suffix),
                "full_ids_sha256": shared.digest(score_ids), "labels_sha256": shared.digest(labels),
                "rendered_complete_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                "excluded_post_end_tokens": len(complete) - len(score_ids)}
        return {"input_key": shared.digest([system, user]),
            "source_system_sha256": hashlib.sha256(system.encode()).hexdigest(),
            "source_user_sha256": hashlib.sha256(user.encode()).hexdigest(),
            "rendered_prefix": prefix_text, "rendered_prefix_sha256": hashlib.sha256(prefix_text.encode()).hexdigest(),
            "prefix_ids": prefix, "prefix_ids_sha256": shared.digest(prefix), "prefix_length": len(prefix),
            "system_template_metadata_prefix": "", "candidates": candidates,
            "native_role_mapping": "system + two newlines + exact user inside first user turn; assistant -> model",
            "user_token_count": len(shared.ids_list(self.tokenizer.encode(user, add_special_tokens=False))) if user_length else None}


def module_config_inventory(raw: dict, resolved: dict) -> dict:
    if raw.get("model_type") != "gemma3" or raw.get("architectures") != ["Gemma3ForConditionalGeneration"]:
        raise NativeContractError("Gemma_full_checkpoint_class_or_type_drift")
    text = resolved.get("text_config", {})
    required = ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
                "num_key_value_heads", "head_dim", "vocab_size", "max_position_embeddings")
    if text.get("model_type") != "gemma3_text" or any(k not in text for k in required):
        raise NativeContractError("incomplete_resolved_Gemma_text_config", required=list(required))
    raw_text = raw.get("text_config", {})
    if any(text.get(k) != v for k, v in raw_text.items() if k in required):
        raise NativeContractError("Gemma_explicit_raw_text_config_resolution_drift")
    if (text["num_hidden_layers"], text["hidden_size"], text["intermediate_size"], text.get("sliding_window")) != (34, 2560, 10240, 1024):
        raise NativeContractError("Gemma_official_explicit_text_dimensions_drift")
    n, hidden, intermediate = text["num_hidden_layers"], text["hidden_size"], text["intermediate_size"]
    heads, kv, hd = text["num_attention_heads"], text["num_key_value_heads"], text["head_dim"]
    if not all(type(text[k]) is int and text[k] > 0 for k in required) or n < 8 or heads % kv or text["max_position_embeddings"] < 8192:
        raise NativeContractError("Gemma_resolved_dimension_or_context_gate")
    # Gemma head_dim must be read explicitly; hidden_size/heads is NOT its head_dim.
    dims = {"q_proj": (hidden, heads * hd), "k_proj": (hidden, kv * hd),
            "v_proj": (hidden, kv * hd), "o_proj": (heads * hd, hidden),
            "gate_proj": (hidden, intermediate), "up_proj": (hidden, intermediate),
            "down_proj": (intermediate, hidden)}
    modules = []
    for layer in range(n - 8, n):
        for name, (input_dim, output_dim) in dims.items():
            block = "self_attn" if name in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            modules.append({"name": f"model.language_model.layers.{layer}.{block}.{name}",
                "in_features": input_dim, "out_features": output_dim, "lora_rank": 8,
                "lora_trainable_parameters": 8 * (input_dim + output_dim)})
    return {"num_hidden_layers": n, "last_eight_layers": list(range(n - 8, n)), "layer_fraction": 8 / n,
        "modules": modules, "scope": "text decoder only; never vision tower or multimodal projector",
        "resolved_fields_absent_from_raw_text_config": [k for k in required if k not in raw_text],
        "static_expected_lora_parameters": sum(x["lora_trainable_parameters"] for x in modules),
        "actual_loaded_weight_modules_checked": False, "runtime_module_and_frozen_base_check_still_required": True}


def run_cli(args: argparse.Namespace) -> int:
    output = shared.create_output(Path(args.output))
    failures = shared.Failures(output / "failures.jsonl")
    audit = None
    started = time.monotonic()
    initial = shared.receipt_cuda_state()
    repo = Path(args.repo_root).expanduser().resolve()
    receipt = {"schema": "crossmodel_Gemma_cpu_native_compatibility_v1", "passed": False,
        "dispatch_allowed_by_this_receipt_alone": False, "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID, "model_revision": args.revision, "design_sha256": shared.DESIGN_SHA,
        "model_selection_sha256": args.model_selection_sha, "source_sha256": shared.sha_file(Path(__file__)),
        "shared_model_independent_source_sha256": SHARED_SHA, "source_repository_root": str(repo),
        "initial_CUDA_state": initial, "packages": shared.package_versions(),
        "model_weights_loaded": False, "network_requested": False}
    shared.write_json(output / "intent.json", {**receipt, "argv": sys.argv})
    def execute() -> int:
        nonlocal audit
        if args.revision != MODEL_REVISION or args.model_selection_sha != MODEL_SELECTION_SHA:
            raise NativeContractError("Gemma_revision_or_model_selection_pin_mismatch")
        if initial.get("state_observation_failed") or initial["CUDA_initialized"]:
            raise NativeContractError("CUDA_initial_state_not_uninitialized", state=initial)
        if receipt["packages"].get("transformers") != CONFIG_RESOLUTION_TRANSFORMERS_VERSION:
            raise NativeContractError("Gemma_config_resolution_environment_version_drift",
                expected=CONFIG_RESOLUTION_TRANSFORMERS_VERSION,
                actual=receipt["packages"].get("transformers"))
        if not Path(args.repo_root).expanduser().is_absolute() or not repo.is_dir():
            raise NativeContractError("source_repository_root_must_be_existing_absolute_directory")
        for path, expected in ((STUDY_ROOT / "design.md", shared.DESIGN_SHA),
            (STUDY_ROOT / "model_selection_gemma_v1.md", MODEL_SELECTION_SHA), (SHARED_PATH, SHARED_SHA)):
            failures.check(shared.sha_file(path) == expected, "approved_source_or_contract_SHA_drift",
                           {"path": str(path)}, expected=expected, actual=shared.sha_file(path))
        inputs = shared.verify_original_inputs(repo, failures, output)
        if failures.total:
            receipt["stopped_before_tokenizer_load"] = True
            return 2
        snapshot = Path(args.tokenizer_path).expanduser().resolve()
        if not snapshot.is_dir():
            raise NativeContractError("official_local_Gemma_snapshot_missing")
        source_files = []
        for name in ("config.json", "generation_config.json", "chat_template.json", "tokenizer_config.json",
                     "tokenizer.json", "tokenizer.model", "special_tokens_map.json", "added_tokens.json",
                     "processor_config.json", "preprocessor_config.json"):
            path = snapshot / name
            if path.is_file():
                sha = shared.sha_file(path)
                source_files.append({"name": name, "bytes": path.stat().st_size, "sha256": sha})
                if name in METADATA_SHA:
                    failures.check(sha == METADATA_SHA[name], "Gemma_original_metadata_SHA", {"name": name}, expected=METADATA_SHA[name], actual=sha)
            elif name in METADATA_SHA:
                failures.add("Gemma_required_metadata_missing", {"name": name})
        if failures.total:
            return 2
        if "/snapshots/" in str(snapshot) and snapshot.name != MODEL_REVISION:
            raise NativeContractError("snapshot_path_revision_mismatch")
        raw = json.loads((snapshot / "config.json").read_text())
        generation = json.loads((snapshot / "generation_config.json").read_text())
        template = json.loads((snapshot / "chat_template.json").read_text())["chat_template"]
        shared.cuda_state()
        from transformers import AutoConfig, AutoTokenizer
        shared.cuda_state()
        resolved_object = AutoConfig.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False)
        resolved = resolved_object.to_dict()
        modules = module_config_inventory(raw, resolved)
        config_class_module = sys.modules[type(resolved_object).__module__]
        config_source_path = Path(config_class_module.__file__).resolve()
        shared.write_json(output / "resolved_model_config.json", {"raw_config_sha256": METADATA_SHA["config.json"],
            "resolved_config": resolved, "resolved_config_semantic_sha256": shared.digest(resolved),
            "resolution": "official raw config + installed pinned Transformers AutoConfig defaults; no weights",
            "config_class": type(resolved_object).__name__,
            "config_class_source_path": str(config_source_path), "config_class_source_sha256": shared.sha_file(config_source_path),
            "raw_text_explicit_keys": sorted(raw["text_config"]), "static_text_modules": modules})
        tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False, use_fast=True)
        shared.cuda_state()
        if not tokenizer.is_fast or tokenizer.eos_token_id is None or tokenizer.eos_token_id == tokenizer.unk_token_id:
            raise NativeContractError("Gemma_native_fast_tokenizer_or_EOS_missing")
        official_padding = {"generation_pad_id": generation.get("pad_token_id"), "tokenizer_pad_id": tokenizer.pad_token_id}
        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.eos_token
        if tokenizer.pad_token_id != tokenizer.eos_token_id:
            raise NativeContractError("Gemma_candidate_pad_must_equal_native_EOS")
        image_ids = tuple(raw[k] for k in ("boi_token_index", "eoi_token_index", "image_token_index") if k in raw)
        encoder = GemmaEncoder(tokenizer, GemmaOptions(), template, image_token_ids=image_ids)
        if (generation.get("bos_token_id"), generation.get("eos_token_id"), generation.get("pad_token_id")) != (2, [1, 106], 0):
            raise NativeContractError("Gemma_official_special_ID_contract_drift")
        if tokenizer.bos_token_id != 2 or tokenizer.eos_token_id != 1 or encoder.end_ids != [106]:
            raise NativeContractError("Gemma_native_tokenizer_special_ID_drift")
        contract = {"snapshot": str(snapshot), "snapshot_read_files": source_files,
            "official_origin_and_license_require_parent_release_receipt": True,
            "native_chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
            "explicit_official_template_argument": True, "no_date_or_Llama_template_arguments": True,
            "native_role_mapping": "source system + two newlines + source user inside first user; assistant -> model",
            "turn_end_string": "<end_of_turn>", "turn_end_ids": encoder.end_ids,
            "official_generation_stop_ids": generation["eos_token_id"],
            "official_generation_stop_strings": [tokenizer.convert_ids_to_tokens(x) for x in generation["eos_token_id"]],
            "native_bos_id": tokenizer.bos_token_id, "native_eos_id": tokenizer.eos_token_id,
            "native_eos_string": tokenizer.eos_token, "official_padding_metadata": official_padding,
            "effective_candidate_padding": "pad=eos, left, masked, explicit position IDs in runner",
            "effective_candidate_pad_id": tokenizer.pad_token_id,
            "official_generation_do_sample": generation.get("do_sample"),
            "effective_O7_generation": {"do_sample": False, "algorithm": "original custom greedy", "max_new_tokens": 32, "use_cache": True},
            "model_config_static_modules": modules, "text_only_pixel_values": None,
            "forbidden_image_special_token_ids": list(image_ids),
            "no_model_weights_or_embedding_values_read": True}
        shared.write_json(output / "native_interface_contract.json", contract)
        renderer, base = shared.load_pinned_reference_renderer(repo, failures, output)
        audit = shared.TokenAudit(encoder, failures, output)
        receipt["token_inventory"] = audit.run(Path(inputs["O5_data_root"]), inputs["o7_union"], renderer, base)
        shared.cuda_state()
        receipt["native_interface_contract_sha256"] = shared.sha_file(output / "native_interface_contract.json")
        receipt["passed"] = failures.total == 0
        return 0 if receipt["passed"] else 2
    code = 1
    try:
        code = execute()
    except NativeContractError as exc:
        failures.add(exc.gate, {}, **exc.details)
        receipt["fatal_contract_gate"] = exc.gate
        code = 2
    except Exception as exc:
        failures.add("unexpected_cpu_audit_error", {}, type=type(exc).__name__, message=str(exc))
        with (output / "fatal_traceback.txt").open("x", encoding="utf-8") as stream:
            traceback.print_exc(file=stream)
        receipt["fatal_error"] = {"type": type(exc).__name__, "message": str(exc)}
        code = 1
    finally:
        if audit is not None:
            audit.close()
        receipt["final_CUDA_state"] = shared.receipt_cuda_state()
        final = receipt["final_CUDA_state"]
        if final.get("state_observation_failed") or final["CUDA_initialized"]:
            failures.add("CUDA_final_state_not_uninitialized", {"phase": "final_receipt"}, state=final)
        if failures.total:
            receipt["passed"] = False
        receipt["failure_count"], receipt["failures_by_gate"] = failures.total, dict(failures.counts)
        failures.close()
        receipt["wall_clock_seconds"] = time.monotonic() - started
        receipt["further_runtime_gates_required"] = ["official_snapshot_origin_and_license", "actual_loaded_text_LoRA_only_and_base_freeze",
            "no_vision_forward", "NF4_bf16_SDPA", "pilot_numerical", "same_pin_replay", "checkpoint_cold_restore", "budget_and_dispatch_admission"]
        shared.write_json(output / "compatibility_receipt.json", receipt)
        manifest = [{"path": p.name, "bytes": p.stat().st_size, "sha256": shared.sha_file(p)}
                    for p in sorted(output.iterdir()) if p.is_file()]
        shared.write_json(output / "artifact_manifest.json", {"files": manifest, "self_excluded": True})
        print(json.dumps({"passed": receipt["passed"], "failure_count": failures.total,
            "failures_by_gate": dict(failures.counts), "output": str(output),
            "CUDA_initialized": final["CUDA_initialized"]}), flush=True)
    return 2 if code == 0 and not receipt["passed"] else code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--model-selection-sha", required=True)
    parser.add_argument("--repo-root", default=str(shared.REPO_ROOT))
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.revision != MODEL_REVISION or args.model_selection_sha != MODEL_SELECTION_SHA:
        parser.error("This study fixes the Gemma revision and model-selection supplement SHA; another pin needs review")
    return run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
