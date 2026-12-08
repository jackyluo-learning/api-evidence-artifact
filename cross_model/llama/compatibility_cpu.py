#!/usr/bin/env python3
"""Read-only Llama native-token audit of the frozen O5/O7 source messages.

No model weights, CUDA availability probe, preparation/generation, network call or
GPU dispatch is permitted here.  Importing this module uses the stdlib only.  The
CLI imports AutoTokenizer lazily with local_files_only=True/trust_remote_code=False.
Every derived file goes to a new, exclusive directory inside this study.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
from typing import Any


STUDY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = STUDY_ROOT.parents[3]
MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
MODEL_REVISION = "0cb88a4f764b7a12671c53f0838cd831a0843b95"
PREDECESSOR_SOURCE_SHA = "b58aefd896c1f1d4fe5b30a8ef8f50fd0d4e9de3921b96f5ace2645ee6b26c42"
O5_MANIFEST = "artifacts/exposure_evidence_20261004/data/manifest.json"
O5_SHA = "9a07b298a80c685880e6a2c3f45e1f20dbfee87ec9c4fe42cf608ea16da53b3a"
O7_MANIFESTS = (
    ("artifacts/prompt_factor_interventions_20261023/cpu-v3/manifest.json",
     "f0e3016f72b88f44580d4867fd4fd36b39a0d86dc08920e536bb363f4b1c527a", 570),
    ("artifacts/prompt_factor_interventions_20261023/combined-extensions-cpu-v1/manifest.json",
     "71342eb07e5a5f5dc8b376465fc2c7bc05b84272f77a62db025d792d52ad3864", 840),
)
O7_SEMANTIC_SHA = "be85c7e22bd9616820e858ea03e7922fe30b7f289ce511005e3b5833ff793bac"
BASE_CONFIG = ".ai/research/archive/exposure_evidence_20261004/configs/base.json"
RENDER_SOURCE_PINS = {
    BASE_CONFIG: "1fb9e9cc9870c07a86692b2a0ef560f0656e826c404b9171255527dc1a4abed3",
    "experiments/exposure_evidence/views.py": "6141c183f0c5d020b4bf6ed36020f71ec8be456ef7a1996850aa1480386919c4",
    "experiments/exposure_evidence/data.py": "dcc9c86540de578a546b82c4a91fce91010fcadd39848191a93dc347cf722540",
    "experiments/exposure_evidence/common.py": "a675137041a458b09d9351fbdae4c389c8c1203c17dd7f7653e5aa5318bae0e4",
    "experiments/relational_schema/domain.py": "02527af0c109db38883ac0720906f72aca7d910619b856f0e8c7c3acd514874c",
    "experiments/relational_schema/common.py": "439e907c0dc4f51b80f12b820dc12238ac3b6bf6ad67dd7a5b1772fda022965e",
}
CANDIDATES = ("TRUE", "FALSE", "UNKNOWN")
ARMS = ("M_E00", "M_E10", "M_E01")
TASKS = ("committee_eligible", "conflict_review_required")
ID_RE = re.compile(r"(?:app|cand|job|rev|asg|review|req|crd|aff|hold|snap)_\d{12}")
SEMANTIC_FIELDS = (
    "variant_id", "replicate", "anchor_id", "family_id", "task", "system", "user",
    "old_truth", "current_truth", "truth_relation", "intervention", "level",
    "exposed_model", "control_model",
)


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    # Only new artifacts in our exclusively-created output directory call this.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def json_rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for ordinal, line in enumerate(stream):
            if not line.strip():
                raise ValueError(f"Blank source JSONL row: {path}:{ordinal + 1}")
            yield ordinal, json.loads(line)


def contained(parent: Path, relative: str) -> Path:
    item = Path(relative)
    if item.is_absolute() or ".." in item.parts:
        raise ValueError(f"Unsafe manifest path: {relative}")
    result = (parent / item).resolve()
    result.relative_to(parent.resolve())
    return result


def create_output(path: Path, study_root: Path = STUDY_ROOT) -> Path:
    path = path.expanduser().absolute()
    resolved = path.resolve()
    resolved.relative_to(study_root.resolve())
    if resolved == study_root.resolve():
        raise ValueError("Output must be a new child directory, not the study root")
    # O_EXCL semantics for the directory; never reuse/overwrite a previous attempt.
    resolved.mkdir(parents=False, exist_ok=False)
    return resolved


def cuda_state(assert_uninitialized: bool = True) -> dict:
    torch = sys.modules.get("torch")
    initialized = bool(torch is not None and torch.cuda.is_initialized())
    if initialized and assert_uninitialized:
        raise RuntimeError("CPU audit rejected: CUDA is already initialized")
    return {"torch_library_imported": torch is not None,
            "torch_version": getattr(torch, "__version__", None),
            "CUDA_initialized": initialized,
            "cuda_availability_queried": False,
            "model_weights_loaded": False}


def receipt_cuda_state() -> dict:
    """A state-observation failure must not prevent the failure receipt."""
    try:
        return cuda_state(assert_uninitialized=False)
    except Exception as exc:
        return {"torch_library_imported": "torch" in sys.modules,
                "CUDA_initialized": None, "state_observation_failed": True,
                "state_observation_error": {"type": type(exc).__name__, "message": str(exc)},
                "cuda_availability_queried": False, "model_weights_loaded": False}


class Failures:
    """Preserve every expected gate failure; do not stop at the first mismatch."""
    def __init__(self, path: Path):
        self.stream = path.open("x", encoding="utf-8")
        self.counts: Counter = Counter()
        self.total = 0

    def add(self, gate: str, context: dict, **details: Any) -> None:
        self.total += 1
        self.counts[gate] += 1
        self.stream.write(json.dumps({"gate": gate, "context": context,
                                      "details": details}, ensure_ascii=False) + "\n")
        self.stream.flush()

    def check(self, condition: bool, gate: str, context: dict, **details: Any) -> bool:
        if not condition:
            self.add(gate, context, **details)
        return bool(condition)

    def close(self) -> None:
        self.stream.close()


class NativeContractError(ValueError):
    def __init__(self, gate: str, **details: Any):
        super().__init__(gate)
        self.gate, self.details = gate, details


def ids_list(value: Any) -> list[int]:
    if hasattr(value, "input_ids"):
        value = value.input_ids
    elif isinstance(value, dict):
        value = value["input_ids"]
    if not isinstance(value, (list, tuple)) or not all(type(x) is int and x >= 0 for x in value):
        raise NativeContractError("non_integer_native_token_ids")
    return list(value)


def first_sequence(sequence: list[int], subsequence: list[int], start: int) -> int:
    for index in range(start, len(sequence) - len(subsequence) + 1):
        if sequence[index:index + len(subsequence)] == subsequence:
            return index
    return -1


def llama_body(rendered: str, role: str, turn_end: str) -> str:
    header = f"<|start_header_id|>{role}<|end_header_id|>\n\n"
    if rendered.count(header) != 1:
        raise NativeContractError("native_role_header_count", role=role,
                                  count=rendered.count(header))
    after = rendered.split(header, 1)[1]
    if turn_end not in after:
        raise NativeContractError("native_role_turn_end_missing", role=role)
    return after.split(turn_end, 1)[0]


@dataclass
class NativeOptions:
    turn_end: str = "<|eot_id|>"
    date_string: str = "26 Jul 2024"
    max_length: int = 8192
    generation_max_new_tokens: int = 32


class NativeEncoder:
    """Pure tokenization contract; may also be imported by the new native runner.

    Each encoded completion is independently rendered/tokenized, and checked
    against the generation prefix.  Returning prefix+suffix is losslessly equal
    to the original candidate_tokens end-boundary semantics, with Llama's own
    assistant turn-end instead of Qwen's im_end.
    """
    def __init__(self, tokenizer: Any, options: NativeOptions):
        self.tokenizer, self.options = tokenizer, options
        self.kwargs = {"date_string": options.date_string, "enable_thinking": False,
                       "tools": None, "tools_in_user_message": True}
        self.end_ids = ids_list(tokenizer.encode(options.turn_end, add_special_tokens=False))
        if len(self.end_ids) != 1 or self.end_ids[0] == tokenizer.unk_token_id:
            raise NativeContractError("native_turn_end_not_single_known_special",
                                      end_ids=self.end_ids)
        if tokenizer.convert_tokens_to_ids(options.turn_end) != self.end_ids[0]:
            raise NativeContractError("native_turn_end_special_mapping_drift")

    def encode(self, system: str, user: str, *, user_length: bool = False) -> dict:
        if not isinstance(system, str) or not isinstance(user, str) or not system or not user:
            raise NativeContractError("empty_or_invalid_source_message")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prefix_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self.kwargs)
        prefix = ids_list(self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, **self.kwargs))
        if prefix != ids_list(self.tokenizer.encode(prefix_text, add_special_tokens=False)):
            raise NativeContractError("native_prefix_render_vs_tokenize_drift")
        # Audit native official trim behavior explicitly; never strip source text here.
        body_system = llama_body(prefix_text, "system", self.options.turn_end)
        body_user = llama_body(prefix_text, "user", self.options.turn_end)
        if not body_system.endswith(system) or body_user != user:
            raise NativeContractError(
                "source_body_not_preserved_by_native_template",
                source_system_sha256=hashlib.sha256(system.encode()).hexdigest(),
                source_user_sha256=hashlib.sha256(user.encode()).hexdigest(),
                native_system_body_sha256=hashlib.sha256(body_system.encode()).hexdigest(),
                native_user_body_sha256=hashlib.sha256(body_user.encode()).hexdigest(),
                native_user_equals_source_strip=body_user == user.strip(),
                native_system_ends_source_strip=body_system.endswith(system.strip()),
                source_system_leading_trailing_whitespace=system != system.strip(),
                source_user_leading_trailing_whitespace=user != user.strip())
        metadata_prefix = body_system[:-len(system)]
        candidates = {}
        for answer in CANDIDATES:
            full_messages = messages + [{"role": "assistant", "content": answer}]
            rendered = self.tokenizer.apply_chat_template(
                full_messages, tokenize=False, add_generation_prompt=False, **self.kwargs)
            complete = ids_list(self.tokenizer.apply_chat_template(
                full_messages, tokenize=True, add_generation_prompt=False, **self.kwargs))
            if not rendered.startswith(prefix_text) or complete[:len(prefix)] != prefix:
                raise NativeContractError("candidate_prefix_boundary_drift", answer=answer)
            if complete != ids_list(self.tokenizer.encode(rendered, add_special_tokens=False)):
                raise NativeContractError("native_complete_render_vs_tokenize_drift", answer=answer)
            end = first_sequence(complete, self.end_ids, len(prefix))
            if end < len(prefix):
                raise NativeContractError("candidate_native_turn_end_missing", answer=answer)
            suffix = complete[len(prefix):end + len(self.end_ids)]
            decoded_answer = self.tokenizer.decode(
                complete[len(prefix):end], skip_special_tokens=False,
                clean_up_tokenization_spaces=False)
            if decoded_answer != answer:
                raise NativeContractError("candidate_supervised_label_drift", answer=answer,
                                          decoded=decoded_answer)
            post_end = self.tokenizer.decode(
                complete[end + len(self.end_ids):], skip_special_tokens=False,
                clean_up_tokenization_spaces=False)
            if post_end.strip():
                raise NativeContractError("candidate_extra_post_end_content", answer=answer,
                                          post_end=post_end)
            if rendered[len(prefix_text):] != answer + self.options.turn_end + post_end:
                raise NativeContractError("candidate_completion_text_contract", answer=answer)
            score_ids = complete[:end + len(self.end_ids)]
            loss_labels = [-100] * len(prefix) + suffix
            if len(score_ids) != len(loss_labels) or loss_labels[len(prefix):] != suffix:
                raise NativeContractError("loss_mask_boundary_drift", answer=answer)
            candidates[answer] = {
                "suffix_ids": suffix, "full_length": len(score_ids),
                "prefix_length": len(prefix), "supervised_tokens": len(suffix),
                "full_ids_sha256": digest(score_ids), "labels_sha256": digest(loss_labels),
                "rendered_complete_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                "excluded_post_end_tokens": len(complete) - len(score_ids),
            }
        return {
            "input_key": digest([system, user]), "source_system_sha256": hashlib.sha256(system.encode()).hexdigest(),
            "source_user_sha256": hashlib.sha256(user.encode()).hexdigest(),
            "rendered_prefix": prefix_text, "rendered_prefix_sha256": hashlib.sha256(prefix_text.encode()).hexdigest(),
            "prefix_ids": prefix, "prefix_ids_sha256": digest(prefix), "prefix_length": len(prefix),
            "system_template_metadata_prefix": metadata_prefix,
            "candidates": candidates,
            "user_token_count": len(ids_list(self.tokenizer.encode(user, add_special_tokens=False))) if user_length else None,
        }


def verify_original_inputs(repo: Path, failures: Failures, output: Path) -> dict:
    before = failures.total
    data_manifest = repo / O5_MANIFEST
    failures.check(sha_file(data_manifest) == O5_SHA, "O5_manifest_SHA", {}, expected=O5_SHA)
    o5 = json.loads(data_manifest.read_text())
    failures.check(len(o5["files"]) == 28 and o5["version"] == "exposure_evidence_v1",
                   "O5_manifest_schema_count", {})
    inventory = []
    for entry in o5["files"]:
        path = contained(data_manifest.parent, entry["path"])
        actual = sha_file(path) if path.is_file() else None
        size = path.stat().st_size if path.is_file() else None
        ok = failures.check(actual == entry["sha256"] and size == entry["bytes"],
                            "O5_original_payload_SHA", {"path": str(path)}, expected=entry,
                            actual_sha256=actual, actual_bytes=size)
        inventory.append({**entry, "passed": ok, "actual_sha256": actual, "actual_bytes": size})
    union = {}
    manifests = []
    for relative, expected_sha, expected_count in O7_MANIFESTS:
        path = repo / relative
        actual = sha_file(path)
        failures.check(actual == expected_sha, "O7_manifest_SHA", {"path": relative},
                       expected=expected_sha, actual=actual)
        manifest = json.loads(path.read_text())
        failures.check(len(manifest["entries"]) == expected_count,
                       "O7_manifest_entry_count", {"path": relative})
        manifests.append({"path": relative, "sha256": actual, "entries": len(manifest["entries"])})
        for entry in manifest["entries"]:
            variant = entry["variant_id"]
            if variant in union:
                failures.check(union[variant]["sha256"] == entry["sha256"],
                               "O7_duplicate_variant_SHA_drift", {"variant_id": variant})
            payload = contained(path.parent, entry["path"])
            union[variant] = {**entry, "resolved_path": str(payload)}
    failures.check(len(union) == 1146, "O7_unique_union_count", {}, actual=len(union))
    semantic_hash = hashlib.sha256()
    for variant, entry in sorted(union.items()):
        path = Path(entry["resolved_path"])
        actual = sha_file(path) if path.is_file() else None
        size = path.stat().st_size if path.is_file() else None
        if failures.check(actual == entry["sha256"] and size == entry["bytes"],
                          "O7_original_payload_SHA", {"variant_id": variant, "path": str(path)},
                          actual_sha256=actual, actual_bytes=size):
            row = json.loads(path.read_text())
            semantic_hash.update(canonical({key: row[key] for key in SEMANTIC_FIELDS}) + b"\n")
    semantic_sha = semantic_hash.hexdigest()
    failures.check(semantic_sha == O7_SEMANTIC_SHA, "O7_semantic_union_SHA", {}, actual=semantic_sha)
    receipt = {"passed": failures.total == before, "O5_manifest_sha256": O5_SHA,
               "O5_files": inventory, "O7_manifests": manifests,
               "O7_union_count": len(union), "O7_semantic_union_sha256": semantic_sha}
    write_json(output / "original_input_integrity.json", receipt)
    return {"passed": receipt["passed"], "o7_union": union,
            "O5_data_root": str(data_manifest.parent)}


def module_config_inventory(config: dict) -> dict:
    required = ("num_hidden_layers", "hidden_size", "intermediate_size",
                "num_attention_heads", "num_key_value_heads", "vocab_size")
    if config.get("model_type") != "llama" or any(key not in config for key in required):
        raise NativeContractError("unsupported_or_incomplete_model_config", required=list(required))
    n, hidden, intermediate = config["num_hidden_layers"], config["hidden_size"], config["intermediate_size"]
    head_dim = config.get("head_dim", hidden // config["num_attention_heads"])
    if n < 8 or hidden % config["num_attention_heads"] or config.get("max_position_embeddings", 0) < 8192:
        raise NativeContractError("model_config_layer_or_context_gate")
    dims = {"q_proj": (hidden, head_dim * config["num_attention_heads"]),
            "k_proj": (hidden, head_dim * config["num_key_value_heads"]),
            "v_proj": (hidden, head_dim * config["num_key_value_heads"]),
            "o_proj": (head_dim * config["num_attention_heads"], hidden),
            "gate_proj": (hidden, intermediate), "up_proj": (hidden, intermediate),
            "down_proj": (intermediate, hidden)}
    modules = []
    for layer in range(n - 8, n):
        for name, (input_dim, output_dim) in dims.items():
            block = "self_attn" if name in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            modules.append({"name": f"model.layers.{layer}.{block}.{name}", "in_features": input_dim,
                            "out_features": output_dim, "lora_rank": 8,
                            "lora_trainable_parameters": 8 * (input_dim + output_dim)})
    return {"num_hidden_layers": n, "last_eight_layers": list(range(n - 8, n)),
            "layer_fraction": 8 / n, "modules": modules,
            "static_expected_lora_parameters": sum(x["lora_trainable_parameters"] for x in modules),
            "actual_loaded_weight_modules_checked": False,
            "runtime_module_and_frozen_base_check_still_required": True}


def load_pinned_reference_renderer(repo: Path, failures: Failures, output: Path):
    """Replay only old pure rendering of frozen dev facts, never generation.

    The saved dev JSONLs do not contain every dev A/Z or every B comment pair,
    while the original CPU preparation audited those full reference sets.  This
    narrowly supplies their reference renderings and labels them as derived, not
    as original JSONL bytes.  Existing Z and A0/sample/query bodies are compared.
    """
    checks = []
    before = failures.total
    for relative, expected in RENDER_SOURCE_PINS.items():
        actual = sha_file(repo / relative)
        ok = failures.check(actual == expected, "reference_renderer_source_SHA",
                            {"path": relative}, expected=expected, actual=actual)
        checks.append({"path": relative, "expected_sha256": expected,
                       "actual_sha256": actual, "passed": ok})
    write_json(output / "reference_renderer_pins.json", {"files": checks,
               "purpose": "CPU reference render from existing frozen dev database only; no prepare/generate calls"})
    if failures.total != before:
        raise NativeContractError("reference_renderer_pin_gate_failed")
    previous = sys.dont_write_bytecode
    inserted = str(repo) not in sys.path
    sys.dont_write_bytecode = True
    if inserted:
        sys.path.insert(0, str(repo))
    try:
        from experiments.exposure_evidence.views import render
    finally:
        sys.dont_write_bytecode = previous
        if inserted:
            sys.path.remove(str(repo))
    if Path(render.__code__.co_filename).resolve() != (repo / "experiments/exposure_evidence/views.py").resolve():
        raise NativeContractError("reference_renderer_import_path_drift")
    cuda_state()
    return render, json.loads((repo / BASE_CONFIG).read_text())


class TokenAudit:
    def __init__(self, encoder: NativeEncoder, failures: Failures, output: Path):
        self.encoder, self.failures = encoder, failures
        self.native = gzip.open(output / "native_inputs.jsonl.gz", "xt", encoding="utf-8")
        self.bindings = gzip.open(output / "source_rows.jsonl.gz", "xt", encoding="utf-8")
        self.cache: dict[str, dict] = {}
        self.source_counts: Counter = Counter()
        self.max_candidate = 0
        self.max_generation_prefix = 0
        self.id_lengths: dict[str, int] = {}

    def get(self, system: str, user: str, context: dict, *, need_user_length: bool = False,
            generation: bool = False) -> dict:
        key = digest([system, user])
        info = self.cache.get(key)
        if info is None:
            try:
                full = self.encoder.encode(system, user, user_length=need_user_length)
                for answer, candidate in full["candidates"].items():
                    self.max_candidate = max(self.max_candidate, candidate["full_length"])
                    self.failures.check(candidate["full_length"] <= self.encoder.options.max_length,
                                        "candidate_context_limit", {**context, "answer": answer},
                                        actual=candidate["full_length"], maximum=self.encoder.options.max_length)
                self.native.write(json.dumps(full, ensure_ascii=False) + "\n")
                info = {k: v for k, v in full.items() if k not in (
                    "prefix_ids", "rendered_prefix", "system_template_metadata_prefix")}
                info["valid_native_contract"] = True
            except NativeContractError as exc:
                self.failures.add(exc.gate, context, input_key=key, **exc.details)
                info = {"input_key": key, "valid_native_contract": False,
                        "failed_gate": exc.gate}
            self.cache[key] = info
        if need_user_length and info.get("user_token_count") is None:
            info["user_token_count"] = len(ids_list(self.encoder.tokenizer.encode(user, add_special_tokens=False)))
        if generation and info["valid_native_contract"]:
            self.max_generation_prefix = max(self.max_generation_prefix, info["prefix_length"])
            self.failures.check(info["prefix_length"] + self.encoder.options.generation_max_new_tokens <= self.encoder.options.max_length,
                                "generation_context_limit", context, prefix=info["prefix_length"],
                                max_new_tokens=self.encoder.options.generation_max_new_tokens,
                                maximum=self.encoder.options.max_length)
        self.source_counts[context["kind"]] += 1
        self.bindings.write(json.dumps({**context, "input_key": key,
                                       "valid_native_contract": info["valid_native_contract"]}, ensure_ascii=False) + "\n")
        total_rows = sum(self.source_counts.values())
        if total_rows % 1000 == 0:
            self.native.flush()
            self.bindings.flush()
            print(json.dumps({"CPU_source_rows": total_rows, "native_unique_inputs": len(self.cache),
                              "preserved_failures": self.failures.total}), flush=True)
        return info

    def compare_comments(self, left: dict, right: dict, context: dict, *, gate: str = "semantic_generic_user_token_length_mismatch") -> None:
        self.failures.check(left["user_token_count"] == right["user_token_count"], gate, context,
                            semantic=left["user_token_count"], generic=right["user_token_count"])

    def id_spans(self, user: str) -> list[int]:
        output = []
        for value in ID_RE.findall(user):
            if value not in self.id_lengths:
                self.id_lengths[value] = len(ids_list(self.encoder.tokenizer.encode(value, add_special_tokens=False)))
            output.append(self.id_lengths[value])
        return output

    def compare_pair(self, a: dict, z: dict, context: dict) -> None:
        self.failures.check(a["system"] == z["system"] and a["answer"] == z["answer"]
                            and ID_RE.sub("<ID>", a["user"]) == ID_RE.sub("<ID>", z["user"]),
                            "AZ_business_or_label_mismatch", context)
        ai, zi = self.cache[digest([a["system"], a["user"]])], self.cache[digest([z["system"], z["user"]])]
        if ai["valid_native_contract"] and zi["valid_native_contract"]:
            lengths_a = [ai["candidates"][x]["full_length"] for x in CANDIDATES]
            lengths_z = [zi["candidates"][x]["full_length"] for x in CANDIDATES]
            self.failures.check(lengths_a == lengths_z, "AZ_total_candidate_span_mismatch", context,
                                A=lengths_a, Z=lengths_z)
        else:
            self.failures.add("AZ_total_span_uncheckable_native_contract", context)
        spans_a, spans_z = self.id_spans(a["user"]), self.id_spans(z["user"])
        self.failures.check(spans_a == spans_z, "AZ_ID_occurrence_span_mismatch", context,
                            A=spans_a, Z=spans_z)

    def run(self, data: Path, o7_union: dict, reference_renderer=None, reference_base=None) -> dict:
        train_first: dict[tuple, dict] = {}
        dev_queries: dict[tuple, dict] = {}
        slot_digests: dict[tuple, str] = {}
        training_summary, query_summary = [], []
        for replicate in ("development", "formal/r01", "formal/r02", "formal/r03"):
            arms = ("M_E00",) if replicate == "development" else ARMS
            for arm in arms:
                path = data / replicate / f"{arm}-train.jsonl"
                copies = 4 if replicate == "development" else 16
                counts: Counter = Counter()
                label_counts: Counter = Counter()
                slots_hash = hashlib.sha256()
                n = 0
                for ordinal, row in json_rows(path):
                    context = {"kind": "training", "replicate": replicate, "arm": arm,
                               "row": ordinal, "family_id": row["family_id"], "task": row["task"],
                               "repeat": row["repeat"]}
                    self.get(row["system"], row["user"], context)
                    slots_hash.update(canonical([row["target_index"], row["task"], row["repeat"]]) + b"\n")
                    self.failures.check(type(row["repeat"]) is int and 0 <= row["repeat"] < copies,
                                        "training_repeat_index_range", context)
                    counts[(row["family_id"], row["task"], row["repeat"])] += 1
                    label_counts[(row["task"], row["answer"])] += 1
                    self.failures.check(row["answer"] in ("TRUE", "FALSE")
                                        and row["answer"] == ("TRUE" if row["truth"] else "FALSE"),
                                        "training_label_truth_mismatch", context)
                    key = (replicate, arm, row["target_index"], row["task"])
                    if key in train_first:
                        old = train_first[key]
                        self.failures.check(all(old[k] == row[k] for k in ("system", "user", "answer", "truth", "family_id")),
                                            "training_repeat_content_drift", context)
                    else:
                        train_first[key] = row
                    n += 1
                expected = 128 if replicate == "development" else 4096
                self.failures.check(n == expected and len(counts) == expected and set(counts.values()) == {1},
                                    "training_row_or_repeat_count", {"replicate": replicate, "arm": arm},
                                    actual=n, expected=expected)
                per_entry = Counter((family, task) for family, task, _ in counts)
                self.failures.check(set(per_entry.values()) == {copies}, "training_exposure_count",
                                    {"replicate": replicate, "arm": arm}, counts=dict(Counter(per_entry.values())))
                each = 32 if replicate == "development" else 1024
                self.failures.check(all(label_counts[(task, answer)] == each for task in TASKS for answer in ("TRUE", "FALSE")),
                                    "training_task_label_balance", {"replicate": replicate, "arm": arm},
                                    actual={str(k): v for k, v in label_counts.items()})
                slot_digests[(replicate, arm)] = slots_hash.hexdigest()
                training_summary.append({"replicate": replicate, "arm": arm, "rows": n,
                                         "target_task_entries": len(per_entry), "presentations_each": copies,
                                         "logical_slot_order_sha256": slots_hash.hexdigest()})
                comments: dict[tuple, dict] = {}
                query_path = data / replicate / f"{arm}-queries.jsonl"
                nq = 0
                for ordinal, row in json_rows(query_path):
                    context = {"kind": "query", "replicate": replicate, "arm": arm, "row": ordinal,
                               "query_id": row["query_id"], "view": row["view"], "task": row["task"]}
                    info = self.get(row["system"], row["user"], context,
                                    need_user_length=row["view"] in ("full_comments", "full_generic"))
                    if replicate == "development":
                        dev_queries[(row["family_id"], row["task"], row["view"])] = row
                    if row["view"] in ("full_comments", "full_generic"):
                        key = (row["family_id"], row["task"])
                        comments.setdefault(key, {})[row["view"]] = info
                    nq += 1
                expected_q = 560 if replicate == "development" else (18944 if arm == "M_E00" else 768)
                self.failures.check(nq == expected_q, "query_count", {"replicate": replicate, "arm": arm},
                                    expected=expected_q, actual=nq)
                for key, pair in comments.items():
                    context = {"replicate": replicate, "arm": arm, "family_id": key[0], "task": key[1]}
                    if self.failures.check(set(pair) == {"full_comments", "full_generic"}, "semantic_generic_pair_missing", context):
                        left, right = pair["full_comments"], pair["full_generic"]
                        self.compare_comments(left, right, context)
                query_summary.append({"replicate": replicate, "arm": arm, "rows": nq,
                                      "semantic_generic_pairs": len(comments)})
            cuda_state()
            print(f"CPU audit: {replicate} source rows complete; preserved failures={self.failures.total}", flush=True)
        for replicate in ("formal/r01", "formal/r02", "formal/r03"):
            self.failures.check(len({slot_digests[(replicate, arm)] for arm in ARMS}) == 1,
                                "paired_arm_logical_slot_order_drift", {"replicate": replicate})
            for index in range(128):
                for task, exposed in ((TASKS[0], "M_E10"), (TASKS[1], "M_E01")):
                    context = {"replicate": replicate, "target_index": index, "task": task}
                    self.compare_pair(train_first[(replicate, exposed, index, task)],
                                      train_first[(replicate, "M_E00", index, task)], context)
        if reference_renderer is None or reference_base is None:
            raise NativeContractError("development_full_reference_renderer_missing")
        dev = json.loads((data / "development/database.json").read_text())
        samples = json.loads((data / "development/samples.json").read_text())
        for index in range(16):
            for task in TASKS:
                refs = {}
                for pool in ("A", "Z"):
                    family = dev[pool][index]
                    system, user = reference_renderer(family, task, "full", reference_base)
                    row = {"system": system, "user": user,
                           "answer": "TRUE" if family["truth"][task] else "FALSE"}
                    refs[pool] = row
                    context = {"kind": "derived_dev_reference", "pool": pool, "target_index": index,
                               "task": task, "source": "frozen development/database.json + pinned old pure renderer"}
                    self.get(system, user, context)
                    if pool == "Z":
                        saved = train_first[("development", "M_E00", index, task)]
                        self.failures.check(all(row[k] == saved[k] for k in ("system", "user", "answer")),
                                            "derived_dev_Z_saved_training_drift", context)
                    elif index == 0:
                        saved = samples["views"][task]["full"]
                        self.failures.check(system == saved["system"] and user == saved["user"],
                                            "derived_dev_A0_saved_sample_drift", context)
                self.compare_pair(refs["A"], refs["Z"], {"kind": "derived_dev_reference",
                                  "target_index": index, "task": task})
                comment_infos = {}
                family = dev["B"][index]
                for view in ("full_comments", "full_generic"):
                    system, user = reference_renderer(family, task, view, reference_base)
                    context = {"kind": "derived_dev_reference", "pool": "B", "target_index": index,
                               "task": task, "view": view}
                    comment_infos[view] = self.get(system, user, context, need_user_length=True)
                    saved = dev_queries.get((family["family_id"], task, view))
                    if saved is not None:
                        self.failures.check(system == saved["system"] and user == saved["user"],
                                            "derived_dev_saved_query_drift", context)
                self.compare_comments(comment_infos["full_comments"], comment_infos["full_generic"],
                                      {"target_index": index, "task": task},
                                      gate="semantic_generic_dev_reference_token_length_mismatch")
        o7_count: Counter = Counter()
        for variant, entry in sorted(o7_union.items()):
            row = json.loads(Path(entry["resolved_path"]).read_text())
            self.get(row["system"], row["user"], {"kind": "O7_generation", "variant_id": variant,
                     "replicate": row["replicate"], "anchor_id": row["anchor_id"],
                     "task": row["task"], "intervention": row["intervention"]}, generation=True)
            o7_count[row["intervention"]] += 1
        self.failures.check(dict(o7_count) == {"unchanged": 48, "id": 192, "api_position": 696, "active_relation": 210},
                            "O7_intervention_counts", {}, actual=dict(o7_count))
        return {"training": training_summary, "queries": query_summary,
                "O7_intervention_counts": dict(o7_count), "AZ_pair_checks": 800,
                "AZ_pair_checks_formal": 768, "AZ_pair_checks_development_reference": 32,
                "semantic_generic_unique_pairs_formal": 1536,
                "semantic_generic_unique_pairs_development_reference": 32,
                "derived_development_reference_bindings": 128,
                "unique_message_pairs": len(self.cache), "source_row_counts": dict(self.source_counts),
                "max_native_candidate_tokens": self.max_candidate,
                "max_O7_generation_prefix_tokens": self.max_generation_prefix}

    def close(self) -> None:
        self.native.close()
        self.bindings.close()


def package_versions() -> dict:
    output = {}
    for name in ("transformers", "tokenizers", "torch", "jinja2"):
        try:
            output[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            output[name] = None
    return output


def run_cli(args: argparse.Namespace) -> int:
    design_path = Path(args.design).expanduser().resolve()
    output = create_output(Path(args.output), study_root=design_path.parent)
    failures = Failures(output / "failures.jsonl")
    audit: TokenAudit | None = None
    started = time.monotonic()
    initial_cuda = receipt_cuda_state()
    source_root = Path(args.repo_root).expanduser().resolve()
    receipt = {"schema": "crossmodel_cpu_native_compatibility_v1", "passed": False,
               "dispatch_allowed_by_this_receipt_alone": False,
               "created_utc": datetime.now(timezone.utc).isoformat(),
               "model_id": MODEL_ID, "model_revision": args.revision,
               "design_sha256": args.design_sha, "design_path": str(design_path),
               "predecessor_source_sha256": PREDECESSOR_SOURCE_SHA,
               "source_sha256": sha_file(Path(__file__)),
               "source_repository_root": str(source_root),
               "model_weights_loaded": False, "network_requested": False,
               "initial_CUDA_state": initial_cuda, "packages": package_versions()}
    write_json(output / "intent.json", {**receipt, "argv": sys.argv})
    def execute() -> int:
        nonlocal audit
        if args.revision != MODEL_REVISION:
            raise NativeContractError("model_revision_not_approved_exact_pin", expected=MODEL_REVISION,
                                      actual=args.revision)
        if initial_cuda.get("state_observation_failed"):
            raise NativeContractError("CUDA_initial_state_unobservable", state=initial_cuda)
        if initial_cuda["CUDA_initialized"]:
            raise NativeContractError("CUDA_already_initialized_before_CPU_audit")
        if not Path(args.repo_root).expanduser().is_absolute() or not source_root.is_dir():
            raise NativeContractError("source_repository_root_must_be_existing_absolute_directory",
                                      actual=args.repo_root)
        failures.check(sha_file(design_path) == args.design_sha,
                       "approved_design_SHA_drift", {}, actual=sha_file(design_path))
        inputs = verify_original_inputs(source_root, failures, output)
        if failures.total:
            receipt["stopped_before_tokenizer_load"] = True
            return 2
        snapshot = Path(args.tokenizer_path).expanduser().resolve()
        if not snapshot.is_dir():
            raise ValueError("tokenizer-path must be an existing official local snapshot directory")
        config = json.loads((snapshot / "config.json").read_text())
        generation = json.loads((snapshot / "generation_config.json").read_text())
        static_modules = module_config_inventory(config)
        source_files = []
        for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                     "special_tokens_map.json", "chat_template.jinja", "LICENSE.txt", "LICENSE"):
            path = snapshot / name
            if path.is_file():
                source_files.append({"name": name, "bytes": path.stat().st_size, "sha256": sha_file(path)})
        if "/snapshots/" in str(snapshot) and snapshot.name != args.revision:
            raise NativeContractError("snapshot_path_revision_mismatch", path=str(snapshot), revision=args.revision)
        cuda_state()
        from transformers import AutoTokenizer
        cuda_state()
        tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True,
                                                   trust_remote_code=False, use_fast=True)
        cuda_state()
        if not tokenizer.is_fast:
            raise NativeContractError("native_fast_tokenizer_required")
        native_eos = tokenizer.eos_token_id
        if native_eos is None or native_eos == tokenizer.unk_token_id:
            raise NativeContractError("native_eos_missing")
        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.eos_token
        options = NativeOptions(turn_end=args.turn_end, date_string=args.date_string)
        encoder = NativeEncoder(tokenizer, options)
        stop_ids = generation.get("eos_token_id")
        if type(stop_ids) is int:
            stop_ids = [stop_ids]
        if not isinstance(stop_ids, list) or not stop_ids or not all(type(x) is int and x >= 0 for x in stop_ids):
            raise NativeContractError("official_generation_stop_set_missing")
        if encoder.end_ids[0] not in stop_ids:
            raise NativeContractError("native_turn_end_not_official_generation_stop", stop_ids=stop_ids)
        template = tokenizer.get_chat_template()
        native_contract = {"snapshot": str(snapshot), "snapshot_read_files": source_files,
                           "official_origin_and_license_require_parent_release_receipt": True,
                           "native_chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
                           "template_kwargs": encoder.kwargs, "turn_end_string": options.turn_end,
                           "turn_end_ids": encoder.end_ids, "official_generation_stop_ids": stop_ids,
                           "official_generation_stop_strings": [tokenizer.convert_ids_to_tokens(x) for x in stop_ids],
                           "native_eos_id": native_eos, "native_eos_string": tokenizer.eos_token,
                           "effective_padding_side": tokenizer.padding_side,
                           "effective_pad_id": tokenizer.pad_token_id,
                           "padding_strategy": "pad=eos; masked left padding; explicit position IDs in runner",
                           "model_config_static_modules": static_modules,
                           "no_model_weights_or_embedding_values_read": True}
        write_json(output / "native_interface_contract.json", native_contract)
        reference_renderer, reference_base = load_pinned_reference_renderer(source_root, failures, output)
        audit = TokenAudit(encoder, failures, output)
        receipt["token_inventory"] = audit.run(Path(inputs["O5_data_root"]), inputs["o7_union"],
                                              reference_renderer, reference_base)
        cuda_state()
        receipt["native_interface_contract_sha256"] = sha_file(output / "native_interface_contract.json")
        receipt["passed"] = failures.total == 0
        return 0 if receipt["passed"] else 2
    exit_code = 1
    try:
        exit_code = execute()
    except NativeContractError as exc:
        failures.add(exc.gate, {}, **exc.details)
        receipt["fatal_contract_gate"] = exc.gate
        exit_code = 2
    except Exception as exc:
        failures.add("unexpected_cpu_audit_error", {}, type=type(exc).__name__, message=str(exc))
        with (output / "fatal_traceback.txt").open("x", encoding="utf-8") as stream:
            traceback.print_exc(file=stream)
        receipt["fatal_error"] = {"type": type(exc).__name__, "message": str(exc)}
        exit_code = 1
    finally:
        if audit is not None:
            audit.close()
        receipt["final_CUDA_state"] = receipt_cuda_state()
        if receipt["final_CUDA_state"].get("state_observation_failed"):
            failures.add("CUDA_final_state_unobservable", {"phase": "final_receipt"},
                         state=receipt["final_CUDA_state"])
        elif receipt["final_CUDA_state"]["CUDA_initialized"]:
            failures.add("CUDA_initialization_detected", {"phase": "final_receipt"})
        if failures.total:
            receipt["passed"] = False
        receipt["failure_count"] = failures.total
        receipt["failures_by_gate"] = dict(failures.counts)
        failures.close()
        receipt["wall_clock_seconds"] = time.monotonic() - started
        receipt["further_runtime_gates_required"] = ["official_snapshot_origin_and_license",
            "actual_loaded_LoRA_modules_and_base_freeze", "environment", "pilot_numerical",
            "same_pin_replay", "checkpoint_cold_restore", "budget_and_dispatch_admission"]
        write_json(output / "compatibility_receipt.json", receipt)
        manifest = [{"path": p.name, "bytes": p.stat().st_size, "sha256": sha_file(p)}
                    for p in sorted(output.iterdir()) if p.is_file()]
        write_json(output / "artifact_manifest.json", {"files": manifest, "self_excluded": True})
        print(json.dumps({"passed": receipt["passed"], "failure_count": failures.total,
                          "failures_by_gate": dict(failures.counts), "output": str(output),
                          "CUDA_initialized": receipt["final_CUDA_state"]["CUDA_initialized"]}, ensure_ascii=False), flush=True)
    # Finalization can discover a new CUDA failure after execute() returned 0.
    # Keep unexpected-error=1 / contract-error=2, and never publish success exit
    # when the fully finalized receipt failed.
    return 2 if exit_code == 0 and not receipt["passed"] else exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, help="Absolute pinned design.md path; output must be inside its study directory")
    parser.add_argument("--design-sha", required=True, help="SHA256 of the approved design bytes for this execution")
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--repo-root", default=str(REPO_ROOT),
                        help="Existing absolute source repository, read-only; default is this local repository")
    parser.add_argument("--output", required=True,
                        help="New directory directly under an existing study child; refuse reuse/overwrite")
    parser.add_argument("--date-string", default="26 Jul 2024")
    parser.add_argument("--turn-end", default="<|eot_id|>")
    args = parser.parse_args(argv)
    if (not Path(args.design).expanduser().is_absolute() or
            Path(args.design).name != "design.md" or not Path(args.design).is_file()):
        parser.error("--design must be an existing absolute design.md path")
    if not re.fullmatch(r"[0-9a-f]{64}", args.design_sha):
        parser.error("--design-sha must be lowercase SHA256")
    if args.revision != MODEL_REVISION:
        parser.error(f"This study fixes revision={MODEL_REVISION}; another snapshot requires review")
    if args.turn_end != "<|eot_id|>" or args.date_string != "26 Jul 2024":
        parser.error("This approved interface audit fixes turn-end=eot_id and date=26 Jul2024")
    return run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
