"""Answer-blind construction and CPU verification of prompt interventions.

The module starts from the exact fifth-round A training records frozen by the
round-six anchor manifest.  It never reads model predictions or likelihoods.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable

from experiments.exposure_evidence.data import ID_FIELDS, verify
from experiments.exposure_evidence.views import render
from experiments.prompt_similarity.attention_pooling_data import facts, oracle, parse_user


ACTIVE_API = {
    "committee_eligible": ("application_holds", "application_holds", "hold_id"),
    "conflict_review_required": ("candidate_affiliations", "affiliations", "affiliation_id"),
}
EXPOSED_MODEL = {
    "committee_eligible": "M_E10",
    "conflict_review_required": "M_E01",
}
CONTROL_MODEL = "M_E00"


def digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def sha256(path: str | Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def save_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(target)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def rendered_chat(system: str, user: str) -> str:
    """Frozen Qwen chat boundary used by fifth/sixth-round scoring."""
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n")


def serialize_user(head: str, evidence: dict[str, Any]) -> str:
    return head + "\npublic_api_evidence = " + json.dumps(
        evidence, sort_keys=True, ensure_ascii=False, indent=2)


def _fresh_identifier(old: str, anchor_id: str, scope: str) -> str:
    prefix, suffix = old.rsplit("_", 1)
    width = len(suffix)
    raw = int(digest(["prompt-factor-id-v1", anchor_id, scope, old])[:24], 16)
    candidate = f"{prefix}_{raw % (10 ** width):0{width}d}"
    if candidate == old:
        candidate = f"{prefix}_{(int(suffix) + 1) % (10 ** width):0{width}d}"
    require(len(candidate) == len(old) and candidate != old,
            "ID replacement must preserve character length and change value")
    return candidate


def _letter_identifier(old: str, anchor_id: str) -> str:
    """Preserve the type prefix and character length; replace digits with a-z."""
    prefix, suffix = old.rsplit("_", 1)
    require(suffix.isascii() and suffix.isdigit(), "Expected an ASCII numeric ID suffix")
    raw = int(digest(["prompt-factor-letter-id-v1", anchor_id, old]), 16)
    letters = []
    for _ in suffix:
        raw, remainder = divmod(raw, 26)
        letters.append(chr(ord("a") + remainder))
    candidate = prefix + "_" + "".join(letters)
    require(len(candidate) == len(old) and candidate != old, "Letter ID width/value error")
    return candidate


def _identifier_values(family: dict[str, Any]) -> dict[str, set[str]]:
    values: dict[str, set[str]] = {key: set() for key in ID_FIELDS}
    for rows in family["tables"].values():
        for row in rows:
            for key, value in row.items():
                if key in ID_FIELDS:
                    values[key].add(value)
    return values


def _rename_family(family: dict[str, Any], mapping: dict[str, str]) -> dict[str, Any]:
    changed = deepcopy(family)
    for rows in changed["tables"].values():
        for row in rows:
            for key, value in list(row.items()):
                if key in ID_FIELDS and value in mapping:
                    row[key] = mapping[value]
    if changed["snapshot_id"] in mapping:
        changed["snapshot_id"] = mapping[changed["snapshot_id"]]
    verify(changed)
    return changed


def _id_mapping(anchor: dict[str, Any], level: str) -> dict[str, str]:
    family = anchor["family"]
    inventory = _identifier_values(family)
    if level == "application_only":
        source = sorted(inventory["application_id"])
    elif level == "snapshot_only":
        source = [family["snapshot_id"]]
    elif level in {"all_record_ids", "all_record_ids_letters"}:
        source = sorted({value for group in inventory.values() for value in group}
                        | {family["snapshot_id"]})
    else:
        raise ValueError("Unknown ID level: " + level)
    mapping = {old: (_letter_identifier(old, anchor["anchor_id"]) if level == "all_record_ids_letters"
                     else _fresh_identifier(old, anchor["anchor_id"], level))
               for old in source}
    require(len(set(mapping.values())) == len(mapping), "ID replacement collision")
    return mapping


def _replace_text(value: Any, mapping: dict[str, str]) -> Any:
    pattern = re.compile("|".join(re.escape(key) for key in
                                  sorted(mapping, key=len, reverse=True))) if mapping else None
    if isinstance(value, dict):
        return {key: _replace_text(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_text(item, mapping) for item in value]
    if isinstance(value, str) and pattern:
        return pattern.sub(lambda match: mapping[match.group()], value)
    return value


def _evidence_hash(user: str) -> str:
    _, evidence = parse_user(user)
    return digest(facts(evidence))


def _base_payload(anchor: dict[str, Any], system: str, user: str,
                  intervention: str, level: str, edit: dict[str, Any],
                  current_truth: bool) -> dict[str, Any]:
    label = "TRUE" if anchor["old_truth"] else "FALSE"
    relation = "truth_preserved" if current_truth == anchor["old_truth"] else "truth_flipped"
    return {
        "variant_id": digest([anchor["anchor_id"], intervention, level, edit])[:20],
        "anchor_id": anchor["anchor_id"],
        "replicate": anchor["replicate"],
        "source_split": anchor["split"],
        "family_id": anchor["family_id"],
        "task": anchor["task"],
        "intervention": intervention,
        "level": level,
        "edit": edit,
        "system": system,
        "user": user,
        "rendered_prompt": rendered_chat(system, user),
        "old_truth": bool(anchor["old_truth"]),
        "old_training_label": label,
        "current_truth": bool(current_truth),
        "truth_relation": relation,
        "exposed_model": EXPOSED_MODEL[anchor["task"]],
        "control_model": CONTROL_MODEL,
        "training_input_sha256": anchor["training_input_sha256"],
        "variant_input_sha256": digest([system, user]),
        "evidence_facts_sha256": _evidence_hash(user),
    }


def unchanged(anchor: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    system, user = render(anchor["family"], anchor["task"], "full", base)
    require((system, user) == (anchor["original"]["system"],
                               anchor["original"]["user"]),
            "Frozen anchor does not equal a fresh full render")
    _, evidence = parse_user(user)
    current = oracle(evidence, anchor["task"])
    require(current == anchor["old_truth"], "Original visible oracle differs from training truth")
    return _base_payload(anchor, system, user, "unchanged", "original", {}, current)


def id_variants(anchor: dict[str, Any], base: dict[str, Any],
                levels: tuple[str, ...] = ("application_only", "snapshot_only", "all_record_ids")) -> Iterable[dict[str, Any]]:
    original_system, original_user = render(anchor["family"], anchor["task"], "full", base)
    original_truth = dict(anchor["family"]["truth"])
    for level in levels:
        mapping = _id_mapping(anchor, level)
        changed = _rename_family(anchor["family"], mapping)
        require(changed["truth"] == original_truth, "ID rename changed business truth")
        # Apply the verified graph rename directly to the frozen serialization.
        # Re-rendering the renamed database would sort repeated calls/rows by the
        # new opaque IDs and silently mix an ordering intervention into ID-only.
        system, user = original_system, _replace_text(original_user, mapping)
        inverse = {new: old for old, new in mapping.items()}
        require(_replace_text(user, inverse) == original_user,
                "ID rename changed content beyond declared identifiers")
        _, evidence = parse_user(user)
        current = oracle(evidence, anchor["task"])
        require(current == anchor["old_truth"], "ID rename changed visible truth")
        yield _base_payload(anchor, system, user, "id", level,
                            {"mapping": mapping, "renamed_count": len(mapping)}, current)


def _move_api_group(evidence: dict[str, Any], active_api: str,
                    target_position: int) -> tuple[dict[str, Any], list[str], list[str]]:
    changed = deepcopy(evidence)
    old_order = [row["api"] for row in changed["schema"]]
    require(len(old_order) == len(set(old_order)), "Schema APIs must be unique")
    require(active_api in old_order, "Active-bearing API missing from schema")
    new_order = [name for name in old_order if name != active_api]
    new_order.insert(target_position, active_api)
    rank = {name: index for index, name in enumerate(new_order)}
    changed["schema"] = sorted(changed["schema"], key=lambda row: rank[row["api"]])
    pairs = list(zip(changed["requests"], changed["responses"]))
    require(all(request["api"] == response["api"] for request, response in pairs),
            "Request/response binding broken before API move")
    indexed = list(enumerate(pairs))
    indexed.sort(key=lambda item: (rank[item[1][0]["api"]], item[0]))
    changed["requests"] = [pair[0] for _, pair in indexed]
    changed["responses"] = [pair[1] for _, pair in indexed]
    return changed, old_order, new_order


def api_position_variants(anchor: dict[str, Any], base: dict[str, Any],
                          all_apis: bool = False) -> Iterable[dict[str, Any]]:
    system, original_user = render(anchor["family"], anchor["task"], "full", base)
    head, original = parse_user(original_user)
    active_api = ACTIVE_API[anchor["task"]][0]
    old_order = [row["api"] for row in original["schema"]]
    original_facts = digest(facts(original))
    for selected_api in (old_order if all_apis else [active_api]):
        source_position = old_order.index(selected_api)
        for target_position in range(len(old_order)):
            if target_position == source_position:
                continue
            changed, before, after = _move_api_group(original, selected_api, target_position)
            require(digest(facts(changed)) == original_facts,
                    "API move changed evidence facts or request/response bindings")
            current = oracle(changed, anchor["task"])
            require(current == anchor["old_truth"], "API move changed visible truth")
            user = serialize_user(head, changed)
            yield _base_payload(anchor, system, user, "api_position",
                                f"{selected_api}_to_{target_position}", {
                                    "api": selected_api,
                                    "source_position": source_position,
                                    "target_position": target_position,
                                    "displacement": target_position - source_position,
                                    "old_api_order": before,
                                    "new_api_order": after,
                                }, current)


def _leaf_differences(left: Any, right: Any, path: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    if type(left) is not type(right):
        return [{"path": list(path), "old": left, "new": right}]
    if isinstance(left, dict):
        require(set(left) == set(right), "A one-field toggle may not add or remove keys")
        result: list[dict[str, Any]] = []
        for key in sorted(left):
            result.extend(_leaf_differences(left[key], right[key], path + (key,)))
        return result
    if isinstance(left, list):
        require(len(left) == len(right), "A one-field toggle may not change row counts")
        result = []
        for index, (old, new) in enumerate(zip(left, right)):
            result.extend(_leaf_differences(old, new, path + (index,)))
        return result
    return [] if left == right else [{"path": list(path), "old": left, "new": right}]


def active_variants(anchor: dict[str, Any], base: dict[str, Any]) -> Iterable[dict[str, Any]]:
    active_api, table, primary_key = ACTIVE_API[anchor["task"]]
    original = anchor["family"]
    original_system, original_user = render(original, anchor["task"], "full", base)
    _, original_evidence = parse_user(original_user)
    for row_index, source_row in enumerate(original["tables"][table]):
        changed = deepcopy(original)
        row = changed["tables"][table][row_index]
        require(isinstance(row["active"], bool), "active must be Boolean")
        old_value = row["active"]
        row["active"] = not old_value
        verify(changed)
        table_diffs = _leaf_differences(original["tables"], changed["tables"])
        require(len(table_diffs) == 1 and table_diffs[0]["path"][-1] == "active",
                "Relation intervention changed more than one table field")
        system, user = render(changed, anchor["task"], "full", base)
        require(system == original_system, "Relation intervention changed system instruction")
        _, evidence = parse_user(user)
        current = oracle(evidence, anchor["task"])
        require(current == changed["truth"][anchor["task"]],
                "Visible oracle differs from recomputed database truth")
        evidence_diffs = _leaf_differences(original_evidence, evidence)
        require(len(evidence_diffs) == 1 and evidence_diffs[0]["path"][-1] == "active",
                "Serialized relation intervention changed more than one evidence field")
        edit = {
            "api": active_api,
            "table": table,
            "row_index": row_index,
            "record_id_field": primary_key,
            "record_id": source_row[primary_key],
            "field": "active",
            "old_value": old_value,
            "new_value": not old_value,
            "database_diff": table_diffs[0],
            "evidence_diff": evidence_diffs[0],
        }
        yield _base_payload(anchor, system, user, "active_relation",
                            "one_field_toggle", edit, current)


def tokenize_payload(payload: dict[str, Any], tokenizer: Any) -> None:
    ids = tokenizer.encode(payload["rendered_prompt"], add_special_tokens=False)
    replay = tokenizer.decode(ids, skip_special_tokens=False,
                              clean_up_tokenization_spaces=False)
    require(replay == payload["rendered_prompt"], "Tokenizer round-trip failed")
    payload["token_ids"] = ids
    payload["token_count"] = len(ids)
    payload["assistant_prefix_sha256"] = digest(ids[-3:])


def prepare(config_path: str | Path, output: str | Path) -> dict[str, Any]:
    config = load_json(config_path)
    anchors_path = Path(config["anchors_path"])
    base_path = Path(config["base_config_path"])
    tokenizer_path = Path(config["tokenizer_path"])
    anchors_doc = load_json(anchors_path)
    base = load_json(base_path)
    require(sha256(anchors_path) == config["anchors_sha256"], "Anchor source hash changed")
    require(sha256(base_path) == config["base_config_sha256"], "Base config hash changed")
    require(len(anchors_doc["anchors"]) == config["expected_anchors"],
            "Unexpected anchor count")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    output = Path(output)
    require(not output.exists(), "Output exists; never overwrite a frozen CPU cohort")
    (output / "variants").mkdir(parents=True)
    entries: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    reference_prefixes: dict[str, str] = {}
    for anchor in anchors_doc["anchors"]:
        original = unchanged(anchor, base)
        variants = [original]
        variants.extend(id_variants(anchor, base))
        variants.extend(api_position_variants(anchor, base))
        variants.extend(active_variants(anchor, base))
        original_facts = original["evidence_facts_sha256"]
        for payload in variants:
            try:
                tokenize_payload(payload, tokenizer)
                require(payload["system"] == anchor["original"]["system"],
                        "System/output instruction changed")
                if payload["intervention"] in {"unchanged", "id", "api_position"}:
                    require(payload["current_truth"] == payload["old_truth"],
                            "Truth-preserving intervention changed truth")
                if payload["intervention"] == "api_position":
                    require(payload["evidence_facts_sha256"] == original_facts,
                            "API move changed evidence facts")
                if payload["intervention"] == "id":
                    inverse = {new: old for old, new in payload["edit"]["mapping"].items()}
                    restored = _replace_text(payload["user"], inverse)
                    require(restored == original["user"],
                            "ID inverse mapping does not restore original prompt")
                suffix = payload["rendered_prompt"].rsplit("<|im_start|>assistant\n", 1)
                require(len(suffix) == 2 and suffix[1] == "",
                        "Complete assistant answer boundary not preserved")
                prefix_hash = hashlib.sha256("<|im_start|>assistant\n".encode()).hexdigest()
                reference_prefixes.setdefault(anchor["anchor_id"], prefix_hash)
                require(reference_prefixes[anchor["anchor_id"]] == prefix_hash,
                        "Assistant boundary changed within anchor")
                path = output / "variants" / f"{payload['variant_id']}.json"
                save_json(path, payload)
                entries.append({
                    "variant_id": payload["variant_id"],
                    "anchor_id": payload["anchor_id"],
                    "replicate": payload["replicate"],
                    "task": payload["task"],
                    "intervention": payload["intervention"],
                    "level": payload["level"],
                    "truth_relation": payload["truth_relation"],
                    "old_training_label": payload["old_training_label"],
                    "current_truth": payload["current_truth"],
                    "exposed_model": payload["exposed_model"],
                    "control_model": payload["control_model"],
                    "token_count": payload["token_count"],
                    "path": str(path.relative_to(output)),
                    "sha256": sha256(path),
                    "bytes": path.stat().st_size,
                })
            except ValueError as error:
                rejected.append({"anchor_id": anchor["anchor_id"],
                                 "variant_id": payload.get("variant_id", "unknown"),
                                 "reason": str(error)})
    require(not rejected, "CPU contracts rejected variants: " + json.dumps(rejected[:3]))
    require(len(entries) == len({entry["variant_id"] for entry in entries}),
            "Duplicate variant IDs")
    counts = Counter((entry["intervention"], entry["level"], entry["truth_relation"])
                     for entry in entries)
    manifest = {
        "schema": "prompt-factor-interventions-v1",
        "study_id": config["study_id"],
        "frozen": True,
        "exploratory": True,
        "answer_blind_generation": True,
        "training_performed": False,
        "similarity_definition": {
            "model": config["similarity_model"],
            "location": "model.layers[0].self_attn.o_proj output before residual addition",
            "pooling": "last valid input position",
            "comparison": "cosine to the corresponding original A representation",
        },
        "source_pins": {
            "anchors": {"path": str(anchors_path), "sha256": sha256(anchors_path)},
            "base_config": {"path": str(base_path), "sha256": sha256(base_path)},
            "tokenizer_json": {"path": str(tokenizer_path / "tokenizer.json"),
                               "sha256": sha256(tokenizer_path / "tokenizer.json")},
        },
        "anchor_count": len(anchors_doc["anchors"]),
        "variant_count": len(entries),
        "counts": [
            {"intervention": key[0], "level": key[1], "truth_relation": key[2], "n": value}
            for key, value in sorted(counts.items())
        ],
        "entries": entries,
        "rejected": rejected,
    }
    save_json(output / "manifest.json", manifest)
    audit = {
        "passed": True,
        "study_id": config["study_id"],
        "anchors": manifest["anchor_count"],
        "variants": manifest["variant_count"],
        "variant_files_verified": sum(
            sha256(output / entry["path"]) == entry["sha256"] for entry in entries),
        "counts": manifest["counts"],
        "truth_relation_counts": dict(Counter(entry["truth_relation"] for entry in entries)),
        "task_counts": dict(Counter(entry["task"] for entry in entries)),
        "token_count": {
            "min": min(entry["token_count"] for entry in entries),
            "max": max(entry["token_count"] for entry in entries),
        },
        "contracts": [
            "unchanged render equals frozen actual training input",
            "system/output instruction and complete assistant boundary unchanged",
            "ID mappings invert exactly and preserve database/visible truth",
            "API order edits preserve evidence multiset and request/response bindings",
            "active relation variants alter exactly one serialized active field",
            "current truth independently recomputed and preserved/flipped explicitly labeled",
            "all prompts round-trip through the frozen tokenizer",
            "no model answer or likelihood used during generation or selection",
        ],
    }
    save_json(output / "cpu_audit.json", audit)
    return audit
