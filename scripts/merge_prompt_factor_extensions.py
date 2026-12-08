#!/usr/bin/env python3
"""Union already-frozen API and letter-ID cohorts without changing any payload."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.prompt_interventions.data import load_json, require, save_json, sha256


def merge(api_root, id_root, output):
    roots = [Path(api_root), Path(id_root)]
    out = Path(output)
    require(not out.exists(), "Never overwrite a frozen cohort")
    documents = [load_json(root / "manifest.json") for root in roots]
    require([d["variant_count"] for d in documents] == [744, 144], "Parent counts changed")
    require(all(d["frozen"] and d["answer_blind_generation"] for d in documents), "Parents not frozen")
    require(documents[0]["source_pins"]["tokenizer_json"] == documents[1]["source_pins"]["tokenizer_json"], "Tokenizer pins differ")
    entries, payloads = {}, {}
    duplicates = 0
    for root, doc in zip(roots, documents):
        for e in doc["entries"]:
            path = root / e["path"]
            require(sha256(path) == e["sha256"], "Parent payload drift")
            p = load_json(path)
            if e["variant_id"] in entries:
                require(e["sha256"] == entries[e["variant_id"]]["sha256"], "Same variant has different bytes")
                require(p == payloads[e["variant_id"]], "Duplicate payload mismatch")
                duplicates += 1
                continue
            require(p["current_truth"] == p["old_truth"], "Truth drift")
            require(p["rendered_prompt"].endswith("<|im_start|>assistant\n"), "Assistant boundary drift")
            target = out / e["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            require(sha256(target) == e["sha256"], "Copied bytes changed")
            entries[e["variant_id"]] = e
            payloads[e["variant_id"]] = p
    require(len(entries) == 840 and duplicates == 48, "Union coverage mismatch")
    require(len({(p["anchor_id"], p["rendered_prompt"]) for p in payloads.values()}) == 840,
            "Duplicate text under different variant IDs")
    by_anchor = {}
    for p in payloads.values():
        by_anchor.setdefault(p["anchor_id"], []).append(p)
    for group in by_anchor.values():
        refs = [p for p in group if p["intervention"] == "unchanged"]
        require(len(refs) == 1, "Missing/duplicate reference")
        require(all(p["system"] == refs[0]["system"] for p in group), "Instruction drift")
    manifest = {**documents[0], "schema":"prompt-factor-combined-extensions-v1",
        "variant_count":840, "entries":list(entries.values()),
        "parent_manifests":[{"path":str(root / "manifest.json"),"sha256":sha256(root / "manifest.json")}
                            for root in roots]}
    save_json(out / "manifest.json", manifest)
    counts = Counter((e["task"], e["intervention"], e["level"] if e["intervention"] == "id" else "all")
                     for e in entries.values())
    audit = {"passed":True,"inputs":840,"identical_duplicate_references_removed":48,
        "geometry_rows":840,"behavior_rows":1680,"per_replicate_behavior_rows":560,
        "parent_manifests":manifest["parent_manifests"],"manifest_sha256":sha256(out / "manifest.json"),
        "payload_bytes_unchanged":840,"no_new_prompt_generation":True,"model_inference_performed":False,
        "counts":[{"task":k[0],"intervention":k[1],"level":k[2],"n":v} for k,v in counts.items()]}
    save_json(out / "cpu_audit.json", audit)
    return audit


if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("--api-root",required=True);p.add_argument("--id-root",required=True)
    p.add_argument("--output",required=True);a=p.parse_args()
    print(json.dumps(merge(a.api_root,a.id_root,a.output),indent=2))
