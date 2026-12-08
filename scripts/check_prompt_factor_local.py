"""Local CPU + Mac MPS preflight for the frozen prompt-factor matrix."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="artifacts/prompt_factor_interventions_20261023/local-preflight.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / args.config).read_text())
    manifest_path = root / config["manifest"]
    manifest = json.loads(manifest_path.read_text())
    data = root / config["data_root"]
    assert manifest["frozen"] and manifest["variant_count"] == 570
    counts: dict[str, int] = {}
    for entry in manifest["entries"]:
        payload_path = data / entry["path"]
        assert sha(payload_path) == entry["sha256"]
        payload = json.loads(payload_path.read_text())
        assert payload["variant_id"] == entry["variant_id"]
        assert len(payload["token_ids"]) == entry["token_count"]
        assert payload["rendered_prompt"].endswith("<|im_start|>assistant\n")
        counts[entry["intervention"]] = counts.get(entry["intervention"], 0) + 1
    assert counts == {"unchanged": 48, "id": 144, "api_position": 168, "active_relation": 210}

    import torch
    assert torch.backends.mps.is_built() and torch.backends.mps.is_available()
    generator = torch.Generator(device="cpu").manual_seed(10232026)
    left = torch.randn((64, 256), generator=generator)
    right = torch.randn((64, 256), generator=generator)
    cpu = torch.nn.functional.cosine_similarity(left, right, dim=-1)
    mps = torch.nn.functional.cosine_similarity(left.to("mps"), right.to("mps"), dim=-1).cpu()
    max_abs = float((cpu - mps).abs().max())
    assert max_abs <= 1e-5
    output = {
        "passed": True,
        "device": "mps",
        "torch": torch.__version__,
        "manifest_sha256": sha(manifest_path),
        "variants": 570,
        "counts": counts,
        "cosine_cpu_mps_max_abs": max_abs,
        "formal_use": "preflight only; not pooled with A100 results"
    }
    path = root / args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
