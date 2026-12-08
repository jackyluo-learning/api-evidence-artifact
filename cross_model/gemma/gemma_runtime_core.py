"""Gemma native runtime core. Import is stdlib-only; caller owns GPU admission.

No dispatch, download, data generation or license acceptance lives here. Original
scoring/greedy arithmetic below is copied without changing its function AST;
only native candidate construction and the old-readout length assertion adapt.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
import uuid

MODEL_ID = "google/gemma-3-4b-it"
MODEL_REVISION = "093f9f388b31de276ce2de164bdc2081324b9767"
CPU_SOURCE_SHA = "f892a2ae623a97c11d588824aa619809836acbda03a6043554363e66654ba80f"
CANDIDATES = ("TRUE", "FALSE", "UNKNOWN")
TEXT_MODULE_RE = r"^model\.language_model\.layers\.(?:26|27|28|29|30|31|32|33)\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))$"
ORIGINAL_ARITHMETIC_PINS = {
    "experiments/exposure_evidence/runtime.py": "77cb55cfd1f79b583b5847d4d07b58e94daaaa9867d9f374852fb9d993166fd2",
    "experiments/exposure_evidence/scoring.py": "6266cd5f843d4f00ba08bf08b856055c1665da9c5fedf908927461440c6808c0",
    "experiments/exposure_evidence/scoring_batch.py": "bd7f8b5c26065373b1ed25a6d6ed41d3315467967dcb5a029af530f37bcb12d1",
    "experiments/prompt_similarity/continuous_input.py": "542f8dbc015074c724b21c78048966a4347820ba83cc79a14f71298c207ff66b",
    "experiments/prompt_similarity/free_text_score.py": "9bc8ac4dd13cfbb566c85b43fe9d4cae7298fe88ad47af34eab177afc621885c",
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def cpu_module():
    path = Path(__file__).with_name("compatibility_cpu_gemma.py")
    require(sha_file(path) == CPU_SOURCE_SHA, "Gemma native encoder source changed")
    name = "crossmodel_runtime_Gemma_CPU_f892"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def make_encoder(snapshot):
    native = cpu_module()
    snapshot = Path(snapshot).resolve()
    for name, expected in native.METADATA_SHA.items():
        require(sha_file(snapshot / name) == expected, "Official Gemma metadata drift: " + name)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False, use_fast=True)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    require(tokenizer.pad_token_id == tokenizer.eos_token_id == 1, "Candidate pad=eos1 contract changed")
    config = json.loads((snapshot / "config.json").read_text())
    template = json.loads((snapshot / "chat_template.json").read_text())["chat_template"]
    image_ids = tuple(config[k] for k in ("boi_token_index", "eoi_token_index", "image_token_index") if k in config)
    return native.GemmaEncoder(tokenizer, native.GemmaOptions(), template, image_token_ids=image_ids)


class NativeTokenizerAdapter:
    """One-input CPU encoding cache; original scorer ordering remains unchanged."""
    def __init__(self, encoder):
        self.encoder, self.key, self.value = encoder, None, None
        self.pad_token_id = encoder.tokenizer.pad_token_id
    def completion(self, system, user, answer):
        key = (system, user)
        if key != self.key:
            self.value = self.encoder.encode(system, user)
            self.key = key
        value = self.value
        return value["prefix_ids"] + value["candidates"][answer]["suffix_ids"], value["prefix_length"]


def candidate_tokens(tokenizer, system, user, answer):
    require(answer in CANDIDATES, "Unknown candidate label")
    return tokenizer.completion(system, user, answer)


def encode_training(rows, encoder):
    adapter = NativeTokenizerAdapter(encoder)
    output = []
    for row in rows:
        require(row["answer"] in ("TRUE", "FALSE"), "Training assistant label must remain Boolean")
        ids, boundary = candidate_tokens(adapter, row["system"], row["user"], row["answer"])
        require(0 < boundary < len(ids) <= 8192, "Training span invalid; truncation/packing forbidden")
        output.append((ids, boundary))
    require(len(output) in (128, 4096), "Original pilot/formal presentation count changed")
    return output


def seed_everything(seed_bundle):
    import numpy as np
    import torch
    streams = seed_bundle.get("streams", seed_bundle)
    for key in ("python", "numpy", "torch_cpu", "torch_cuda", "adapter_init"):
        require(type(streams.get(key)) is int, "Missing original derived RNG stream: " + key)
    random.seed(streams["python"])
    np.random.seed(streams["numpy"])
    torch.manual_seed(streams["torch_cpu"])
    torch.cuda.manual_seed_all(streams["torch_cuda"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "cuBLAS flag must precede process startup")
    # Same original sequence: adapter-init substream precedes model loading.
    torch.manual_seed(streams["adapter_init"])
    torch.cuda.manual_seed_all(streams["adapter_init"])
    return dict(streams)


def _hash_value(h, value):
    """Canonical numerical-state hash; no pickle bytes or random serialization."""
    import torch
    import numpy as np
    if isinstance(value, torch.Tensor):
        h.update(b"tensor"); h.update(str(value.dtype).encode()); h.update(repr(tuple(value.shape)).encode())
        h.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    elif isinstance(value, np.ndarray):
        h.update(b"ndarray"); h.update(str(value.dtype).encode()); h.update(repr(value.shape).encode()); h.update(value.tobytes())
    elif isinstance(value, dict):
        h.update(b"dict{")
        for key in sorted(value, key=lambda k: (type(k).__name__, repr(k))):
            _hash_value(h, key); _hash_value(h, value[key])
        h.update(b"}")
    elif isinstance(value, (list, tuple)):
        h.update(type(value).__name__.encode() + b"[")
        for item in value:
            _hash_value(h, item)
        h.update(b"]")
    elif value is None or isinstance(value, (str, int, float, bool)):
        h.update(type(value).__name__.encode() + b":" + repr(value).encode() + b";")
    elif isinstance(value, np.generic):
        _hash_value(h, value.item())
    else:
        raise TypeError("Unsupported numerical state hash type: " + type(value).__name__)


def state_digest(value):
    h = hashlib.sha256(); _hash_value(h, value); return h.hexdigest()


def capture_rng_mode(model):
    import numpy as np
    import torch
    return {"rng": {"python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all()},
        "mode": {name: bool(module.training) for name, module in model.named_modules()}}


def restore_rng_mode(model, state):
    import numpy as np
    import torch
    random.setstate(state["rng"]["python"]); np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch_cpu"]); torch.cuda.set_rng_state_all(state["rng"]["torch_cuda"])
    modules = dict(model.named_modules())
    require(set(modules) == set(state["mode"]), "Module-mode identity changed")
    for name, flag in state["mode"].items():
        modules[name].training = flag


def parameter_hash(model):
    # Exact original trainable-parameter byte ordering/conversion.
    h = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            h.update(name.encode()); h.update(parameter.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def full_model_hash(model):
    state = model.state_dict()
    require(any("quant_state" in key for key in state) or not getattr(model, "is_loaded_in_4bit", False),
            "NF4 quantization state missing")
    return state_digest(state)


def frozen_base_hash(model):
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    return state_digest({name: value for name, value in model.state_dict().items() if name not in trainable})


def hash_training_state(model, optimizer):
    state = capture_rng_mode(model)
    parts = {"parameters": parameter_hash(model), "optimizer": state_digest(optimizer.state_dict()),
        "RNG": state_digest(state["rng"]), "mode": state_digest(state["mode"])}
    return {**parts, "combined": state_digest(parts),
        "parameter_scope": "trainable LoRA only; frozen base separately fingerprinted",
        "gradients_excluded": True}


def validate_loading_info(model, loading_info):
    """No random-initialized base gaps or silent checkpoint-key drops."""
    require(isinstance(loading_info, dict), "Model loader did not return loading information")
    require({"missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"} <= set(loading_info),
            "Model loading coverage fields missing")
    def jsonable(value):
        if isinstance(value, dict):
            return {str(k): jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [jsonable(v) for v in sorted(value, key=repr)] if isinstance(value, set) else [jsonable(v) for v in value]
        return value if value is None or isinstance(value, (str, int, float, bool)) else repr(value)
    recorded = jsonable(loading_info)
    missing = set(loading_info.get("missing_keys", []))
    allowed = []
    alias_pair = {"lm_head.weight", "model.language_model.embed_tokens.weight"}
    # At most one omitted alias can be legitimate. Its actual loaded counterpart
    # must exist, be nonmissing, and be the very same Parameter, not a guessed key.
    if len(missing) == 1 and missing <= alias_pair:
        if model.lm_head.weight is model.get_input_embeddings().weight:
            counterpart = (alias_pair - missing).pop()
            if counterpart not in missing:
                allowed = sorted(missing)
    bad = missing - set(allowed)
    require(not bad and not loading_info.get("unexpected_keys") and not loading_info.get("mismatched_keys")
            and not loading_info.get("error_msgs") and not loading_info.get("conversion_errors")
            and not loading_info.get("skipped_pp_keys"), "Base checkpoint loading coverage failed: " + repr(recorded))
    return {"passed": True, "loading_info": recorded, "allowed_exact_tied_missing_aliases": allowed,
            "all_other_missing_unexpected_mismatched_errors_forbidden": True}


def load_training_model(snapshot, seed_bundle, native_receipt):
    """Caller must already have CPU exception/admission, license and budget gates."""
    require(native_receipt["model_id"] == MODEL_ID and native_receipt["model_revision"] == MODEL_REVISION,
            "CPU receipt model identity mismatch")
    require(native_receipt.get("source_sha256") == CPU_SOURCE_SHA, "Wrong native audit source")
    native = cpu_module(); snapshot = Path(snapshot).resolve()
    for name, expected in native.METADATA_SHA.items():
        require(sha_file(snapshot / name) == expected, "Official metadata changed: " + name)
    import torch
    from transformers import Gemma3ForConditionalGeneration, BitsAndBytesConfig
    from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model
    streams = seed_everything(seed_bundle)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model, loading_info = Gemma3ForConditionalGeneration.from_pretrained(str(snapshot), local_files_only=True,
        trust_remote_code=False, quantization_config=quant, device_map={"": 0},
        dtype=torch.bfloat16, attn_implementation="sdpa", output_loading_info=True)
    require(type(model).__name__ == "Gemma3ForConditionalGeneration", "Full Gemma wrapper required")
    loading_coverage = validate_loading_info(model, loading_info)
    resolved = model.config.to_dict()
    static = native.module_config_inventory(json.loads((snapshot / "config.json").read_text()), resolved)
    require(len(model.model.language_model.layers) == 34, "Actual text layers changed")
    require(model.config.get_text_config()._attn_implementation == "sdpa", "Text SDPA setting changed")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    require(not any(parameter.requires_grad for parameter in model.parameters()), "Base not fully frozen before LoRA")
    expected = {item["name"]: item for item in static["modules"]}
    found = {name: module for name, module in model.named_modules() if re.fullmatch(TEXT_MODULE_RE, name)}
    require(set(found) == set(expected) and len(found) == 56, "Anchored text LoRA scope mismatch")
    observed = []
    for name, module in found.items():
        spec = expected[name]
        require((module.in_features, module.out_features) == (spec["in_features"], spec["out_features"]), "Actual module shape drift: " + name)
        require(type(module.weight).__name__ == "Params4bit" and getattr(module, "compute_dtype", None) == torch.bfloat16,
                "Actual NF4/bf16 module not installed: " + name)
        observed.append({"name": name, "class": type(module).__name__, "in_features": module.in_features,
            "out_features": module.out_features, "compute_dtype": str(module.compute_dtype),
            "weight_dtype": str(module.weight.dtype)})
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM", target_modules=TEXT_MODULE_RE))
    names = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        match = re.fullmatch(r"base_model\.model\.(.+)\.lora_[AB]\.default\.weight", name)
        require(match is not None and match.group(1) in expected, "Trainable parameter outside approved text LoRA: " + name)
        names.append(name)
    require(len(names) == 112 and sum(p.numel() for p in model.parameters() if p.requires_grad) == 3506176,
            "LoRA tensor/parameter count mismatch")
    full = model.get_base_model()
    full.config.use_cache = False; full.config.text_config.use_cache = False
    require(all(getattr(layer, "gradient_checkpointing", False) for layer in full.model.language_model.layers),
            "Text checkpointing not enabled")
    require(not any(p.requires_grad for p in full.model.vision_tower.parameters()) and
            not any(p.requires_grad for p in full.model.multi_modal_projector.parameters()), "Vision/projector must stay frozen")
    vision_calls = {"vision_tower": 0, "multi_modal_projector": 0}
    def reject_vision(name):
        def hook(_module, _args):
            vision_calls[name] += 1
            raise RuntimeError("Visual forward prohibited in text-only experiment: " + name)
        return hook
    full.model.vision_tower.register_forward_pre_hook(reject_vision("vision_tower"))
    full.model.multi_modal_projector.register_forward_pre_hook(reject_vision("multi_modal_projector"))
    receipt = {"model_id": MODEL_ID, "model_revision": MODEL_REVISION, "source_sha256": sha_file(__file__),
        "native_cpu_source_sha256": CPU_SOURCE_SHA, "seed_streams": streams, "seed_reset_count": 1,
        "base_checkpoint_loading_coverage": loading_coverage,
        "native_cpu_strict_result": native_receipt.get("passed"),
        "CPU_semantic_exception_and_license_admission_owned_by_caller": True,
        "license": "Gemma; legitimate official access; no acceptance performed by runtime core",
        "modules": observed, "trainable_names": names, "trainable_parameters": 3506176,
        "initial_adapter_sha256": parameter_hash(model), "frozen_base_sha256": frozen_base_hash(model),
        "embedding_class": type(full.get_input_embeddings()).__name__,
        "embedding_dtype": str(full.get_input_embeddings().weight.dtype), "head_dtype": str(full.lm_head.weight.dtype),
        "resolved_config": resolved, "full_wrapper_logits_reference": True,
        "vision_forward_guard_installed": True, "vision_forward_calls": vision_calls,
        "runtime_source_imported_no_license_allowlist": True}
    return model, receipt


def make_optimizer(model):
    import torch
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4,
        betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)


def train_updates(model, encoded_rows, optimizer, *, start_update, target_updates, callback=None, guard=None):
    import torch
    require(type(start_update) is int and type(target_updates) is int and 0 <= start_update <= target_updates,
            "Invalid update interval")
    require(target_updates <= len(encoded_rows) // 4 and len(encoded_rows) in (128, 4096), "Original train count/update ceiling changed")
    device = model.get_input_embeddings().weight.device
    trace = []; model.train()
    for update in range(start_update, target_updates):
        if guard: guard()
        started = time.perf_counter(); optimizer.zero_grad(set_to_none=True); losses = []; lengths = []
        for ids, boundary in encoded_rows[4 * update:4 * (update + 1)]:
            require(0 < boundary < len(ids) <= 8192, "Training truncation forbidden")
            tensor = torch.tensor([ids], device=device); labels = tensor.clone(); labels[:, :boundary] = -100
            loss = model(input_ids=tensor, attention_mask=torch.ones_like(tensor), labels=labels, use_cache=False).loss
            require(math.isfinite(loss.item()), "Nonfinite training loss")
            (loss / 4).backward(); losses.append(loss.item()); lengths.append(len(ids))
        require(len(losses) == 4, "Accumulation must contain exactly four original rows")
        require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.requires_grad), "Nonfinite gradient")
        optimizer.step()
        row = {"update": update + 1, "cursor": 4 * (update + 1), "loss": sum(losses) / 4,
            "seconds": time.perf_counter() - started, "token_lengths": lengths,
            "at": datetime.now(timezone.utc).isoformat()}
        trace.append(row)
        if callback: callback(row)
    return trace


def checkpoint_save(path, model, optimizer, identity, update, cursor):
    import torch
    path = Path(path).resolve()
    require(not path.exists(), "Checkpoint already exists; refuse overwrite")
    require(cursor == 4 * update, "Checkpoint cursor mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial-" + uuid.uuid4().hex)
    temporary.mkdir(exist_ok=False)
    before = hash_training_state(model, optimizer)
    mode_rng = capture_rng_mode(model)
    model.save_pretrained(temporary / "adapter", safe_serialization=True)
    state = {"identity": identity, "update": update, "cursor": cursor, "optimizer": optimizer.state_dict(),
        "scheduler": None, "scaler": None, **mode_rng, "training_state_hashes": before}
    torch.save(state, temporary / "state.pt")
    require(hash_training_state(model, optimizer) == before, "Checkpoint save changed state/RNG/mode")
    files = [{"path": str(p.relative_to(temporary)), "bytes": p.stat().st_size, "sha256": sha_file(p)}
        for p in sorted(temporary.rglob("*")) if p.is_file()]
    manifest = {"schema": "Gemma_complete_LoRA_checkpoint_v1", "identity": identity, "update": update,
        "cursor": cursor, "base_model_id": MODEL_ID, "base_model_revision": MODEL_REVISION,
        "files": files, "training_state_hashes": before, "base_weights_reused_by_reference": True}
    json_write(temporary / "manifest.json", manifest)
    require(not path.exists(), "Checkpoint appeared during save; refuse overwrite")
    temporary.rename(path)
    return {"path": str(path), "manifest_sha256": sha_file(path / "manifest.json"), **manifest}


def checkpoint_load(path, model, optimizer, identity):
    import torch
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    original = Path(path).absolute()
    require(original.is_dir() and not original.is_symlink(), "Checkpoint root must be a real directory")
    path = original.resolve()
    manifest_path = path / "manifest.json"
    require(manifest_path.is_file() and not manifest_path.is_symlink(), "Checkpoint manifest must be a real file")
    manifest = json.loads(manifest_path.read_text())
    require(manifest.get("schema") == "Gemma_complete_LoRA_checkpoint_v1"
            and type(manifest.get("update")) is int and 0 <= manifest["update"] <= 1024
            and manifest.get("cursor") == 4 * manifest["update"], "Checkpoint manifest schema/cursor invalid")
    require(manifest["identity"] == identity and manifest["base_model_id"] == MODEL_ID and
            manifest["base_model_revision"] == MODEL_REVISION, "Checkpoint identity mismatch")
    members = manifest.get("files")
    require(isinstance(members, list) and members, "Checkpoint member manifest empty")
    seen = set()
    for item in members:
        require(isinstance(item, dict) and isinstance(item.get("path"), str)
                and type(item.get("bytes")) is int and item["bytes"] >= 0
                and isinstance(item.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", item["sha256"]), "Invalid checkpoint member pin")
        relative = Path(item["path"])
        require(not relative.is_absolute() and ".." not in relative.parts and str(relative) not in seen, "Unsafe/duplicate checkpoint member")
        seen.add(str(relative))
        candidate = path / relative
        require(candidate.is_file() and not candidate.is_symlink(), "Checkpoint member must be regular and not a symlink")
        source = candidate.resolve(); source.relative_to(path)
        require(source.stat().st_size == item["bytes"] and sha_file(source) == item["sha256"], "Checkpoint member SHA mismatch")
    require({"state.pt", "adapter/adapter_model.safetensors", "adapter/adapter_config.json"} <= seen,
            "Checkpoint manifest omits a mandatory state/adapter member")
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=False)
    require(state["identity"] == identity and state["cursor"] == 4 * state["update"] and
            state["update"] == manifest["update"] and state["cursor"] == manifest["cursor"], "Checkpoint state identity/cursor mismatch")
    require(state["scheduler"] is None and state["scaler"] is None, "Original constant optimizer contract changed")
    result = set_peft_model_state_dict(model, load_file(str(path / "adapter/adapter_model.safetensors")))
    require(not getattr(result, "unexpected_keys", []), "Unexpected adapter keys during restore")
    require(not any("lora_" in name for name in getattr(result, "missing_keys", [])), "Missing LoRA keys during restore")
    optimizer.load_state_dict(state["optimizer"])
    restore_rng_mode(model, state)
    require(hash_training_state(model, optimizer) == state["training_state_hashes"] == manifest["training_state_hashes"],
            "Cold checkpoint numerical state/RNG/mode differs")
    return state


def score_many_native(model, encoder, queries, *, batch_size=8, progress=None, emit=None, should_stop=None):
    require(batch_size == 8, "Formal candidate batch size must remain eight")
    saved = capture_rng_mode(model)
    try:
        return score_many(model, NativeTokenizerAdapter(encoder), queries, 8192, batch_size,
                          progress=progress, emit=emit, should_stop=should_stop)
    finally:
        restore_rng_mode(model, saved)


def score_serial_native(model, encoder, queries, *, emit=None, guard=None):
    saved = capture_rng_mode(model); rows = []; started = time.perf_counter()
    adapter = NativeTokenizerAdapter(encoder)
    try:
        for index, query in enumerate(queries):
            if guard: guard()
            row = score_one(model, adapter, query, 8192); rows.append(row)
            if emit: emit(index, row)
        return rows, {"queries": len(rows), "candidate_sequences": 3 * len(rows),
                      "forward_seconds": sum(r["score_seconds"] for r in rows), "wall_seconds": time.perf_counter() - started}
    finally:
        restore_rng_mode(model, saved)


def old_readout_native(model, ids, suffix, use_embeddings=False):
    import torch
    tail = torch.tensor([suffix], device=ids.device, dtype=torch.long)
    joined = torch.cat([ids, tail], 1)
    kwargs = {"inputs_embeds": model.get_input_embeddings()(joined)} if use_embeddings else {"input_ids": joined}
    with torch.no_grad():
        logits = model(**kwargs, attention_mask=torch.ones_like(joined), use_cache=False,
                       logits_to_keep=len(suffix)+1).logits.float()
        lp = logits[0, :-1].log_softmax(-1).gather(1, tail[0, :, None]).flatten()
    values = lp.tolist()
    require(len(values) == len(suffix) and len(suffix) > 0 and all(math.isfinite(v) for v in values), "Invalid native old-label likelihood")
    log_ppl = -sum(values)/len(values)
    return {"old_token_log_probabilities": values, "old_sequence_tokens": len(values),
            "log_PPL_old": log_ppl, "PPL_old": math.exp(log_ppl) if log_ppl < 709 else None}


def behavior_one_native(model, encoder, payload, old_training_label, *, guard=lambda: None):
    import torch
    native = encoder.encode(payload["system"], payload["user"])
    ids = torch.tensor([native["prefix_ids"]], device=model.get_input_embeddings().weight.device)
    with torch.no_grad():
        embeddings = model.get_input_embeddings()(ids)
    suffix = native["candidates"][old_training_label]["suffix_ids"]
    readout = old_readout_native(model, ids, suffix)
    generated, timing = greedy(model, embeddings, [1, 106], ids=ids, max_new=32, guard=guard)
    return {**readout, "generated": parse_generated(encoder.tokenizer, generated, [1, 106]),
            "generation_times": timing, "native_prefix_tokens": len(native["prefix_ids"])}


# The following functions are appended byte-for-byte from their frozen original
# definitions: normalize, score_one, completion_window, score_many, synchronize,
# greedy, parse_generated. Dedicated AST fixtures verify this reuse.


def normalize(logps,truth):
 require(len(logps)==3 and all(math.isfinite(x) for x in logps),'Invalid candidate scores')
 m=max(logps);w=[math.exp(x-m) for x in logps];p=[x/sum(w) for x in w]
 pred=CANDIDATES[max(range(3),key=lambda i:logps[i])];correct='TRUE' if truth else 'FALSE'
 return {'prediction':pred,'probabilities':dict(zip(CANDIDATES,p)),'Q3':p[CANDIDATES.index(correct)],'R':int(pred==correct),'W':int(pred!=correct and pred!='UNKNOWN'),'U':int(pred=='UNKNOWN'),'logps':dict(zip(CANDIDATES,logps))}


def score_one(model,tokenizer,q,max_length):
 import torch,time
 enc=[candidate_tokens(tokenizer,q['system'],q['user'],y) for y in CANDIDATES]
 require(all(len(ids)<=max_length for ids,_ in enc),'Scoring truncation forbidden')
 device=model.get_input_embeddings().weight.device;output=[];per_token=[];start=time.perf_counter()
 # No padding and no logits for unrelated prompt positions after selection.
 model.eval()
 with torch.inference_mode():
  for ids,boundary in enc:
   tensor=torch.tensor([ids],device=device)
   logits=model(input_ids=tensor,attention_mask=torch.ones_like(tensor),use_cache=False).logits[0,boundary-1:-1].float()
   target=tensor[0,boundary:]
   lp=torch.log_softmax(logits,dim=-1).gather(1,target[:,None]).squeeze(1)
   vals=lp.cpu().tolist();per_token.append(vals);output.append(sum(vals))
 row={**normalize(output,q['truth']),'candidate_tokens':{y:ids[b:] for y,(ids,b) in zip(CANDIDATES,enc)},'token_logps':dict(zip(CANDIDATES,per_token)),'score_seconds':time.perf_counter()-start,'max_tokens':max(len(ids) for ids,_ in enc)}
 return row


def completion_window(length, boundary, width, keep):
    require(0 < boundary < length <= width, 'Invalid completion boundary')
    offset = width - length + boundary - 1 - (width - keep)
    count = length - boundary
    require(0 <= offset and offset + count <= keep - 1, 'Completion window outside retained logits')
    return offset, count


def score_many(model, tokenizer, queries, max_length=8192, batch_size=8, progress=None, emit=None, should_stop=None):
    import torch
    require(batch_size > 0, 'Invalid candidate batch size')
    queries = list(queries)
    groups = defaultdict(list)
    results = [None] * len(queries)
    encoded = []
    prepare_start = time.perf_counter()
    for index, query in enumerate(queries):
        candidates = [candidate_tokens(tokenizer, query['system'], query['user'], y) for y in CANDIDATES]
        maximum = max(len(ids) for ids, _ in candidates)
        require(maximum <= max_length, 'Scoring truncation forbidden')
        encoded.append(candidates)
        groups[((maximum + 511) // 512) * 512].append(index)
    tokenization_seconds = time.perf_counter() - prepare_start
    device = model.get_input_embeddings().weight.device
    model.eval()
    timings = []
    with torch.inference_mode():
        for bucket, indices in sorted(groups.items()):
            items = [(index, candidate, ids, boundary) for index in indices
                     for candidate, (ids, boundary) in enumerate(encoded[index])]
            values = {}
            torch.cuda.synchronize()
            started = time.perf_counter()
            for start in range(0, len(items), batch_size):
                if should_stop and should_stop():
                    raise InterruptedError('Scoring stopped; final training checkpoint and completed buckets retained')
                chunk = items[start:start + batch_size]
                width = max(len(ids) for _, _, ids, _ in chunk)
                keep = max(len(ids) - boundary + 1 for _, _, ids, boundary in chunk)
                tokens = torch.full((len(chunk), width), tokenizer.pad_token_id, dtype=torch.long, device=device)
                mask = torch.zeros_like(tokens)
                for i, (_, _, ids, _) in enumerate(chunk):
                    tokens[i, -len(ids):] = torch.tensor(ids, device=device)
                    mask[i, -len(ids):] = 1
                positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
                logits = model(input_ids=tokens, attention_mask=mask, position_ids=positions,
                               use_cache=False, logits_to_keep=keep).logits
                require(logits.shape[1] == keep, 'Model did not honor retained completion positions')
                for i, (index, candidate, ids, boundary) in enumerate(chunk):
                    offset, count = completion_window(len(ids), boundary, width, keep)
                    part = logits[i, offset:offset + count].float()
                    targets = tokens[i, -count:]
                    lp = torch.log_softmax(part, dim=-1).gather(1, targets[:, None]).squeeze(1)
                    values[(index, candidate)] = lp.cpu().tolist()
                del logits, tokens, mask, positions
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            timings.append({'bucket': bucket, 'queries': len(indices), 'candidate_sequences': len(items),
                            'batch_size': batch_size, 'seconds': elapsed,
                            'mean_three_candidate_seconds': elapsed / len(indices)})
            for index in indices:
                per_token = [values[(index, candidate)] for candidate in range(3)]
                logps = [sum(v) for v in per_token]
                results[index] = {**normalize(logps, queries[index]['truth']),
                    'candidate_tokens': {y: ids[b:] for y, (ids, b) in zip(CANDIDATES, encoded[index])},
                    'token_logps': dict(zip(CANDIDATES, per_token)),
                    'max_tokens': max(len(ids) for ids, _ in encoded[index])}
                if emit:
                    emit(index, results[index])
            if progress:
                progress(timings[-1])
    require(all(result is not None for result in results), 'Incomplete batched scoring')
    return results, {'buckets': timings, 'tokenization_seconds': tokenization_seconds,
                     'forward_seconds': sum(t['seconds'] for t in timings),
                     'queries': len(queries), 'candidate_sequences': 3 * len(queries), 'batch_size': batch_size}


def synchronize():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def greedy(model, x, eos, max_new=32, ids=None, guard=lambda: None, force_steps=False):
    """Continuous prefix once, then only generated IDs with the same KV cache."""
    import torch
    output_ids, times = [], {'F': [], 'd': []}
    n = x.shape[1]
    cache = None
    terminated = False
    with torch.no_grad():
        for i in range(max_new):
            guard(); synchronize(); start = time.monotonic()
            if i == 0:
                kw = {'inputs_embeds': x} if ids is None else {'input_ids': ids}
            else:
                kw = {'input_ids': torch.tensor([[output_ids[-1]]],device=x.device)}
            out = model(**kw, attention_mask=torch.ones((1,n+i),device=x.device,dtype=torch.long),
                        position_ids=(torch.arange(n,device=x.device).unsqueeze(0) if i == 0 else
                                      torch.tensor([[n+i-1]],device=x.device)),
                        past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            next_id = int(out.logits[0,-1].argmax())
            output_ids.append(next_id)
            synchronize(); times['F' if i == 0 else 'd'].append(time.monotonic()-start)
            if next_id in eos:
                terminated = True
                if not force_steps:
                    break
    return {'ids': output_ids, 'terminated': terminated, 'truncated': not terminated}, times


def parse_generated(tokenizer, generated, eos):
    ids = generated['ids']
    text = tokenizer.decode([t for t in ids if t not in eos], skip_special_tokens=False)
    normalized = text.strip().upper()
    label = normalized if normalized in ('TRUE','FALSE','UNKNOWN') and not generated['truncated'] else 'OTHER'
    return {**generated, 'text': text, 'prediction': label}
