"""Length-bucketed scoring with the same complete-answer likelihood as scoring.py.

Batch size counts candidate sequences, not questions. Left padding is masked and
position IDs are independent of padding. Only completion prediction positions
are projected to vocabulary logits; no answer token or end token is dropped.
"""
from collections import defaultdict
import time

from experiments.exposure_evidence.scoring import CANDIDATES, candidate_tokens, normalize
from experiments.exposure_evidence.common import require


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
