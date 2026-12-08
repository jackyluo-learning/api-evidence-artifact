# Artifact: Recovering Hidden Information from Public API Evidence

This repository accompanies the anonymous submission *Recovering Hidden Information
from Public API Evidence: Training Exposure and Evidence Dependence*. It contains the
synthetic data generator, the fine-tuning and evaluation code, the analysis scripts,
and the recorded results behind the tables and figures in the paper.

All records are synthetic. No real user data, credentials, or model weights are included.

## Layout

| Path | Contents |
|---|---|
| `experiments/relational_schema/` | Synthetic recruiting database, decision rules, and API projections |
| `experiments/exposure_evidence/` | Target pools (A, A', B), query views, LoRA fine-tuning, candidate scoring |
| `experiments/prompt_interventions/` | Query variants for the generation tests (block order, identifier form, `active` field) and their scoring |
| `experiments/prompt_similarity/` | Helper modules imported by the generation tests |
| `cross_model/gemma/`, `cross_model/llama/` | Runtime and worker code used to repeat the study with Gemma and Llama |
| `scripts/` | Analysis and plotting scripts; `scripts/slurm/` holds the batch scripts used on a Slurm cluster |
| `tests/` | Unit tests for the pieces above |
| `results/` | Recorded predictions and aggregate tables (see below) |

## Model names in the files

The files use short arm names. `M_E00` is the control, fine-tuned on replaced
identifiers (A') for both tasks. `M_E10` is exposed on committee eligibility and
`M_E01` is exposed on conflict review; each sees the original identifiers (A) for
that task only.

Query views: `full` (full evidence), `identity` (identifiers only), `rename`
(identifiers renamed at query time), and `new_snapshot` (records updated so that the
judgment reverses). Pools are `A` (seen in fine-tuning) and `B` (held out).

Per-prediction fields: `R` is 1 when the prediction matches the current judgment,
`W` is 1 for the opposite Boolean answer (after a reversal this is the old judgment),
`U` is 1 for `UNKNOWN`, and `Q3` is the probability assigned to the correct label
among the three candidates.

## Results

| Path | Contents | Used in the paper for |
|---|---|---|
| `results/qwen/predictions/r0{1,2,3}/` | Candidate-scoring predictions for every query, one gzip-compressed JSON-lines file per model and replicate, including the prompt and per-candidate log probabilities | All Qwen candidate-scoring results |
| `results/qwen/analysis/` | Per-replicate recovery rates, exposed-minus-control differences, coverage sweeps, and update diagnostics | Exposure, evidence, and update tables |
| `results/qwen/paired_target_stats.json` | Target-level paired differences, bootstrap intervals, and McNemar tests | Intervals and p-values for the exposure comparisons |
| `results/qwen/generation/` | Per-variant rows and summaries for the generation tests | Block order, identifier form, and `active`-field results |
| `results/gemma/`, `results/llama/` | Per-replicate and summary tables for the two additional model families (`O5_*`: candidate scoring; `O7_*`: generation tests) | Cross-model results |
| `results/paper_tables/` | The values as they appear in the paper's tables, with the source of each number | Cross-checking the manuscript |

The seeds for the three replicates are 2167464750, 2899209285, and 592642898.

## Recomputing the paired statistics

No model or GPU is needed. From the repository root:

```bash
python3 scripts/paired_target_stats.py
```

The script reads `results/qwen/predictions/`, pairs each exposed model with its
control on identical queries, and rewrites `results/qwen/paired_target_stats.json`.
It needs only the Python standard library.
The script averages per-replicate differences after rounding them to two decimals,
so a mean can differ from the value printed in the paper by 0.01 percentage points.

## Rerunning training and evaluation

Training and scoring need a GPU and the packages in `requirements.txt`. The entry
point is the study command line:

```bash
python3 -m experiments.exposure_evidence self-check
python3 -m experiments.exposure_evidence prepare --config <config.json> --seeds <seeds.json>
python3 -m experiments.exposure_evidence run --seed 2167464750 --arm M_E00
```

`scripts/slurm/` shows how these commands were launched. The base checkpoints are
public and are pinned by revision in the paper's appendix.

## Notes

- File-system paths, cluster names, and account names in the scripts were replaced by
  placeholders such as `/path/to/project`. Set them for your environment before
  launching jobs.
- Because of those replacements, source hashes recorded inside result files refer to
  the original source tree, not to the files in this repository.
- Fine-tuned adapters and the raw Gemma and Llama prediction files are omitted because
  of their size. The aggregate tables for those models are included.
