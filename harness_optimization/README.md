# Harness optimization on SySClaim and SciVer

![SciVer meta-harness workflow](assets/sciver-code-meta-harness-workflow.png)

Search over executable harnesses for multimodal scientific claim verification
while keeping the verifier model fixed. Harnesses select paper context, construct
prompts, and choose evidence layouts. Trusted code validates candidates, attaches
images, and scores answers. SEARCH ranks candidates; freeze archives the selected
harnesses and baseline for held-out FINAL evaluation.

The SySClaim claims used as synthetic SEARCH data are described in
[`../data/`](../data/), and the code that generated them is in
[`../generation_pipeline/`](../generation_pipeline/). This folder does not
depend on either one.

## Quick Start

Use Linux, Python 3.10+, `bubblewrap`, and `prlimit` (`util-linux`).
From this folder (`harness_optimization/`):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m meta_harness --help
```

Tests run offline with synthetic fixtures.

## Code and Workflow

The workflow is **prepare → propose → validate → evaluate → rank → freeze → FINAL**.
Following the separation between the outer search loop and the single-candidate
evaluator in Stanford's
[text-classification reference](https://github.com/stanford-iris-lab/meta-harness/tree/main/reference_examples/text_classification),
the stage drivers select work and the shared evaluator executes it:

| Responsibility | Code |
| --- | --- |
| Audit, prepare, and verify membership, labels, assets, and leakage checks | [data_workflow.py](meta_harness/data_workflow.py) |
| Validate records, resolve assets, and construct `CandidateInput` | [data.py](meta_harness/data.py) |
| Bind and run the proposer command against SEARCH-safe experience | [proposer.py](meta_harness/proposer.py) |
| Validate static rules, representative inputs, determinism, and output provenance | [validation.py](meta_harness/validation.py), [sandbox.py](meta_harness/sandbox.py) |
| Evaluate candidates, reconstruct saved requests, and schedule bounded workers | [evaluation.py](meta_harness/evaluation.py) |
| Bind evaluation identity; validate, load, and write progress and ledger entries | [evaluation_state.py](meta_harness/evaluation_state.py) |
| Parse answers, aggregate exact metrics, and produce safe diagnostics | [metrics.py](meta_harness/metrics.py) |
| Rank by the frozen total order and compute the Pareto frontier | [ranking.py](meta_harness/ranking.py) |
| Drive SEARCH through baseline evaluation, one proposal attempt, pending completion, and stopping decisions | [search.py](meta_harness/search.py) |
| Own `SearchState`, state identity, integrity seals, checkpointing, and completed-state recovery | [search_state.py](meta_harness/search_state.py) |
| Reconcile receipts and rejected/pending sources; archive and complete candidates | [search_candidates.py](meta_harness/search_candidates.py) |
| Freeze the verified winners and baseline; evaluate and summarize held-out targets | [final.py](meta_harness/final.py) |

[cli.py](meta_harness/cli.py) parses operator commands;
[stage_runs.py](meta_harness/stage_runs.py) composes authorized production
dependencies and holds stage locks. [experience.py](meta_harness/experience.py)
owns filesystem layouts, locks, atomic filesystem operations, and candidate
archive seals.
[solver.py](meta_harness/solver.py) owns prompt policy, exact multimodal request
bytes, backend identity, and transport retries.

Suggested reading order:

1. `data_workflow.prepare_external_run`, then the record contract in `data.py`.
2. `search.run_search`, then its baseline/proposal phases and
   `search_candidates.complete_pending_candidate`.
3. `evaluation.evaluate_candidate`, with `metrics.py` for scoring and
   `evaluation_state.py` for durable progress.
4. `search_state.py` and candidate receipt recovery, then `ranking.py` and
   `final.py` for selection, freeze verification, and held-out evaluation.

Both SEARCH and FINAL call that evaluator with an ordered `records` list, trusted
labels, a candidate source, and an explicit scope. It returns completion status,
safe diagnostics, and metrics only when all records are complete. Workers never
write artifacts; one checkpoint owner persists prediction-free aggregates and
ordered completions through `evaluation_state.py`. Saved records still reconstruct
and verify their request hash before reuse. FINAL summaries use
`evaluation_state.load_evaluation_progress` read-only.

The main dependency paths are:

```mermaid
flowchart TD
    search --> search_candidates & search_state & ranking
    search_candidates --> evaluation & search_state & ranking
    final --> evaluation & search_state & ranking & data_workflow
    evaluation --> evaluation_state & metrics & data
    evaluation_state --> metrics & experience
    search_state --> experience
    data_workflow --> data & experience
```

The evaluator also calls the existing sandbox and solver modules.

State loading verifies identity and completed archives before candidate recovery
reconciles receipts and pending sources. Receipt recovery lives with the lifecycle
writes it repairs, so `search_state.py` never imports `search_candidates.py`.
`search_candidates.py` and `data_workflow.py` keep their related recovery and
preparation logic together even though they exceed the suggested module size.

The stage drivers retain their retry decisions: SEARCH retries missing answers
within its invocation budget; ordinary FINAL retries when terminal fallback is
configured. A terminal `no` assignment remains distinct from a model prediction.
Candidate/sandbox failures never become solver fallbacks. FINAL uses separate
target checkpoints and never feeds results back into SEARCH.

## Data Preparation

Obtain records, paper JSON, and images from the authors'
[SciVer repository](https://github.com/QDRhhhh/SciVer) and
[dataset](https://huggingface.co/datasets/chengyewang/SciVer). Each dataset root
needs `papers/`, `images/`, and the record files named by its protocol;
see [data.py](meta_harness/data.py) for the schema. Data and runs are not bundled.

Normalize official test/validation data into a new, nonexistent output directory:

```bash
python scripts/normalize_sciver_dataset.py \
  --source /path/to/sciver-source --output /path/to/new-normalized-sciver
```

Use that directory for the official-data paths below. The SySClaim construction
pipeline is a separate data-generation path; it does not
replace the normalized SciVer snapshots used by the existing experiment
protocols. See the [pipeline README](../generation_pipeline/README.md) for its
input, output, and provenance contract.

<details>
<summary>Local dataset snapshots and checksums</summary>

| File | Records |
| --- | ---: |
| `data/datasets/sciver-data-normalized/valset.json` | 1,000 |
| `data/datasets/sciver-data-normalized/testset.json` | 2,000 |
| `data/synthesis_dataset_normalized/synthesis_dataset.json` | 1,216 |

| Normalization manifest | Schema | SHA-256 |
| --- | --- | --- |
| Official data | `sciver_paper_normalization_v1` | `1fb11eb64548252a14e8d5525a7076da283df6aed4d4cf2f3be6f3aac5a58fb1` |
| Synthetic data | `sciver_synthesis_normalization_v1` | `f0cda7b975dd7792bb641f13527348732b9f72dd0b2c8c7183562c455013df71` |

The synthetic manifest retains 1,216 of 1,240 source records. Checksums identify
local snapshots; upstream dataset revisions remain unspecified. Preparation also
hashes referenced paper/image assets and checks sample/paper overlap.
Protocols declare SciVer source commit `0a97282dec3f500e0b10d12ea4d3b3eaf19993e3`;
this does not establish the downloaded dataset revision.

</details>

## Experiments

| Protocol | SEARCH | FINAL |
| --- | --- | --- |
| [experiment1](meta_harness/protocols/experiment1.json) (default) | 1,000 validation records | 2,000 test records |
| [experiment2](meta_harness/protocols/experiment2.json) | 1,216 synthetic records | 2,000 test + 1,000 validation records |

Both profiles cap SEARCH at ten completed proposal iterations and freeze the top five
eligible non-baseline harnesses plus the baseline. Verifier settings are
temperature 0, `top_p=1`, seed 42, and `max_tokens=8192`.
Select the runtime model with `--model`.

The effective preset is `stop_after_iterations=10`. It stops before the generic
minimum/patience settings at 20 iterations can apply; this preset is a fixed
proposal budget, not a patience-based convergence claim. Invalid-proposal limits
can end SEARCH earlier, and infrastructure failures can leave it blocked.
Use the saved stopping reason and completed iteration count when reporting a run.

## Proposer

[reference_proposer.py](scripts/reference_proposer.py) is a deterministic
section-count sweep demonstrating the command interface. It is not the proposer
used for reported experiments. To use a coding agent, supply an adapter through
`--proposer-command`; see the [instructions](meta_harness/proposer_instructions.md)
and [output schema](meta_harness/proposal_schema.json). The reported adapter,
agent/model version, prompts, and configuration have not been supplied.

## Run Experiments

In Bash, export `API_URL` and, when required, `API_KEY` for your multimodal
verifier; see [.env.example](.env.example). `.env` is not loaded automatically.
The endpoint URL must exclude credentials, query, and fragment. Optional
`API_BACKEND_ID` identifies deployment revisions behind an unchanged URL.
Choose the exact served model and a new run ID:

```bash
read -r -p "Runtime model identifier: " MODEL_ID
read -r -p "New run identifier: " RUN_ID
PROTOCOL=experiment1
SEARCH_DATA=data/datasets/sciver-data-normalized
FINAL_DATA=data/datasets/sciver-data-normalized
```

For Experiment 2, set `PROTOCOL=experiment2` and
`SEARCH_DATA=data/synthesis_dataset_normalized` before continuing.

```bash
PROTOCOL_ARGS=(--protocol "$PROTOCOL" --model "$MODEL_ID")
RUN_ARGS=("${PROTOCOL_ARGS[@]}" --run-id "$RUN_ID")

# Prepare (offline)
python -m meta_harness preflight "${PROTOCOL_ARGS[@]}"
python -m meta_harness audit-data "${PROTOCOL_ARGS[@]}" \
  --search-data "$SEARCH_DATA" --final-data "$FINAL_DATA"
python -m meta_harness prepare "${RUN_ARGS[@]}" \
  --search-data "$SEARCH_DATA" --final-data "$FINAL_DATA"

# SEARCH (live verifier calls; demonstration proposer)
python -m meta_harness search "${RUN_ARGS[@]}" --live-search \
  --workers 4 --stop-after-iterations 10 \
  --proposer-command "python scripts/reference_proposer.py"

# Freeze (offline), then FINAL (live verifier calls)
python -m meta_harness freeze "${RUN_ARGS[@]}" --top-k 5
python -m meta_harness final "${RUN_ARGS[@]}" --live-final \
  --target test --workers 4
```

For Experiment 2, evaluate validation after test finishes:

```bash
python -m meta_harness final "${RUN_ARGS[@]}" --live-final \
  --target validation --workers 4
```

Inspect and summarize offline:

```bash
python -m meta_harness status "${RUN_ARGS[@]}"
python -m meta_harness summarize "${RUN_ARGS[@]}"
```

Rerun SEARCH or FINAL with the same configuration to resume. Changes to the
protocol, model, code, data, backend, or bound proposer identity require a new run;
API-key rotation is compatible. FINAL targets run sequentially.

The folder relocation alone preserves the implementation hash from commit
`243c514`. This release also corrects response handling: explicit truncation,
filtering, refusal, and malformed content cannot be scored as a valid prediction,
even if they contain an `Answer:` marker. This correction changes the
implementation hash. Use the original matching source to resume an old run, or
prepare a new run; identities, checkpoints, and freeze hashes are never rewritten.
Run all commands above from `harness_optimization/`; use absolute
`--runs` paths for a custom artifact directory so every command resolves the
same location. CLI commands, candidate contracts, and artifact schemas are
unchanged. Python callers should import
evaluation from `meta_harness.evaluation`, progress storage from
`meta_harness.evaluation_state`, parsing/metrics from `meta_harness.metrics`,
preparation from `meta_harness.data_workflow`, state loading from
`meta_harness.search_state`, and ranking from `meta_harness.ranking`.
Use `search.run_search` with fakes for offline work. Internal imports have no
compatibility aliases; the forwarding `run_search_offline` entry point is removed.

In the existing development checkout, local `data`, `runs`, `private`, and `.env`
aliases point to their original locations one directory above. These aliases are
ignored by Git. Dataset roots stay at their original absolute paths because
prepared identities bind those paths. Do not move or edit old run artifacts to
make an incompatible run appear resumable. A fresh clone can place its own
datasets under this folder's `data/` and prepare new runs normally.

## Results

Runs are stored in `runs/<protocol_id>/<run_id>/`:

| Artifact | Contents |
| --- | --- |
| `config/` | Resolved protocol, model, data/asset hashes, and backend identity |
| `experience/ranking.json`, `experience/candidates/` | SEARCH rankings, sources, and metrics |
| `freeze/manifest.json` | Selected harnesses and source hashes, including the baseline |
| `private/final-targets/<target>/evaluation-progress/` | FINAL checkpoints |

`final/<target>/results.json` reports Accuracy, Macro-F1, context/request sizes,
and fallback counts. `summarize` checks checkpoint consistency and recomputes
pooled metrics. Context `p95` measures character count, not latency. After
interrupted recovery, inconsistent results/checkpoints are rejected; resume the
same FINAL or `retry-fallback` command to publish matching results.

After bounded retries, both transport failures and parser-invalid responses can
receive the configured terminal `no`. Such assignments contribute to scores;
`parse_coverage` includes them, while `model_parse_coverage` and fallback counts
distinguish genuine parsed model answers. Compare combined rows only when their
completed target lists and record populations match.

## Release Note

These commands execute the workflow. Reproducing the paper's reported results
still requires the paper tables, exact proposer/backend configurations, released run
bundles, and table-to-run mappings. The SySClaim construction source is in
[`../generation_pipeline/`](../generation_pipeline/) with a source manifest and
documented local validation corrections. The exact generation configuration and upstream
dataset revisions for the historical experiment snapshots remain unspecified;
local checksums identify only the snapshots above.
Remote inference may vary, and unresolved solver answers can be scored as `no`
after bounded retries. The external proposer is trusted host code; evaluated
candidates run in a networkless Bubblewrap sandbox.
