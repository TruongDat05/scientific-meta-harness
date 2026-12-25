# Release reorganization and method verification

Checked on 25 December 2026 against the supplied
`sysclaim-release-2026-12-23/sysclaim` tree and repository commit
`243c51411f6e8d464df138e1bb9ba56e06c4b67d`.

## Structure and preservation

The repository now follows the supplied release's `generation_pipeline/`,
`data/`, and `harness_optimization/` layout. Generation is an independent
`sysclaim` package; the harness keeps its `meta_harness` package, baseline,
protocols, scripts, assets, and tests together. Root requirements and pytest
configuration support a combined development environment.

Data documentation preserves the supplied release's wording and figures, as
requested; only the placeholder Hugging Face URL is resolved to the repository's
existing dataset link. No dataset records, labels, normalization manifests,
experimental checkpoints, or credentials were rewritten. Existing local data,
runs, private files, and `.env` remain at their original paths; ignored aliases
make them available from `harness_optimization/`.

Relocating the harness alone preserves its original implementation hash:

```text
3c48e09ebb013bf772e83496516bbe0dadf688f4893bdf68380fd50dbca6305c
```

The subsequent transport correction changes the current hash to:

```text
0c954c56f28c7c7eac882bf28a87c233848316710af844d77ae0d68db516001b
```

All other trusted harness Python modules, all protocol JSON files, and the
baseline are byte-identical to the baseline and supplied release. Old runs
retain their original identity and must use their matching source version;
there is no checkpoint or identity migration.

## Harness method

Code review and offline regressions checked the following invariants:

| Method rule | Implementation and evidence |
| --- | --- |
| Fixed verifier and request controls | `meta_harness/config.py`, `solver.py`, and unchanged experiment protocols bind model, temperature, top-p, seed, output limit, backend and request identity. Candidate code does not choose these values. |
| SEARCH and held-out FINAL separation | `data_workflow.py` audits sample/paper membership; `contracts.py` excludes labels and sample IDs from candidate input. The proposer receives a SEARCH experience view rather than FINAL artifacts. |
| Valid candidate selection | `validation.py` checks candidate structure, provenance and deterministic execution; `ranking.py` excludes ineligible/incomplete candidates and applies the frozen total order. |
| Selection before FINAL | `final.py` recomputes SEARCH order, freezes selected sources plus the baseline, and verifies frozen sources and unchanged SEARCH state during FINAL. |
| Exact scoring | `metrics.py` computes Accuracy and binary Macro-F1 from confusion counts. FINAL summaries pool counts rather than average split F1. |
| Durable evaluation | `evaluation.py` and `evaluation_state.py` reconstruct saved requests, reject mismatched checkpoints, preserve completed answers, and separate FINAL targets/scopes. |
| Honest failure handling | `solver.py` now rejects explicit nonterminal finish reasons, refusals and malformed content before parsing. Existing bounded stage retries and terminal fallback rules remain unchanged. |

The transport bug was present in the supplied release: a truncated or refused
response containing `Answer: yes/no` could previously be scored as a valid model
answer. Mocked transport regressions exercise the corrected behavior, valid
completion compatibility, and absence of unintended HTTP retries. No ranking,
metric formula, prompt layout, candidate contract, SEARCH budget or experiment
split was changed.

Interpretation boundaries remain part of the method:

- Configured terminal `no` assignments contribute to scores after exhausted
  solver retries, including parser-invalid answers. `parse_coverage` includes
  those assignments; `model_parse_coverage`, model prediction counts, and fallback
  counts carry the distinction. An outage is not successful model verification.
- Compare `combined_final` rows only when their `targets` and populations match.
  A summary may include whichever targets are complete for each harness.
- Experiment 1's frozen paper identity is exact JSON content; Experiment 2 uses
  normalized title or exact content fallback. These identity rules are not a
  universal semantic duplicate detector.
- The external proposer is trusted host code. Its provided experience view
  excludes private/FINAL data, but the process is not filesystem-isolated.
  Evaluated candidates run in the separate networkless Bubblewrap sandbox.
- Historical paper results still require exact proposer/backend configurations,
  archived runs and table-to-run mappings. Passing offline tests establishes
  implementation behavior, not an empirical performance guarantee.

## Reproduce checks

From the repository root:

```bash
python -m pytest -q
python harness_optimization/scripts/verify_release.py
```

From `harness_optimization/`, with local normalized data available:

```bash
python -m meta_harness preflight --protocol experiment2 --model offline-audit
python -m meta_harness audit-data --protocol experiment1 --model offline-audit \
  --search-data data/datasets/sciver-data-normalized \
  --final-data data/datasets/sciver-data-normalized
python -m meta_harness audit-data --protocol experiment2 --model offline-audit \
  --search-data data/synthesis_dataset_normalized \
  --final-data data/datasets/sciver-data-normalized
```

Both data audits returned `ready: true`, zero unresolved issues and zero
sample/paper overlap under their configured identity rules. Pillow emitted its
large-image warning for an existing asset; image validation completed. Sandbox
preflight verified Bubblewrap with an isolated runtime. The audits were read-only
and did not change the release's reported dataset figures.

The baseline suite passed 95 tests before changes. The current combined suite
passed **126 tests**, including 17 generation and 26 transport cases. Real toy
rendering used Tectonic with the `pdftocairo` fallback. Environment: Linux,
Python 3.13.13, Pillow 11.3.0, pytest 9.1.1 and requests 2.34.2. PyMuPDF was not
installed, so its renderer path and a fresh dependency installation were not
tested. No live inference, new dataset generation, commit, push or deployment
was performed.

[RELEASE_MANIFEST.json](RELEASE_MANIFEST.json) records supplied-release and
current file digests and declared change categories; the verifier runs offline
without requiring access to the original Downloads folder.
