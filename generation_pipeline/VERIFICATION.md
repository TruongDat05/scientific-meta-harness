# Generation verification

Checked on 25 December 2026, Linux, Python 3.13.13 and Pillow 11.3.0.
This report concerns the current `sysclaim` package. The supplied bundle's report
remains archived in [UPSTREAM_VERIFICATION.md](UPSTREAM_VERIFICATION.md).

## Source and local corrections

The package follows `sysclaim-release-2026-12-23/generation_pipeline`.
[sysclaim/SOURCE_MANIFEST.json](sysclaim/SOURCE_MANIFEST.json) records original,
supplied-release, and current SHA-256 digests for all nine stage/runner modules.
The original manifest is preserved in `sysclaim/upstream_SOURCE_MANIFEST.json`.

Seven of the nine module files remain byte-identical to the supplied release.
Two contain declared local changes:

- `entailed_claim_generator.py` rejects contradictory unsupported-fragment
  diagnostics and performs pure-deletion ablations on fixed excerpts/image bytes.
- `sysclaim_pipeline.py` records client configuration without credentials,
  distinguishes requested mode from verified inference, and requires matching
  label/parent/type/validation when assembling claim pairs.

The integration version is `0.2.0`; the corrected entailed generator is
`2.1.0+sysclaim.1`. These corrections can change acceptance and request counts.
They are not described as import-only changes and do not establish that any
historical dataset was generated with the corrected implementation.

## Reproduce checks

From `generation_pipeline/`:

```bash
python -m pytest -q
```

The suite checks provenance hashes, source-preserving project copying,
nonempty-output protection, overlap rejection, live configuration requirements,
claim pairing, and execution metadata. Regression cases reject unsupported
fragments before ablation, keep surviving excerpts unchanged, retain captions
when images are removed, avoid rereading image bytes, and reuse identical reduced
packets only within a claim. A callback/no-bundle run cannot claim real inference;
saved configuration excludes credentials and raw endpoint URLs.

The real rendering test runs the public CLI with Tectonic and `pdftocairo`,
flattens the multi-file fictional paper, renders three nonblank visuals, and
produces four entailed/refuted pairs spanning the four reasoning types. It also
checks parent associations, ablations, fixture labels, and source preservation.
It skips only when neither LaTeX compiler exists; a broken installed compiler
fails the test. PyMuPDF and pdfLaTeX were unavailable in this environment.

Current generation suite: **17 passed**. The repository-wide results and harness
method checks are in [../VERIFICATION.md](../VERIFICATION.md).

## Interpretation

The scripted transport supplies predetermined visual readings and verdicts.
Passing tests demonstrates these software paths, not annotation correctness,
live-model accuracy, or reproduction of the paper's numerical results. No live
text/vision requests, notebook execution, wheel installation, native Windows
execution, or pdfLaTeX run was performed. Historical model/backend revisions and
complete dataset export settings are not established by these checks.
