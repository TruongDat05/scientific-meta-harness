# Integration verification

This report covers `meta_harness.data_generation` in this repository.
The original bundle's report is archived in
[`UPSTREAM_VERIFICATION.md`](UPSTREAM_VERIFICATION.md).

## Source fidelity

All nine source modules are bound by SHA-256 in `SOURCE_MANIFEST.json`.
Six modules are byte-identical to the supplied SySClaim folder. The entailed
generator, runner, and scripted transport change only intra-bundle imports
to package-relative imports. The provenance test reverses exactly those
import changes and verifies the original source digests against the preserved
upstream manifest. It runs without needing the original folder.

The six stage algorithms, default gates, public function signatures, and
schemas are retained. Existing top-level harness implementation files and
protocols are unchanged.

## Reproduce checks

From the repository root:

```bash
python -m pytest -q
python -m pytest -q tests/test_sysclaim_data_generation.py tests/test_sysclaim_rendering.py
```

The focused tests check source hashes, isolated project copying, output
preservation, overlap rejection, missing live configuration, and filtering of
failed parent/negative claims while retaining shortfalls. The rendering test
executes the public module CLI, flattens the real multi-file toy paper, renders
three nonblank images, and exercises all four reasoning types with the original
scripted transport. It checks validated parents, parent associations, text-only
and source-removal gates, source preservation, and the fixture execution label.
It skips if neither compiler is available; a compiler with missing TeX packages
or a rendering failure causes a failure rather than a skip.

Review checks ran on Linux with Python 3.13.13, Pillow 11.3.0, Tectonic and
the extractor's `pdftocairo` fallback. The scripted run produced three visuals,
one bundle, four entailed claims and four refuted counterparts (four pairs).
PyMuPDF was not available in that environment. The integrated requirements
retain the existing repository's Pillow pin rather than the upstream release's
Pillow 13 pin; upstream packaging specifies compatibility with Pillow>=10.

## Interpretation

Scripted model responses include predetermined visual readings and verdicts;
they establish exercised software paths, not annotation correctness on real
papers. No live text/vision inference was run. The historical dataset's exact
generation settings and model revisions are not established by these checks.
Notebook execution, wheel packaging, native Windows execution, and pdfLaTeX
were not retested for this integration.
