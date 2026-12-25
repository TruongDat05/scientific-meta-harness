# Upstream release verification (archived)

This is the verification report supplied with the original SySClaim bundle,
not a report of this repository's integration checks. In this archived report,
`SOURCE_MANIFEST.json` refers to `sysclaim/upstream_SOURCE_MANIFEST.json` here. Notebook,
wheel, and pdfLaTeX checks below describe the upstream bundle only.

Verified on 22 December 2026 with Python 3.12 on Linux. The integration version is `0.1.0`; original module versions and SHA-256 digests are recorded in `SOURCE_MANIFEST.json`.

## Completed checks

| Check | Result |
|---|---|
| Original modules | Five stage files match the saved source bytes; the entailed generator changes only its module docstring to the SySClaim name. Algorithm syntax trees match the prior release after module docstrings are excluded. |
| Naming consistency | SySClaim package, imports, CLI, environment variables, documentation, toy title, notebook cells, outputs, and metadata checked. |
| Multi-file flattening | Three source files flattened; section/subsection spans retained; no unresolved includes in the fixture. |
| Local compilation | Actual local pdfLaTeX compilation with shell escape disabled; one workflow figure and two tables rendered. |
| Image outputs | Three nonblank PNGs; the accuracy table was also visually inspected. |
| Sampling | One grounded two-table bundle; no sampler shortfall. |
| Inventory | Four visual observations, four numeric readbacks, one context fact, four alignment links. |
| Generation paths | Direct, parallel, sequential, analytical: one positive and one negative each. |
| Negative gates | Parent associations, same refutation reasoning type, text-only and source-removal verdicts checked for all four pairs. |
| Input preservation | Source project unchanged; repeated refutation leaves the bundle, inventory, and parent claim unchanged. |
| Integration tests | Ten tests passed with `python -m unittest discover -s tests -v`, including the module CLI. |
| Notebook | All 11 code cells executed sequentially; zero errors; three embedded images and four HTML tables saved. |
| Fresh archive | Extracted into a separate folder; the documented module CLI completed all six stages with four scripted pairs. |
| Packaging | Python wheel built successfully from `pyproject.toml` without downloading build dependencies. |

## Scope of the example

The paper is fictional. Model-request responses, including visual readings and judgments, are supplied by `sysclaim_demo.py`. Its transport is restricted to the exact bundled toy sources and raises on unsupported request shapes. It does not call a model or interpret image pixels. Accepted demo pairs carry `execution_mode='scripted_demo'` and `validation_basis='scripted_fixture'`.

Consequently, the checks above establish software integration and exercised acceptance paths. They do not measure annotation correctness, model ability, real-paper yield, or scientific generalization. No live text/vision endpoint was configured or tested. The live path keeps the original model interface and default verification procedures, but real papers can return failures or explicit scientific shortfalls.

## Execution environment details

The base image's TeX installation required a local format/font-map initialization before rendering. Those environment-specific files are outside the release; users need a normally initialized local TeX distribution. The example requires the `article` class and `preview` package. Pillow 13.0.0 and PyMuPDF 1.26.6 were used.

The environment prevented both TCP and IPC socket binding for a separate Jupyter kernel. The notebook was therefore executed cell by cell through an in-process IPython shell, with its actual text, HTML, and PNG outputs captured into the valid notebook document. A separately launched Jupyter kernel was not tested here. The cells use ordinary Python and the same functions exercised by the integration suite.

The default local compiler adapter was verified on Linux. The optional Tectonic engine and Windows-native execution were not verified. Use a working TeX installation appropriate to the project template; the minimal toy paper does not exercise every publisher class, image format, custom float, macro, or appendix layout.
