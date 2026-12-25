# SySClaim: A Pipeline and Dataset for Synthesizing Multimodal Scientific Claims

SySClaim (Synthetic Scientific Claims) constructs entailed and refuted claims from
the text, tables, and figures of scientific papers. This repository contains the
generation pipeline, dataset documentation, and experiments that optimize the
inference harness of fixed LLM verifiers. Generated claims pass configured
model-based checks; this does not establish human-verified annotation accuracy.

## Repository structure

| Folder | Contents |
|---|---|
| [`generation_pipeline/`](generation_pipeline/) | Six construction stages, evidence checks, a scripted example, algorithm documentation, and independent tests. |
| [`data/`](data/) | Access to the 1,240 claims (Hugging Face) and raw data from about 55,000 papers (upon request), as described in the supplied release. |
| [`harness_optimization/`](harness_optimization/) | Code for the harness-optimization experiment: search on SySClaim or on SciVer validation data, and evaluation on SciVer. |

The folders follow the order of the work: the pipeline produces the claims described in `data/`, and `harness_optimization/` uses those claims as development data. Each folder has its own README.

## Setup and verification

Use Linux and Python 3.10+. Each workflow has its own requirements and commands.
For a combined development environment, run from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python harness_optimization/scripts/verify_release.py
```

Generation rendering additionally needs pdfLaTeX or Tectonic. Harness candidate
execution requires `bubblewrap` and `prlimit`; see the component READMEs.
Tests use offline fixtures. The scripted example demonstrates the software
workflow and does not measure model performance.

The organization follows the supplied `sysclaim-release-2026-12-23` bundle.
Local validation corrections are recorded in the
[verification report](VERIFICATION.md) and [file manifest](RELEASE_MANIFEST.json).
The harness protocols, selection rules, scoring formulas, and baseline are
retained. A transport correction rejects truncated/refused responses before
scoring and changes the implementation hash; old runs require their matching
source version. Dataset files and stored run identities are preserved.

## License

Code is released under the MIT License. The SySClaim claims and annotations are released under CC BY 4.0. Content taken from the source papers (text, figures, and tables) keeps its original license.
