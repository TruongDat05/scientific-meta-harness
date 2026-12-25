# Generation pipeline

This pipeline turns the LaTeX source of a paper into pairs of entailed and
refuted claims that pass configured checks against figures, tables, and text.
The semantic checks are model assessments; they do not establish human-verified
annotation accuracy.

## Stages

| Stage | Module in `sysclaim/` | Function | Documentation |
|---|---|---|---|
| 1. Flatten LaTeX | `latex_paper_flattener.py` | `flatten_latex_paper()` | |
| 2. Render figures and tables | `latex_figure_table_extractor.py` | `extract_latex_figures_and_tables()` | |
| 3. Sample evidence bundles | `evidence_bundle_sampler.py` (v1.0.0) | `sample_evidence_bundles()` | [docs](docs/01_Bundle_Sampling_Algorithm.md) |
| 4. Extract the factual inventory | `factual_inventory_extractor.py` (v1.6.0) | `extract_factual_inventory()` | [docs](docs/02_Factual_Inventory_Algorithm.md) |
| 5. Generate entailed claims | `entailed_claim_generator.py` (v2.1.0+sysclaim.1) | `generate_entailed_claims()` | [docs](docs/03_Entailed_Claim_Generation_Algorithm.md) |
| 6. Generate refuted claims | `refuted_claim_generator.py` (v4.4.0) | `generate_refuted_claims()` | [docs](docs/04_Refuted_Claim_Generation_Algorithm.md) |

Stages 1 to 3 use no LLM. Claims are validated against the original evidence inside stages 5 and 6. `sysclaim_pipeline.py` runs all stages in order and saves a checkpoint after each one.

## Setup

Use Linux and Python 3.10+. Run all commands from this folder (`generation_pipeline/`):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Stage 2 also needs a LaTeX engine: either pdfLaTeX (the default) with the `article` class and `preview.sty`, for example from the Ubuntu packages `texlive-latex-base` and `texlive-latex-extra`, or [Tectonic](https://tectonic-typesetting.github.io/) with `--engine tectonic`.

## Run the example

The example runs all six stages on a small fictional paper in `sysclaim/examples/toy_paper/`. It needs no model or API key, because the model responses are scripted. It shows how the pipeline works, not how well a model performs.

```bash
python -m sysclaim sysclaim/examples/toy_paper \
  --output /tmp/sysclaim-demo --mode scripted_demo
```

The result, with one claim pair per reasoning type, is in `/tmp/sysclaim-demo/pipeline_result.json`.
Add `--engine tectonic` when using Tectonic. Choose a new output directory each
time; the runner never overwrites an existing nonempty directory.

## Run on a real paper

Stages 4 to 6 call two models through OpenAI-compatible chat-completions endpoints. The vision model must accept images.

```bash
export SYSCLAIM_TEXT_ENDPOINT='https://text.example/v1/chat/completions'
export SYSCLAIM_TEXT_MODEL='your-text-model'
export SYSCLAIM_TEXT_TOKEN='your-text-token'
export SYSCLAIM_VISION_ENDPOINT='https://vision.example/v1/chat/completions'
export SYSCLAIM_VISION_MODEL='your-vision-model'
export SYSCLAIM_VISION_TOKEN='your-vision-token'

python -m sysclaim /path/to/latex-paper --output /path/to/new-run --mode live
```

The runner reads these environment variables directly and does not load `.env`
files. The output folder must be new or empty. It receives a copy of the paper,
the run configuration, a checkpoint per stage, and `pipeline_result.json`.
A paper can yield fewer claims than requested, or none, when no candidate passes
all checks. An interrupted run cannot be resumed in the same output folder.

To configure each stage, use the Python API:

```python
from sysclaim import PipelineConfig, run_pipeline

config = PipelineConfig(
    sampling={"n_bundles": 8, "seed": 42, "check_image_paths": True},
    entailed={"max_claims_per_type": 1, "max_llm_calls": 40},
    refuted={"max_claims": 1, "max_llm_calls": 20},
)
result = run_pipeline("/path/to/latex-paper", "/path/to/new-run", config=config)
```

`max_llm_calls` applies per bundle for entailed claims and per parent claim for refuted claims. The output is not in the normalized SciVer record format that [`../harness_optimization/`](../harness_optimization/) reads.

## Configuration and historical provenance

The supplied release README reports Qwen3.8-27B for vision/fact extraction and
validation, DeepSeek-4.1-Flash for claim writing, with thinking disabled. It also
reports 8 bundles per paper, seed 42, pair fraction 0.5, exploration rate 0.2,
at most 3 uses per visual, a 2,000-text-token limit, and retention of two-visual
bundles only. Historical request logs, model/backend revisions, and a complete
export/filtering configuration are not included here. These are supplied
descriptions, not independently established reproduction settings.

`PipelineConfig()` instead preserves the supplied runner's generic defaults:
4 bundles, seed 42, and no automatic two-visual-only export filter. Thinking
controls remain stage options; the runner does not disable thinking by default.
The sampler's text-token budget uses a local estimate, not a served model's
tokenizer. See the algorithm documents for the exact options and limitations.

New `run_config.json` files record effective client model names, temperature,
top-p, output limits, transport kind, and an endpoint identity hash with URL
credentials/query/fragment excluded. Backend revisions remain unspecified.
`execution_mode` records the requested workflow. `actual_model_inference` is
`false` for the scripted fixture or a run with no model stages, and `null`
(unverified) for other runs. Callbacks may return fixtures or call a model;
neither a callback nor a configured HTTP endpoint authenticates a backend.
Live pairs therefore use `validation_basis="configured_verifier_assessment"`.

JSON contains absolute asset paths, and claim IDs are local to a bundle. Retain
bundle IDs and parent associations when exporting claims. Failed candidates and
shortfalls remain in stage diagnostics; they are not silently relabeled.

## Local validation corrections

This version rejects an entailed claim when its verifier reports nonempty
`unsupported_fragments`, even if the four main verdicts otherwise pass. Evidence
removal now deletes sources from a fixed full packet: surviving excerpts and
image bytes remain identical, and captions survive image removal. Pair assembly
also checks the refuted label, parent ID, reasoning type, and validation status.
These changes can alter acceptance and request counts compared with the supplied
release. They do not retroactively validate or regenerate the released dataset.

## Tests and provenance

Run `python -m pytest -q` from this folder. The rendering test is skipped when no
LaTeX engine is installed. [`VERIFICATION.md`](VERIFICATION.md) and the manifests
in `sysclaim/` distinguish upstream code from declared local corrections and
record the hash of each module. Imports in the algorithm examples use the
original module names; prefix them with `sysclaim.` in this package.
