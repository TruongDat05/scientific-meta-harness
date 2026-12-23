# SySClaim data-generation pipeline

This directory contains the six-stage SySClaim pipeline copied from
`/mnt/dulieu/Downloads_Linux/SySClaim`. It constructs multimodal scientific
claim pairs from a LaTeX paper project while retaining source locations,
visual evidence, validation records, and explicit scientific shortfalls.

The implementation is deliberately isolated under `meta_harness.data_generation`:
the existing SciVer SEARCH/FINAL harness is not imported, modified, or coupled
to generation. The only integration adjustment is changing the original
top-level imports to package-relative imports so the source-faithful modules
can be executed from this repository. The stage algorithms, public function
names, validation gates, and result schemas are otherwise retained.

## Six stages

| Stage | Module | Public entry point |
| --- | --- | --- |
| 1. Flatten LaTeX | `latex_paper_flattener.py` | `flatten_latex_paper()` |
| 2. Extract figure/table images | `latex_figure_table_extractor.py` | `extract_latex_figures_and_tables()` |
| 3. Sample evidence bundles | `evidence_bundle_sampler.py` | `sample_evidence_bundles()` |
| 4. Extract factual inventories | `factual_inventory_extractor.py` | `extract_factual_inventory()` |
| 5. Generate entailed claims | `entailed_claim_generator.py` | `generate_entailed_claims()` |
| 6. Generate refuted counterparts | `refuted_claim_generator.py` | `generate_refuted_claims()` |

`sysclaim_pipeline.py` runs the stages in this order, checkpoints every
completed stage, and adds a refuted counterpart only when its validated
entailed parent and the counterpart itself pass the original gates. It does
not force a label balance, publish a dataset, or turn a scientific shortfall
into an exception.

## Run

Install the source bundle's data-generation dependencies in the repository
environment:

```bash
python -m pip install -r meta_harness/data_generation/requirements.txt
```

The requirements reuse this repository's Pillow version and add PyMuPDF.
Install a working `tectonic` executable for the commands below. Alternatively,
use `--engine pdflatex` with a local TeX Live distribution including the
`article` class, fonts, and `preview.sty` (for example, Ubuntu packages
`texlive-latex-base` and `texlive-latex-extra`). The default engine is pdfLaTeX.

Run the included scripted fixture without model credentials:

```bash
python -m meta_harness.data_generation \
  meta_harness/data_generation/examples/toy_paper \
  --output /tmp/sysclaim-demo \
  --mode scripted_demo \
  --engine tectonic
```

For a real paper, use live mode and export these six environment variables.
Both endpoints must be full OpenAI-compatible chat-completions URLs. The vision
model must accept image inputs. Substitute your served model names and tokens:

```bash
export SYSCLAIM_TEXT_ENDPOINT='https://text.example/v1/chat/completions'
export SYSCLAIM_TEXT_MODEL='your-text-model'
export SYSCLAIM_TEXT_TOKEN='your-text-token'
export SYSCLAIM_VISION_ENDPOINT='https://vision.example/v1/chat/completions'
export SYSCLAIM_VISION_MODEL='your-vision-model'
export SYSCLAIM_VISION_TOKEN='your-vision-token'
```

The runner reads these variables directly; it does not load `.env` files.

```bash
python -m meta_harness.data_generation \
  /path/to/latex-paper \
  --output /path/to/new-sysclaim-run \
  --mode live \
  --engine tectonic
```

The output directory must be absent or empty. A run preserves the copied input
project, writes `run_config.json`, stage checkpoints, per-bundle inventories
and claims, and `pipeline_result.json`. Existing output is never deleted or
overwritten. Scripted responses are software fixtures and are not scientific
annotations or model-performance measurements.

For per-stage configuration, use the Python API:

```python
from meta_harness.data_generation import PipelineConfig, run_pipeline

config = PipelineConfig(
    engine="tectonic",
    sampling={"n_bundles": 2, "seed": 42, "check_image_paths": True},
    entailed={"max_claims_per_type": 1, "max_llm_calls": 40},
    refuted={"max_claims": 1, "max_llm_calls": 20},
)
result = run_pipeline("/path/to/latex-paper", "/path/to/new-run", config=config)
```

Stage 5's request cap applies per bundle and Stage 6's cap per parent claim;
there is no whole-corpus request cap. Completed checkpoints survive an error,
but the runner does not resume a partially populated output directory. JSON
contains absolute paths, and claim IDs are local to a bundle: retain bundle
and parent IDs when exporting records. Generation output is not the normalized
SciVer record schema consumed by the existing experiments.

## Provenance and algorithm references

`upstream_SOURCE_MANIFEST.json` is the manifest supplied with the source
bundle. `SOURCE_MANIFEST.json` records the source and integrated-file hashes
and the small import-relocation boundary. The four algorithm documents in
[`docs/`](docs/) are copied with the implementation and document the original
module names. Prefix their Python imports with `meta_harness.data_generation.`
when using them here. The upstream verification report is archived separately
in [`UPSTREAM_VERIFICATION.md`](UPSTREAM_VERIFICATION.md); current checks are
described in [`VERIFICATION.md`](VERIFICATION.md).

The resulting public dataset is available at
[TruongDat05/SySClaim on Hugging Face](https://huggingface.co/datasets/TruongDat05/SySClaim).
The local pipeline is the reproducible construction code; downloading the
dataset does not silently change the existing harness's normalized SciVer
snapshots or experiment identities.
