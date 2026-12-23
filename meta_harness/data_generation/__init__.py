"""SySClaim's source-faithful multimodal scientific-claim data pipeline.

This subpackage is intentionally independent from the SciVer meta-harness
SEARCH/FINAL workflow.  It exposes the six SySClaim construction stages and
the integration runner without changing the existing harness contracts.
"""

from .factual_inventory_extractor import VLLMChatClient
from .sysclaim_pipeline import (
    PipelineConfig,
    clients_from_env,
    extract_factual_inventory,
    extract_latex_figures_and_tables,
    flatten_latex_paper,
    generate_entailed_claims,
    generate_refuted_claims,
    prepare_project,
    run_pipeline,
    sample_evidence_bundles,
    save_json,
)

__all__ = [
    "PipelineConfig",
    "VLLMChatClient",
    "clients_from_env",
    "extract_factual_inventory",
    "extract_latex_figures_and_tables",
    "flatten_latex_paper",
    "generate_entailed_claims",
    "generate_refuted_claims",
    "prepare_project",
    "run_pipeline",
    "sample_evidence_bundles",
    "save_json",
]

__version__ = "0.1.0"
