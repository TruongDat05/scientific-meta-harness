"""SySClaim's multimodal scientific-claim data pipeline.

It exposes the six SySClaim construction stages and the runner that connects
them.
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

__version__ = "0.2.0"
