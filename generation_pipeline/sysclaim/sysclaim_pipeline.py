"""Six-stage SySClaim construction pipeline with explicit execution provenance.

The runner works on an isolated project copy and checkpoints each finished stage.
Model assessments are not human annotation or evidence of backend authenticity.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .latex_paper_flattener import flatten_latex_paper
from .latex_figure_table_extractor import extract_latex_figures_and_tables
from .evidence_bundle_sampler import sample_evidence_bundles
from .factual_inventory_extractor import VLLMChatClient, extract_factual_inventory
from .entailed_claim_generator import generate_entailed_claims
from .refuted_claim_generator import generate_refuted_claims

__version__ = "0.2.0"
__all__ = ["PipelineConfig", "run_pipeline", "clients_from_env", "prepare_project",
           "save_json", "flatten_latex_paper", "extract_latex_figures_and_tables",
           "sample_evidence_bundles", "extract_factual_inventory",
           "generate_entailed_claims", "generate_refuted_claims", "VLLMChatClient"]


@dataclass
class PipelineConfig:
    """Options passed to each original stage, without weakening its defaults."""
    main_file: str | None = None
    engine: str = "pdflatex"
    tectonic_executable: str = "tectonic"
    compilation_timeout: float = 300
    dpi: int = 160
    visual_types: tuple[str, ...] = ("figure", "table", "chart")
    flatten: dict[str, Any] = field(default_factory=dict)
    sampling: dict[str, Any] = field(default_factory=lambda: {
        "n_bundles": 4, "seed": 42, "check_image_paths": True})
    inventory: dict[str, Any] = field(default_factory=dict)
    entailed: dict[str, Any] = field(default_factory=dict)
    refuted: dict[str, Any] = field(default_factory=dict)


def save_json(path: str | Path, value: Any) -> Path:
    """Atomically checkpoint JSON; never serialize client objects or credentials."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def prepare_project(paper_dir: str | Path, output_dir: str | Path) -> Path:
    """Copy a project before flattening can patch local support files.

    output_dir must be empty or absent and must not contain, or be inside, the
    source project. No existing work is deleted to start a run.
    """
    paper = Path(paper_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if not paper.is_dir():
        raise NotADirectoryError(str(paper))
    if output == paper or output in paper.parents or paper in output.parents:
        raise ValueError("Choose an output directory separate from the source project.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Output must be empty or absent; choose a new run directory.")
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "project"
    # Symlinks can resolve outside the isolated copy; require an ordinary project.
    if any(p.is_symlink() for p in paper.rglob("*")):
        raise ValueError("Project contains symbolic links; materialize its assets first.")
    shutil.copytree(paper, destination)
    return destination


def clients_from_env() -> tuple[VLLMChatClient, VLLMChatClient]:
    """Create text and image-capable clients from SYSCLAIM_TEXT/VISION_* variables."""
    names = [f"SYSCLAIM_{role}_{key}" for role in ("TEXT", "VISION")
             for key in ("ENDPOINT", "MODEL", "TOKEN")]
    missing = [name for name in names if not os.environ.get(name, "").strip()]
    if missing:
        raise ValueError("Missing live configuration: " + ", ".join(missing))
    clients = []
    for role in ("TEXT", "VISION"):
        clients.append(VLLMChatClient(
            endpoint=os.environ[f"SYSCLAIM_{role}_ENDPOINT"],
            resolved_model=os.environ[f"SYSCLAIM_{role}_MODEL"],
            authorization_token=os.environ[f"SYSCLAIM_{role}_TOKEN"],
            supports_images=role == "VISION", temperature=0.0,
        ))
    return clients[0], clients[1]


def _client_provenance(client: Any) -> dict[str, Any]:
    """Record effective client settings without credentials or raw endpoint URLs.

    A callback can contact a real model or return a fixture, so its presence does
    not establish whether inference occurred. HTTP transport likewise records a
    configured backend, not independent verification of that backend.
    """
    endpoint = getattr(client, "endpoint", None)
    endpoint_digest = None
    if isinstance(endpoint, str) and endpoint:
        parsed = urlsplit(endpoint)
        identity = (parsed.scheme.lower(), parsed.hostname, parsed.port, parsed.path)
        endpoint_digest = hashlib.sha256(
            json.dumps(identity, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
    requester = getattr(client, "requester", None)
    transport = ("callback" if callable(requester) else
                 "http" if isinstance(client, VLLMChatClient) else "unknown")
    fields = ("model", "temperature", "top_p", "supports_images", "max_tokens",
              "timeout", "retries")
    settings = {name: getattr(client, name, None) for name in fields}
    return {**settings, "transport": transport,
            "endpoint_identity_sha256": endpoint_digest,
            "backend_revision": None}


def run_pipeline(
    paper_dir: str | Path, output_dir: str | Path, *,
    text_client: VLLMChatClient | None = None,
    vision_client: VLLMChatClient | None = None,
    config: PipelineConfig | None = None,
    mode: str = "live",
) -> dict[str, Any]:
    """Run all six stages, retaining shortfalls and only validated claim pairs.

    live: supplied clients or SYSCLAIM_* environment variables.
    scripted_demo: only the included fictional toy paper; fixture responses are
    supplied to the real inventory/generation functions without model inference.

    Stage errors propagate with completed JSON checkpoints left in output_dir.
    A scientific shortfall is a normal stage result, not an exception. The runner
    does not publish a dataset, retry a paper, or force a desired label.
    """
    if mode not in {"live", "scripted_demo"}:
        raise ValueError("mode must be live or scripted_demo")
    cfg = config or PipelineConfig()
    if not isinstance(cfg, PipelineConfig):
        raise TypeError("config must be PipelineConfig")
    if cfg.engine not in {"pdflatex", "tectonic"}:
        raise ValueError("engine must be pdflatex or tectonic")
    if mode == "scripted_demo" and (text_client is not None or vision_client is not None):
        raise ValueError("Scripted mode creates fixture clients; omit supplied clients.")
    if mode == "live":
        if (text_client is None) != (vision_client is None):
            raise ValueError("Supply both text_client and vision_client, or neither.")
        if text_client is None:
            text_client, vision_client = clients_from_env()
    if "output_path" in cfg.flatten or "main_file" in cfg.flatten:
        raise ValueError("Use the runner's managed output path and config.main_file.")
    if cfg.sampling.get("return_report") is False:
        raise ValueError("The runner requires the sampler report; omit return_report.")
    if mode == "scripted_demo":
        from .sysclaim_demo import assert_toy_project
        assert_toy_project(paper_dir)
    output = Path(output_dir).expanduser().resolve()
    project = prepare_project(paper_dir, output)
    run_configuration = {"mode": mode, "configuration": asdict(cfg)}
    if mode == "live":
        run_configuration["clients"] = {
            "text": _client_provenance(text_client),
            "vision": _client_provenance(vision_client),
        }
    save_json(output / "run_config.json", run_configuration)
    flatten_options={"tectonic_compatible":cfg.engine=="tectonic",**cfg.flatten}
    flattened, structure = flatten_latex_paper(
        project, main_file=cfg.main_file, output_path=project / "flattened.tex",
        **flatten_options)
    save_json(output / "01_structural_index.json", structure)
    if cfg.engine=="pdflatex":
        from .sysclaim_tex_adapter import create_local_tex_adapter
        tex_command=create_local_tex_adapter(output/"_tools")
    else:
        tex_command=cfg.tectonic_executable
    visuals = extract_latex_figures_and_tables(
        flattened, output / "images", tectonic_executable=tex_command,
        dpi=cfg.dpi, compilation_timeout=cfg.compilation_timeout)
    save_json(output / "02_visuals.json", visuals)
    if mode == "scripted_demo":
        from .sysclaim_demo import make_demo_clients
        text_client, vision_client = make_demo_clients(visuals)
        run_configuration["clients"] = {
            "text": _client_provenance(text_client),
            "vision": _client_provenance(vision_client),
        }
        save_json(output / "run_config.json", run_configuration)
    sampling_visuals = [v for v in visuals if v["type"] in cfg.visual_types]
    bundles, sampling_report = sample_evidence_bundles(
        structure, sampling_visuals, **{**cfg.sampling, "return_report": True})
    save_json(output / "03_bundles.json", bundles)
    save_json(output / "03_sampling_report.json", sampling_report)
    inventories, entailed_sets, refuted_sets, pairs = [], [], [], []
    for i, bundle in enumerate(bundles):
        folder = output / "bundles" / f"{i:04d}"
        inventory = extract_factual_inventory(
            bundle, text_client, vision_client=vision_client, **cfg.inventory)
        inventories.append(inventory)
        save_json(folder / "04_inventory.json", inventory)
        entailed = generate_entailed_claims(
            bundle, inventory, planner_client=text_client,
            verbalizer_client=text_client, verifier_client=vision_client, **cfg.entailed)
        entailed_sets.append(entailed)
        save_json(folder / "05_entailed.json", entailed)
        for parent in entailed["claims"]:
            if parent.get("label") != "entailed" or parent.get("validation", {}).get("passed") is not True:
                continue
            negative = generate_refuted_claims(
                bundle, inventory, parent, editor_client=text_client,
                verifier_client=vision_client, **cfg.refuted)
            refuted_sets.append(negative)
            save_json(folder / f"06_refuted_{parent['claim_id']}.json", negative)
            for counterpart in negative["claims"]:
                if (counterpart.get("label") == "refuted"
                        and counterpart.get("parent_claim_id") == parent["claim_id"]
                        and counterpart.get("refutation_reasoning_type") == parent.get("reasoning_type")
                        and counterpart.get("validation", {}).get("passed") is True):
                    pairs.append({"bundle_id": bundle["bundle_id"],
                                  "entailed": parent, "refuted": counterpart,
                                  "execution_mode": mode,
                                  "validation_basis": ("scripted_fixture" if mode == "scripted_demo"
                                                       else "configured_verifier_assessment")})
    result = {
        "execution_mode": mode,
        # Running live mode requests model processing, but callbacks, cached
        # responses and a remote backend cannot be authenticated by this runner.
        # null means unverified; it must never be reported as measured inference.
        "actual_model_inference": False if mode == "scripted_demo" or not bundles else None,
        "inference_status": ("scripted_fixture" if mode == "scripted_demo" else
                             "no_model_stages" if not bundles else "unverified"),
        "client_provenance": run_configuration["clients"],
        "output_dir": str(output), "structural_index": structure, "visuals": visuals,
        "bundles": bundles, "sampling_report": sampling_report,
        "inventories": inventories, "entailed_results": entailed_sets,
        "refuted_results": refuted_sets, "claim_pairs": pairs,
        "summary": {"visuals": len(visuals), "bundles": len(bundles),
                    "entailed_claims": sum(len(x["claims"]) for x in entailed_sets),
                    "refuted_claims": sum(len(x["claims"]) for x in refuted_sets),
                    "validated_pairs": len(pairs)},
    }
    save_json(output / "pipeline_result.json", result)
    return result


def main(argv=None) -> int:
    """Small command-line entry point; live credentials come from environment."""
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--main-file")
    parser.add_argument("--mode",choices=["live","scripted_demo"],default="live")
    parser.add_argument("--engine",choices=["pdflatex","tectonic"],default="pdflatex")
    args=parser.parse_args(argv)
    if args.mode=="scripted_demo":
        from .sysclaim_demo import demo_config
        # With ``python -m sysclaim_pipeline`` this file is __main__, while
        # demo_config imports its canonical module. Recreate the dataclass here
        # so the runner receives this module's PipelineConfig class identity.
        config=PipelineConfig(**asdict(demo_config()))
    else:
        config=PipelineConfig()
    config.engine=args.engine
    if args.main_file:config.main_file=args.main_file
    result=run_pipeline(args.paper,args.output,mode=args.mode,config=config)
    print(json.dumps({"execution_mode":result["execution_mode"],**result["summary"]},indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
