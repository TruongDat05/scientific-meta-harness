"""SEARCH state schema, identity checks, sealed checkpoints, and loading.

Load and verify completed state here before search_candidates reconciles receipts
and pending sources. This order keeps candidate recovery independent of the driver
and avoids a dependency from state storage back into candidate lifecycle code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

from .config import ProtocolConfig, canonical_sha256
from .evaluation_state import SEARCH_SCOPE
from .experience import RunLayout, atomic_write_json, list_candidate_ids, read_json, verify_candidate_integrity


@dataclass
class SearchState:
    iteration: int = 0
    completed_iterations: int = 0
    patience: int = 0
    best: dict | None = None
    stop_reason: str | None = None
    ranking: list = field(default_factory=list)
    pareto: list = field(default_factory=list)
    candidates: list = field(default_factory=list)
    baseline_evaluated: bool = False
    pending: dict | None = None
    invalid_attempts: int = 0
    proposer_infra_failures: int = 0
    proposer_infra_resume_grants: int = 0
    retry_feedback: dict | None = None
    retry_context: dict | None = None
    proposer_inflight: dict | None = None
    config_identity: str = ""
    minimum_iterations: int = 0
    stop_after_iterations: int | None = None

    def to_dict(self) -> dict:
        data = {field.name: getattr(self, field.name) for field in fields(self)}
        if self.stop_after_iterations is None:
            del data["stop_after_iterations"]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "SearchState":
        return cls(
            iteration=int(data.get("iteration", 0)),
            completed_iterations=int(data.get("completed_iterations", 0)),
            patience=int(data.get("patience", 0)),
            best=data.get("best"),
            stop_reason=data.get("stop_reason"),
            ranking=list(data.get("ranking", [])),
            pareto=list(data.get("pareto", [])),
            candidates=list(data.get("candidates", [])),
            baseline_evaluated=bool(data.get("baseline_evaluated", False)),
            pending=data.get("pending"),
            invalid_attempts=int(data.get("invalid_attempts", 0)),
            proposer_infra_failures=int(data.get("proposer_infra_failures", 0)),
            proposer_infra_resume_grants=int(data.get("proposer_infra_resume_grants", 0)),
            retry_feedback=data.get("retry_feedback"),
            retry_context=data.get("retry_context"),
            proposer_inflight=data.get("proposer_inflight"),
            config_identity=str(data.get("config_identity", "")),
            minimum_iterations=int(data.get("minimum_iterations", 0)),
            stop_after_iterations=data.get("stop_after_iterations"),
        )


def bound_proposer_identity(proposer, config: ProtocolConfig) -> str | None:
    """Return the durable identity of the actual proposer, or the frozen fallback.

    Prefers the live proposer object's bound executable/argv identity (so changing
    ``META_HARNESS_PROPOSER_CMD`` changes the SEARCH state identity and blocks a
    silent resume with a different coding agent). Falls back to the frozen
    ``config.proposer`` identity when the proposer exposes no bound identity (e.g.
    an in-process offline test proposer).
    """
    bound = getattr(proposer, "proposer_identity", None)
    if bound:
        return str(bound)
    if config.proposer:
        return canonical_sha256(config.proposer)
    return None


def _state_identity(layout: RunLayout, config: ProtocolConfig, proposer=None) -> str:
    """Identity that durably binds the persisted SEARCH orchestration state.

    Binds the protocol/config hash, exact prepared split identity, solver/
    generation identity, parser version, frozen candidate entrypoint, the actual
    proposer executable/argv identity, and schema versions so a resumed run can
    prove its baseline/completed iterations/rankings/pending work are all
    compatible before reusing them.
    """
    identities = read_json(layout.identities_json)
    split_sha256 = identities.get("split_sha256")
    if not isinstance(split_sha256, str) or len(split_sha256) != 64:
        raise ValueError("run identities missing a valid split_sha256; refusing resume")
    baseline_sha256 = identities.get("canonical_baseline_sha256")
    if not isinstance(baseline_sha256, str) or len(baseline_sha256) != 64:
        raise ValueError("run identities missing canonical baseline hash; refusing resume")
    return canonical_sha256(
        {
            "protocol_hash": config.hash,
            "parser_version": config.parser["version"],
            "split_schema": config.split["split_schema_version"],
            "split_sha256": split_sha256,
            "canonical_baseline_sha256": baseline_sha256,
            "solver_identity": canonical_sha256(config.solver),
            "backend_identity": read_json(layout.config_dir / "backend.json"),
            "proposer_identity": bound_proposer_identity(proposer, config),
            "entrypoint": config.candidate["entry_symbol"],
            "scope": SEARCH_SCOPE,
            "state_schema": "search_state_v2",
        }
    )


def _verify_prepared_identity(layout: RunLayout, config: ProtocolConfig) -> None:
    """Recompute/verify the prepared split and canonical record artifacts.

    The mutable ``identities.json`` is not trusted alone: the prepared SEARCH
    record membership/order is recomputed and compared against the authoritative
    stored digest. Fails closed instead of reusing tampered records.
    """
    identities = read_json(layout.identities_json)
    from .baseline import verify_canonical_baseline_identity

    verify_canonical_baseline_identity(identities)
    if identities.get("protocol_hash") != config.hash:
        raise ValueError("run identities protocol hash mismatch; refusing to reuse")
    search_payload = read_json(layout.search_records)
    records = search_payload["records"]
    if identities.get("search_records_identity_version") != "records_full_v1":
        raise ValueError("prepared SEARCH records identity version is unsupported")
    actual = canonical_sha256({"records": records})
    stored = identities.get("search_records_sha256")
    if stored and stored != actual:
        raise ValueError("prepared SEARCH records tampered; refusing to reuse")
    if not stored:
        raise ValueError("prepared SEARCH records identity is missing")


def save_search_state(layout: RunLayout, state: dict) -> None:
    """Atomically checkpoint the authoritative SEARCH state (private), sealed.

    A self-referential ``state_digest`` seals the full serialized state (including
    the schema version) so tampering is detected on the next load. The digest
    field is excluded from the digest.
    """
    payload = {"schema_version": "search_state_v2", **state}
    sealed = dict(payload)
    sealed["state_digest"] = None
    digest = canonical_sha256(sealed)
    sealed["state_digest"] = digest
    atomic_write_json(layout.search_state_json, sealed)


def load_search_state(layout: RunLayout) -> dict | None:
    if not layout.search_state_json.exists():
        return None
    data = read_json(layout.search_state_json)
    if data.get("schema_version") != "search_state_v2":
        raise ValueError("search-state.json has an incompatible schema version")
    digest = data.get("state_digest")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("search-state.json is missing or has an invalid integrity seal")
    check = {k: v for k, v in data.items() if k != "state_digest"}
    check["state_digest"] = None
    if canonical_sha256(check) != digest:
        raise ValueError("search-state.json failed its integrity seal (tampered state)")
    return data


def recover_search_state(layout: RunLayout, config: ProtocolConfig, proposer=None) -> SearchState:
    """Load sealed state, bind its identity, and verify recorded archives.

    Receipt and pending-source reconciliation follows in recover_pending_candidate.
    A fresh run returns an empty state without trusting orphaned receipt files.
    """
    _verify_prepared_identity(layout, config)
    expect_identity = _state_identity(layout, config, proposer)
    stored = load_search_state(layout)
    if stored is None:
        return SearchState(config_identity=expect_identity)

    state = SearchState.from_dict(stored)
    if state.config_identity and state.config_identity != expect_identity:
        raise ValueError(
            "SEARCH state identity mismatch (protocol/config/split/solver/parser/"
            "entrypoint changed); refusing to reuse incompatible state"
        )
    state.config_identity = expect_identity
    # Reconcile candidate archive integrity for every recorded candidate.
    for entry in state.candidates:
        cid = entry.get("candidate_id")
        if cid == "baseline":
            continue
        if cid not in list_candidate_ids(layout):
            raise ValueError(f"recovery failed: candidate {cid!r} artifacts missing")
        problems = verify_candidate_integrity(layout, cid)
        if problems:
            raise ValueError(f"recovery failed: candidate {cid!r} artifacts modified: {problems}")
    return state


def checkpoint_search_state(layout: RunLayout, state: SearchState) -> None:
    if not state.config_identity:
        state.config_identity = _state_identity(layout, load_checkpoint_config(layout))
    save_search_state(layout, state.to_dict())
    if state.ranking:
        atomic_write_json(layout.ranking_json, {"ranking": state.ranking})
    if state.pareto:
        atomic_write_json(layout.pareto_json, {"pareto": state.pareto})


def load_checkpoint_config(layout: RunLayout):
    config = ProtocolConfig(read_json(layout.protocol_json))
    if config.hash != read_json(layout.identities_json).get("protocol_hash"):
        raise ValueError("stored resolved protocol identity mismatch")
    return config
