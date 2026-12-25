"""Audit source datasets, prepare disjoint stages, and verify prepared data.

Source bytes and referenced assets are bound before evaluation. SEARCH artifacts
exclude labels and held-out membership; implementation identity is never migrated.
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from .baseline import canonical_baseline_sha256
from .config import ProtocolConfig, canonical_sha256, implementation_sha256, sha256_bytes
from .data import (
    DataError, EvidenceRef, ValidatedSciVerRecord, image_relative_path,
    derive_paper_identity, paper_caption, read_paper_json, resolve_image,
    resolve_paper_bytes, validate_paper_path, validate_records, validate_safe_basename,
)
from .experience import atomic_write_json

EXTERNAL_DATASET_ALLOCATION = "external_search_multi_final_v1"


def dataset_identity(data_root: Path, *, expected_record_count: int | None = None) -> dict:
    root = Path(data_root).resolve()
    test_path = root / "testset.json"
    if not test_path.is_file():
        raise DataError(f"dataset testset.json not found: {test_path}")
    val_path = root / "valset.json"
    identity = {
        "testset_sha256": sha256_bytes(test_path.read_bytes()),
        "valset_sha256": sha256_bytes(val_path.read_bytes()) if val_path.is_file() else None,
        "normalization_manifest_sha256": None,
    }
    manifest_path = root / "normalization-manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise DataError("normalization manifest is unreadable") from exc
        output = manifest.get("output", {})
        if manifest.get("schema_version") != "sciver_paper_normalization_v1":
            raise DataError("normalization manifest schema mismatch")
        if output.get("testset_sha256") != identity["testset_sha256"]:
            raise DataError("normalization manifest does not bind testset.json")
        if output.get("valset_sha256") != identity["valset_sha256"]:
            raise DataError("normalization manifest does not bind valset.json")
        if expected_record_count is not None and output.get("record_count") != expected_record_count:
            raise DataError("normalization manifest record count mismatch")
        identity["normalization_manifest_sha256"] = sha256_bytes(manifest_path.read_bytes())
    return identity


def verify_dataset_identity(data_root: Path, stored: dict) -> None:
    if dataset_identity(data_root) != stored:
        raise DataError("prepared dataset identity mismatch")


def _store_public_record(rec: ValidatedSciVerRecord, image_paths: tuple[str, ...]) -> dict:
    return {
        "sample_id": rec.sample_id,
        "paper_id": rec.paper_id,
        "claim_type": rec.claim_type,
        "claim": rec.claim,
        "requested_section_ids": list(rec.requested_section_ids),
        "paper_sections": [
            {
                "section_id": s.section_id,
                "parent_section_id": s.parent_section_id,
                "section_name": s.section_name,
                "text": s.text,
            }
            for s in rec.section_list
        ],
        "captions": list(rec.captions),
        "images": list(image_paths),
        "evidence": [
            {
                "item_type": e.item_type,
                "item": e.item,
                **({"width": e.width, "height": e.height}
                   if e.width is not None and e.height is not None else {}),
            }
            for e in rec.evidence
        ],
    }


def _image_paths(raw: dict) -> tuple[str, ...]:
    """Persist paths below images/ so equal basenames in subtrees stay distinct."""
    if raw["claim_type"] in ("direct", "analytical"):
        return (image_relative_path(raw["image_path"], "stored record"),)
    return (
        image_relative_path(raw["item1_path"], "stored record item1"),
        image_relative_path(raw["item2_path"], "stored record item2"),
    )


def uses_external_datasets(config: ProtocolConfig) -> bool:
    return config.split.get("allocation_algorithm") == EXTERNAL_DATASET_ALLOCATION


def final_target_specs(config: ProtocolConfig) -> dict[str, dict]:
    targets = config.final.get("targets")
    if not isinstance(targets, dict) or not targets:
        raise DataError("the protocol must declare FINAL targets")
    checked: dict[str, dict] = {}
    for target, spec in targets.items():
        validate_safe_basename(target, "FINAL target")
        if not isinstance(spec, dict):
            raise DataError(f"FINAL target {target!r} has an invalid specification")
        record_file = validate_safe_basename(spec.get("record_file"), "record file")
        record_count = spec.get("record_count")
        if isinstance(record_count, bool) or not isinstance(record_count, int) or record_count < 1:
            raise DataError(f"FINAL target {target!r} has an invalid record_count")
        checked[target] = {"record_file": record_file, "record_count": record_count}
    return checked


def _read_record_file(data_root: Path, record_file: str) -> tuple[list[dict], bytes]:
    record_file = validate_safe_basename(record_file, "record file")
    path = Path(data_root).resolve() / record_file
    if not path.is_file():
        raise DataError(f"dataset record file not found: {path}")
    raw_bytes = path.read_bytes()
    try:
        records = json.loads(raw_bytes.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise DataError(f"dataset record file is not valid JSON: {path}: {exc}") from exc
    if not isinstance(records, list):
        raise DataError(f"dataset record file root must be a list: {path}")
    return records, raw_bytes


def _audit_issue(store: dict[str, dict], kind: str, index: int | None, message: str) -> None:
    row = store.setdefault(kind, {"count": 0, "examples": []})
    row["count"] += 1
    if len(row["examples"]) < 5:
        row["examples"].append({"record": index, "message": message})


def _audit_dataset(
    name: str,
    records: list[dict],
    data_root: Path,
    config: ProtocolConfig,
) -> tuple[dict, set[str], set[str]]:
    """Audit a source without editing it or inventing mappings/repairs."""
    issues: dict[str, dict] = {}
    sample_positions: dict[str, int] = {}
    paper_identities: set[str] = set()
    paper_identity_sources: dict[str, str] = {}
    reported_paper_duplicates: set[tuple[str, str]] = set()
    image_paths: list[str] = []

    for index, raw in enumerate(records):
        if not isinstance(raw, dict):
            _audit_issue(issues, "invalid_record", index, "record is not a JSON object")
            continue
        paper_id = raw.get("paperid")
        paper = None
        paper_identity = None
        try:
            if not isinstance(paper_id, str) or not paper_id:
                raise DataError("paperid must be a non-empty string")
            validate_paper_path(data_root, paper_id, raw.get("paper_path"))
            paper_bytes = resolve_paper_bytes(data_root, paper_id)
            paper = read_paper_json(paper_bytes, paper_id)
            paper_identity = derive_paper_identity(
                paper_bytes, config.split["paper_identity_version"]
            )
            paper_identities.add(paper_identity)
            previous_paper_id = paper_identity_sources.get(paper_identity)
            if previous_paper_id is None:
                paper_identity_sources[paper_identity] = paper_id
            elif previous_paper_id != paper_id:
                duplicate = tuple(sorted((previous_paper_id, paper_id)))
                if duplicate not in reported_paper_duplicates:
                    reported_paper_duplicates.add(duplicate)
                    _audit_issue(
                        issues,
                        "duplicate_paper_identity",
                        index,
                        f"paper {paper_id!r} has the same source identity as {previous_paper_id!r}",
                    )
        except DataError as exc:
            _audit_issue(issues, "missing_or_invalid_paper", index, str(exc))

        if paper is not None:
            sections = paper.get("sections")
            section_ids = {
                section.get("section_id")
                for section in sections
                if isinstance(section, dict) and isinstance(section.get("section_id"), str)
            } if isinstance(sections, list) else set()
            refs = raw.get("section")
            if not isinstance(refs, list) or not refs:
                _audit_issue(
                    issues, "missing_sections", index,
                    f"record for paper {paper_id!r} has no requested sections",
                )
            else:
                for section_id in refs:
                    if section_id not in section_ids:
                        _audit_issue(
                            issues, "missing_sections", index,
                            f"requested section {section_id!r} is absent from paper {paper_id!r}",
                        )

            specs = (
                (("type", "item", "image_path"),)
                if raw.get("claim_type") in ("direct", "analytical")
                else (("item1_type", "item1", "item1_path"),
                      ("item2_type", "item2", "item2_path"))
            )
            for type_key, item_key, path_key in specs:
                item_type, item = raw.get(type_key), raw.get(item_key)
                try:
                    if not isinstance(item_type, str) or not isinstance(item, str):
                        raise DataError(f"invalid evidence identity {item_type!r}:{item!r}")
                    paper_caption(paper, item_type, item, paper_id)
                except DataError as exc:
                    _audit_issue(issues, "missing_evidence", index, str(exc))
                try:
                    relative = image_relative_path(raw.get(path_key), f"record[{index}]")
                    image_paths.append(relative)
                    resolve_image(data_root, raw.get(path_key), f"record[{index}]")
                except DataError as exc:
                    _audit_issue(issues, "missing_or_unsafe_image", index, str(exc))

            if paper_identity is not None:
                try:
                    identity_payload = {
                        "identity_version": config.split["sample_identity_version"],
                        "paper_identity": paper_identity,
                        "request_id": raw.get("request_id"),
                        "claim_type": raw.get("claim_type"),
                        "claim": raw.get("claim"),
                        "section": raw.get("section"),
                        "evidence": [
                            {"type": raw.get(type_key), "item": raw.get(item_key)}
                            for type_key, item_key, _ in specs
                        ],
                    }
                    sample_id = (
                        f"{config.split['sample_identity_version']}:"
                        f"{canonical_sha256(identity_payload)}"
                    )
                except (KeyError, TypeError, ValueError):
                    pass
                else:
                    previous = sample_positions.get(sample_id)
                    if previous is not None:
                        _audit_issue(
                            issues, "duplicate_sample_identity", index,
                            f"same sample identity as record {previous}",
                        )
                    else:
                        sample_positions[sample_id] = index

        try:
            validate_records([raw], data_root, config)
        except DataError as exc:
            message = str(exc)
            known = (
                "requested section" in message
                or "'section' must" in message
                or "has no chart" in message
                or "has no table" in message
                or "image" in message and ("not found" in message or "safe relative" in message)
                or "paper file not found" in message
            )
            if not known:
                _audit_issue(issues, "validation_error", index, message)

    by_basename: dict[str, set[str]] = {}
    for relative in image_paths:
        by_basename.setdefault(PurePosixPath(relative).name, set()).add(relative)
    collisions = [
        {"basename": basename, "paths": sorted(paths)[:10], "path_count": len(paths)}
        for basename, paths in sorted(by_basename.items())
        if len(paths) > 1
    ]
    report = {
        "name": name,
        "data_root": str(Path(data_root).resolve()),
        "record_count": len(records),
        "unique_sample_identity_count": len(sample_positions),
        "paper_count": len(paper_identities),
        "issues": issues,
        "image_basename_collision_count": len(collisions),
        "image_basename_collision_examples": collisions[:5],
    }
    return report, set(sample_positions), paper_identities


def audit_sources(
    search_root: Path,
    final_root: Path,
    config: ProtocolConfig,
) -> dict:
    """Read-only audit for the configured SEARCH and FINAL sources."""
    if not uses_external_datasets(config):
        raise DataError("the selected protocol does not use external datasets")
    search_file = validate_safe_basename(config.split.get("search_file"), "record file")
    targets = final_target_specs(config)
    sources: dict[str, tuple[list[dict], Path]] = {}
    search_records, _ = _read_record_file(search_root, search_file)
    sources["search"] = (search_records, Path(search_root))
    for target, spec in targets.items():
        records, _ = _read_record_file(final_root, spec["record_file"])
        sources[target] = (records, Path(final_root))

    reports: dict[str, dict] = {}
    sample_sets: dict[str, set[str]] = {}
    paper_sets: dict[str, set[str]] = {}
    for name, (records, root) in sources.items():
        report, sample_ids, paper_ids = _audit_dataset(name, records, root, config)
        expected = (
            int(config.split["search_size"])
            if name == "search" else targets[name]["record_count"]
        )
        if len(records) != expected:
            _audit_issue(
                report["issues"], "record_count_mismatch", None,
                f"expected {expected} records, found {len(records)}",
            )
        reports[name] = report
        sample_sets[name] = sample_ids
        paper_sets[name] = paper_ids

    overlaps = []
    names = list(sources)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1:]:
            sample_overlap = sample_sets[left] & sample_sets[right]
            paper_overlap = paper_sets[left] & paper_sets[right]
            overlaps.append({
                "left": left,
                "right": right,
                "sample_count": len(sample_overlap),
                "paper_count": len(paper_overlap),
                "sample_examples": sorted(sample_overlap)[:5],
                "paper_examples": sorted(paper_overlap)[:5],
            })

    issue_count = sum(
        item["count"]
        for report in reports.values()
        for item in report["issues"].values()
    )
    overlap_count = sum(row["sample_count"] + row["paper_count"] for row in overlaps)
    return {
        "schema_version": "source_audit_v1",
        "protocol_id": config.protocol_id,
        "sources": reports,
        "overlaps": overlaps,
        "unresolved_issue_count": issue_count + overlap_count,
        "ready": issue_count == 0 and overlap_count == 0,
    }


def _referenced_asset_identity(data_root: Path, records: list[dict]) -> dict:
    """Bind every paper/image byte referenced by a source record file."""
    data_root = Path(data_root).resolve()
    assets: dict[str, str] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise DataError(f"record[{index}]: not a JSON object")
        paper_id = record.get("paperid")
        if not isinstance(paper_id, str) or not paper_id:
            raise DataError(f"record[{index}]: 'paperid' must be a non-empty string")
        paper_bytes = resolve_paper_bytes(data_root, paper_id)
        assets[f"papers/{paper_id}.json"] = sha256_bytes(paper_bytes)
        path_keys = (
            ("image_path",)
            if record.get("claim_type") in ("direct", "analytical")
            else ("item1_path", "item2_path")
        )
        for path_key in path_keys:
            raw_path = record.get(path_key)
            relative = image_relative_path(raw_path, f"record[{index}]:{path_key}")
            image = resolve_image(data_root, raw_path, f"record[{index}]:{path_key}")
            assets[f"images/{relative}"] = sha256_bytes(image.read_bytes())
    ordered = [{"path": path, "sha256": assets[path]} for path in sorted(assets)]
    return {
        "referenced_asset_count": len(ordered),
        "referenced_assets_identity_version": "referenced_files_v1",
        "referenced_assets_sha256": canonical_sha256({"assets": ordered}),
    }


def _source_identity(data_root: Path, record_file: str, records: list[dict], raw_bytes: bytes) -> dict:
    return {
        "data_root": str(Path(data_root).resolve()),
        "record_file": record_file,
        "record_count": len(records),
        "record_sha256": sha256_bytes(raw_bytes),
        **_referenced_asset_identity(data_root, records),
    }


def prepare_external_run(
    search_root: Path,
    final_root: Path,
    config: ProtocolConfig,
    layout,
    run_id: str,
) -> dict:
    """Prepare separate SEARCH and independently resumable FINAL targets."""
    audit = audit_sources(search_root, final_root, config)
    if not audit["ready"]:
        counts = {
            name: {kind: item["count"] for kind, item in report["issues"].items()}
            for name, report in audit["sources"].items()
            if report["issues"]
        }
        raise DataError(
            "source audit has unresolved issues; preparation refused: "
            f"{counts}; run 'python -m meta_harness audit-data' for details"
        )

    search_root = Path(search_root).resolve()
    final_root = Path(final_root).resolve()
    search_file = validate_safe_basename(config.split["search_file"], "record file")
    target_specs = final_target_specs(config)
    search_raw, search_bytes = _read_record_file(search_root, search_file)
    target_raw: dict[str, list[dict]] = {}
    target_bytes: dict[str, bytes] = {}
    for target, spec in target_specs.items():
        target_raw[target], target_bytes[target] = _read_record_file(
            final_root, spec["record_file"]
        )

    search_validated = validate_records(search_raw, search_root, config)
    target_validated = {
        target: validate_records(target_raw[target], final_root, config)
        for target in target_specs
    }

    def prepare_records(records_raw, validated, *, include_labels: bool) -> list[dict]:
        output = []
        for record in validated:
            raw = _raw_for_id(records_raw, record)
            item = _store_public_record(record, _image_paths(raw))
            if include_labels:
                item["label"] = record.label
            output.append(item)
        return output

    search_records = prepare_records(search_raw, search_validated, include_labels=False)
    final_records = {
        target: prepare_records(target_raw[target], target_validated[target], include_labels=True)
        for target in target_specs
    }

    def membership(records: list[ValidatedSciVerRecord]) -> dict:
        return {
            "sample_ids": [record.sample_id for record in records],
            "paper_identities": sorted({record.paper_identity for record in records}),
            "sample_count": len(records),
            "paper_count": len({record.paper_identity for record in records}),
        }

    split = {
        "allocation_algorithm": EXTERNAL_DATASET_ALLOCATION,
        "split_schema_version": config.split["split_schema_version"],
        "split_seed": config.split.get("seed"),
        "SEARCH": membership(search_validated),
        "FINAL_TARGETS": {
            target: membership(target_validated[target]) for target in target_specs
        },
    }
    split["split_sha256"] = canonical_sha256(split)
    data_sources = {
        "search": _source_identity(search_root, search_file, search_raw, search_bytes),
        "final_root_identity": dataset_identity(final_root),
        "final_targets": {
            target: _source_identity(
                final_root, spec["record_file"], target_raw[target], target_bytes[target]
            )
            for target, spec in target_specs.items()
        },
    }

    from .experience import write_run_initial

    layout.ensure_dirs()
    write_run_initial(
        layout, run_id, config, search_root,
        data_roots={"search": str(search_root), "final": str(final_root)},
        final_targets=tuple(target_specs),
    )
    atomic_write_json(layout.protocol_json, config.to_dict())
    atomic_write_json(
        layout.identities_json,
        {
            "schema_version": "run_v1",
            "protocol_hash": config.hash,
            "implementation_sha256": implementation_sha256(),
            "split_sha256": split["split_sha256"],
            "search_records_identity_version": "records_full_v1",
            "search_records_sha256": canonical_sha256(
                {"records": search_records}
            ),
            "final_target_records_sha256": {
                target: canonical_sha256({"target": target, "records": records})
                for target, records in final_records.items()
            },
            "sample_identity_version": config.split["sample_identity_version"],
            "paper_identity_version": config.split["paper_identity_version"],
            "canonical_baseline_sha256": canonical_baseline_sha256(),
            "search_labels_sha256": canonical_sha256({
                record.sample_id: {"label": record.label, "claim_type": record.claim_type}
                for record in search_validated
            }),
            "data_sources": data_sources,
        },
    )
    atomic_write_json(layout.provenance_json, config.provenance)
    atomic_write_json(layout.split_manifest, split)
    atomic_write_json(
        layout.labels_json,
        {
            record.sample_id: {"label": record.label, "claim_type": record.claim_type}
            for record in search_validated
        },
    )
    atomic_write_json(
        layout.search_records,
        {"schema_version": "records_v1", "records": search_records},
    )
    for target, records in final_records.items():
        atomic_write_json(
            layout.final_target_records(target),
            {"schema_version": "records_v1", "target": target, "records": records},
        )
    final_memberships = {
        target: [record.sample_id for record in target_validated[target]]
        for target in target_specs
    }
    atomic_write_json(
        layout.search_safe_manifest,
        {
            "schema_version": "search_safe_manifest_v1",
            "search_sample_ids": [record.sample_id for record in search_validated],
            "search_paper_identities": split["SEARCH"]["paper_identities"],
            "search_sample_count": len(search_validated),
            "search_paper_count": split["SEARCH"]["paper_count"],
            "final_commitment": canonical_sha256({"final_targets": final_memberships}),
            "final_selectivity_note": "opaque commitment only; final memberships are not exposed",
        },
    )
    return split


def verify_external_dataset_identity(
    layout,
    config: ProtocolConfig,
    *,
    search_root: Path | None = None,
    final_root: Path | None = None,
) -> None:
    if not uses_external_datasets(config):
        raise DataError("prepared run does not use external datasets")
    identities = json.loads(layout.identities_json.read_text(encoding="utf-8"))
    from .baseline import verify_canonical_baseline_identity

    verify_canonical_baseline_identity(identities)
    if identities.get("protocol_hash") != config.hash:
        raise DataError("prepared protocol identity mismatch")
    if canonical_sha256(json.loads(layout.protocol_json.read_text(encoding="utf-8"))) != config.hash:
        raise DataError("stored resolved protocol identity mismatch")
    if identities.get("implementation_sha256") != implementation_sha256():
        raise DataError("prepared implementation source identity mismatch")
    split = json.loads(layout.split_manifest.read_text(encoding="utf-8"))
    split_hash = split.pop("split_sha256", None)
    if split_hash != identities.get("split_sha256") or canonical_sha256(split) != split_hash:
        raise DataError("prepared split identity mismatch")
    labels = json.loads(layout.labels_json.read_text(encoding="utf-8"))
    if canonical_sha256(labels) != identities.get("search_labels_sha256"):
        raise DataError("prepared SEARCH label identity mismatch")
    sources = identities.get("data_sources")
    if not isinstance(sources, dict):
        raise DataError("prepared data source identities are missing")
    entries = [sources.get("search")]
    target_entries = sources.get("final_targets")
    if not isinstance(target_entries, dict):
        raise DataError("prepared FINAL source identities are missing")
    search_entry = sources.get("search")
    if not isinstance(search_entry, dict):
        raise DataError("prepared SEARCH source identity is missing")
    bound_search_root = Path(search_entry.get("data_root", "")).resolve()
    final_roots = {
        str(Path(entry.get("data_root", "")).resolve())
        for entry in target_entries.values() if isinstance(entry, dict)
    }
    if len(final_roots) != 1:
        raise DataError("prepared FINAL roots are inconsistent")
    bound_final_root = Path(next(iter(final_roots))).resolve()
    run = json.loads(layout.run_json.read_text(encoding="utf-8"))
    if run.get("protocol_hash") != config.hash or run.get("protocol_id") != config.protocol_id:
        raise DataError("prepared run protocol identity mismatch")
    run_roots = run.get("data_roots")
    if Path(run.get("data_root", "")).resolve() != bound_search_root:
        raise DataError("prepared run SEARCH root does not match its source identity")
    if not isinstance(run_roots, dict):
        raise DataError("prepared run data root bindings are missing")
    if Path(run_roots.get("search", "")).resolve() != bound_search_root:
        raise DataError("prepared run SEARCH root does not match its source identity")
    if Path(run_roots.get("final", "")).resolve() != bound_final_root:
        raise DataError("prepared run FINAL root does not match its source identity")
    if search_root is not None and Path(search_root).resolve() != bound_search_root:
        raise DataError("actual SEARCH root does not match the prepared SEARCH root")
    if final_root is not None and Path(final_root).resolve() != bound_final_root:
        raise DataError("actual FINAL root does not match the prepared FINAL root")
    entries.extend(target_entries.values())
    for stored in entries:
        if not isinstance(stored, dict):
            raise DataError("prepared source identity is invalid")
        root = Path(stored.get("data_root", ""))
        records, raw_bytes = _read_record_file(root, stored.get("record_file"))
        current = _source_identity(root, stored["record_file"], records, raw_bytes)
        if current != stored:
            raise DataError(
                f"prepared dataset identity mismatch for {stored.get('record_file')!r}"
            )
    final_root_entry = sources.get("final_root_identity")
    if not isinstance(final_root_entry, dict):
        raise DataError("prepared FINAL root identity is missing")
    verify_dataset_identity(bound_final_root, final_root_entry)
    try:
        search_payload = json.loads(layout.search_records.read_text(encoding="utf-8"))
        search_sha256 = canonical_sha256({"records": search_payload["records"]})
        target_hashes = identities["final_target_records_sha256"]
        if search_sha256 != identities["search_records_sha256"]:
            raise DataError("prepared SEARCH records identity mismatch")
        for target in final_target_specs(config):
            payload = json.loads(layout.final_target_records(target).read_text(encoding="utf-8"))
            if payload.get("target") != target:
                raise DataError(f"prepared FINAL target identity mismatch for {target!r}")
            current = canonical_sha256({"target": target, "records": payload["records"]})
            if current != target_hashes.get(target):
                raise DataError(f"prepared FINAL records identity mismatch for {target!r}")
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        raise DataError(f"prepared records are unreadable: {exc}") from exc


def _raw_evidence_matches(raw: dict, evidence: tuple[EvidenceRef, ...]) -> bool:
    """Return True when ``raw``'s evidence descriptor exactly matches ``evidence``."""
    if len(evidence) == 1:
        e = evidence[0]
        return raw.get("type") == e.item_type and str(raw.get("item")) == e.item
    if len(evidence) == 2:
        e1, e2 = evidence
        return (
            raw.get("item1_type") == e1.item_type
            and str(raw.get("item1")) == e1.item
            and raw.get("item2_type") == e2.item_type
            and str(raw.get("item2")) == e2.item
        )
    return False


def _raw_for_id(records_raw: list[dict], rec: ValidatedSciVerRecord) -> dict:
    # Locate the unique source record that produced this validated record by its
    # full public identity (paper, claim_type, claim, requested sections, and
    # evidence). Two records may share a paper and evidence type/item while
    # differing in claim / request / section / image; matching only on paper +
    # evidence would select the first (wrong) record and therefore the wrong
    # image basenames. Fail closed on any ambiguity.
    matches = []
    for raw in records_raw:
        if not isinstance(raw, dict) or raw.get("paperid") != rec.paper_id:
            continue
        if raw.get("claim_type") != rec.claim_type:
            continue
        if raw.get("claim") != rec.claim:
            continue
        if raw.get("section") != list(rec.requested_section_ids):
            continue
        if not _raw_evidence_matches(raw, rec.evidence):
            continue
        matches.append(raw)
    if len(matches) == 1:
        return matches[0]
    raise DataError(
        f"could not uniquely locate raw source record for sample {rec.sample_id[:16]}... "
        f"({len(matches)} candidate source records match)"
    )
