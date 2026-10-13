"""Candidate validation: static checks and output-invariant checks.

Part of the trusted control plane's defense in depth. Static checks are NOT a
security boundary (the sandbox is); they catch accidental and many intentional
violations early and provide safe validation feedback.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

from .config import ProtocolConfig
from .contracts import CandidateInput, CandidateOutput, ContextSpan, MessagePlan

_FORBIDDEN_IMPORT_PATTERNS = re.compile(
    r"""^\s*(import|from)\s+
        (?=
            (os|subprocess|sys|socket|signal|multiprocessing|threading|
             ctypes|mmap|pty|select|resource|fcntl|termios|http|urllib|
             requests|grpc|aiohttp|ftplib|smtplib|telnetlib)\b
        )""",
    re.VERBOSE | re.MULTILINE,
)

_FORBIDDEN_ATTR_PATTERNS = re.compile(
    r"\b(__import__|eval|exec|compile|globals|vars|open|execfile|input|"
    r"__subclasses__|__globals__|getattr|setattr|breakpoint|getpass|"
    r"input|help)\s*\("
)


@dataclass
class StageResult:
    name: str
    passed: bool
    detail: str = ""
    code: str | None = None
    case: str | None = None


@dataclass
class ValidationReport:
    stages: list[StageResult] = field(default_factory=list)
    error: str | None = None

    def add(
        self,
        name: str,
        passed: bool,
        detail: str = "",
        *,
        code: str | None = None,
        case: str | None = None,
    ) -> None:
        self.stages.append(
            StageResult(name=name, passed=passed, detail=detail, code=code, case=case)
        )

    @property
    def passed(self) -> bool:
        return all(s.passed for s in self.stages)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "error": self.error,
            "stages": [
                {
                    "name": s.name,
                    "passed": s.passed,
                    "detail": s.detail,
                    **({"code": s.code} if s.code is not None else {}),
                    **({"case": s.case} if s.case is not None else {}),
                }
                for s in self.stages
            ],
        }


def _check_compile(source: bytes, report: ValidationReport) -> None:
    try:
        ast.parse(source)
    except SyntaxError:
        report.add("compile", False, "compile_invalid")
    else:
        report.add("compile", True)


def _check_imports(source: str, report: ValidationReport) -> None:
    if _FORBIDDEN_IMPORT_PATTERNS.search(source):
        report.add("forbidden_imports", False, "forbidden_imports")
    else:
        report.add("forbidden_imports", True)
    if _FORBIDDEN_ATTR_PATTERNS.search(source):
        report.add(
            "forbidden_api", False, "forbidden_api"
        )
    else:
        report.add("forbidden_api", True)


def _check_single_entrypoint(source: str, report: ValidationReport) -> None:
    tree = ast.parse(source)
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "build_text_input":
            found = True
    if not found:
        report.add("entrypoint", False, "entrypoint_missing")
    else:
        report.add("entrypoint", True)


def static_validate(source_bytes: bytes, config: ProtocolConfig) -> ValidationReport:
    report = ValidationReport()
    source = source_bytes.decode("utf-8", errors="replace")
    _check_compile(source_bytes, report)
    _check_imports(source, report)
    if report.stages[0].passed:
        _check_single_entrypoint(source, report)
    if not report.passed:
        report.error = "; ".join(
            s.detail for s in report.stages if not s.passed
        )
    return report


OUTPUT_VIOLATION_CODES = frozenset({
    "candidate_output_type",
    "context_mismatch",
    "context_slot_invalid",
    "claim_slot_invalid",
    "caption_slots_invalid",
    "affirmative_instruction_missing",
    "answer_marker_missing",
    "selected_section_invalid",
    "selected_section_duplicate",
    "selected_section_limit",
    "context_span_invalid",
    "context_span_overlap",
    "context_span_limit",
    "message_plan_invalid",
    "candidate_execution_failed",
})


class OutputViolation(Exception):
    """A finite, safe output-invariant diagnostic.

    The optional case identifies only the frozen input shape (for example,
    ``parallel_dual``), never a sample, claim, caption, or candidate text.
    """

    def __init__(self, code: str, *, case: str | None = None):
        if code not in OUTPUT_VIOLATION_CODES:
            raise ValueError(f"unknown output violation code: {code!r}")
        self.code = code
        self.case = case
        super().__init__(code)


def _output_case(value: CandidateInput) -> str:
    return f"{value.claim_type}_{'single' if value.is_single_evidence else 'dual'}"


def _violation(value: CandidateInput, code: str) -> OutputViolation:
    return OutputViolation(code, case=_output_case(value))


def validate_output(
    value: CandidateInput,
    output: CandidateOutput,
    config: ProtocolConfig,
) -> None:
    """Assert the mandatory output invariants. Raises OutputViolation on break.

    Implements BUILD_SPEC section 6.3 structural claim/evidence semantics without
    weakening baseline fidelity:
      - the claim appears verbatim exactly once in its structured claim slot;
      - each evidence caption appears verbatim exactly once in its structured
        evidence slot, in frozen order (identical dual captions count once per
        slot, deterministically, without weakening slot semantics);
      - duplicated, missing, extra, misplaced, or reordered claim/evidence
        content fails;
      - context_text corresponds exactly to the declared selected sections;
      - the baseline's affirmative-answer instruction and literal
        ``Answer: $ANSWER`` marker are preserved.
    """
    limits = config.limits
    if not isinstance(output, CandidateOutput):
        raise _violation(value, "candidate_output_type")
    for name, text, max_bytes in (
        ("user_text", output.user_text, limits["max_user_text_bytes"]),
        ("context_text", output.context_text, limits["max_context_text_bytes"]),
    ):
        if not isinstance(text, str):
            raise _violation(value, "candidate_output_type")
        if not text.strip():
            raise _violation(value, "candidate_output_type")
        if len(text.encode("utf-8")) > max_bytes:
            raise _violation(value, "candidate_output_type")

    if not isinstance(output.user_text, str) or output.context_text is None:
        raise _violation(value, "candidate_output_type")

    # Validate identifiers before using them as dictionary keys. Untrusted
    # output can contain unhashable values; that is a candidate error.
    if not isinstance(output.selected_section_ids, tuple):
        raise _violation(value, "selected_section_invalid")
    paper_ids = {s.section_id for s in value.paper_sections}
    seen: set[str] = set()
    for sid in output.selected_section_ids:
        if not isinstance(sid, str) or sid not in paper_ids:
            raise _violation(value, "selected_section_invalid")
        if sid in seen:
            raise _violation(value, "selected_section_duplicate")
        seen.add(sid)
    if len(output.selected_section_ids) > limits["max_selected_sections"]:
        raise _violation(value, "selected_section_limit")

    # --- context must correspond to the declared selected sections -----------
    expected_context = _validated_context(value, output, config)
    if output.context_text != expected_context:
        raise _violation(value, "context_mismatch")

    if not isinstance(output.message_plan, MessagePlan):
        raise _violation(value, "message_plan_invalid")
    allowed_layouts = config.candidate.get(
        "message_layouts", ["images_then_text"]
    )
    if (
        not isinstance(output.message_plan.layout, str)
        or output.message_plan.layout not in allowed_layouts
    ):
        raise _violation(value, "message_plan_invalid")

    # --- structured claim/evidence slots, scoped OUTSIDE the context region ----
    # The claim and evidence captions are validated against the structural
    # (non-context) portion only. If a claim or caption naturally also appears
    # inside a selected paper section (context), that coincidental occurrence must
    # not be counted as an extra slot occurrence. Slots are parsed by their
    # labeled field (Claim / Caption / item1 Caption / item2 Caption) rather than
    # by counting raw occurrences, so a single occurrence can never satisfy both
    # the claim slot and a caption slot (e.g. when claim == caption).
    before_context, after_context = _outside_context(value, output.user_text, output.context_text)
    before_slots = _slot_bodies(before_context)
    if (not any(label == "Claim" for label, _ in before_slots)
            or any(label in _CAPTION_LABELS for label, _ in before_slots)):
        raise _violation(value, "context_slot_invalid")

    # --- claim: exactly one Claim slot carrying the claim verbatim -------------
    claim_slots = [body for label, body in before_slots if label == "Claim"]
    if len(claim_slots) != 1 or claim_slots[0] != value.claim:
        raise _violation(value, "claim_slot_invalid")

    # --- evidence captions: one caption slot each, in frozen order ------------
    _validate_caption_slots(value, after_context)

    # The upstream parallel/sequential templates explicitly say ``yes`` but do
    # not contain the literal word ``no``. Requiring both made validity depend on
    # incidental text in a claim, context, or caption.
    if "yes" not in output.user_text:
        raise _violation(value, "affirmative_instruction_missing")
    if "Answer: $ANSWER" not in output.user_text:
        raise _violation(value, "answer_marker_missing")


def _outside_context(
    value: CandidateInput, user_text: str, context_text: str
) -> tuple[str, str]:
    """Locate the single labeled context block and return its surrounding text."""
    marker = re.search(r"(?m)^Context:", user_text)
    if marker is None or not user_text.startswith("Context: ", marker.start()):
        raise _violation(value, "context_slot_invalid")
    start = marker.start() + len("Context: ")
    if not user_text.startswith(context_text, start):
        raise _violation(value, "context_slot_invalid")
    end = start + len(context_text)
    before, after = user_text[:marker.start()], user_text[end:]
    outside = before + after
    if re.search(r"(?m)^Context:", outside) or context_text in outside:
        raise _violation(value, "context_slot_invalid")
    return before, after


_SLOT_LINE = re.compile(
    r"(?m)^(?P<label>Claim|item1 Caption|item2 Caption|Caption):"
)
_CAPTION_LABELS = ("Caption", "item1 Caption", "item2 Caption")


def _validate_caption_slots(value: CandidateInput, after_context: str) -> None:
    """Check caption fields without normalizing evidence text.

    Captions are immutable source material and may legitimately contain blank
    lines or leading/trailing whitespace.  Compare their exact expected layout
    as opaque text, so formatting inside a caption cannot be mistaken for the
    prompt delimiter that follows it.
    """
    if value.is_single_evidence:
        expected = f"Caption: {value.single_caption}"
    else:
        c1, c2 = value.tuple_captions
        expected = f"item1 Caption: {c1}\nitem2 Caption: {c2}"

    matches = list(re.finditer(rf"(?m)^{re.escape(expected)}", after_context))
    if len(matches) != 1:
        raise _violation(value, "caption_slots_invalid")
    match = matches[0]
    before, after = after_context[:match.start()], after_context[match.end():]
    if _SLOT_LINE.search(before) or _SLOT_LINE.search(after):
        raise _violation(value, "caption_slots_invalid")
    if not (after.startswith("\n\n") or after.startswith("\nAnswer:")):
        raise _violation(value, "caption_slots_invalid")


def _slot_bodies(text: str) -> list[tuple[str, str]]:
    """Return the ordered labeled structural fields present in ``text``.

    Parses the labeled ``Claim:`` / ``Caption:`` / ``itemN Caption:`` fields
    instead of counting raw occurrences, so a single occurrence can never be
    claimed by two different slots. Caption values may contain newlines; the
    frozen prompt separates them from its following instruction with a blank
    line or from the next evidence slot with its label.
    """
    matches = list(_SLOT_LINE.finditer(text))
    slots = []
    for index, match in enumerate(matches):
        body_start = match.end()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[body_start:body_end]
        if match.group("label") in _CAPTION_LABELS:
            body = re.split(r"\n\n|\n(?=Answer:)", body, maxsplit=1)[0]
        slots.append((match.group("label"), body.strip()))
    return slots


def _validated_context(
    value: CandidateInput, output: CandidateOutput, config: ProtocolConfig
) -> str:
    """Validate provenance/budget and render the one authoritative context."""
    spans = output.context_spans
    if not isinstance(spans, tuple):
        raise _violation(value, "context_span_invalid")
    if not spans:
        raise _violation(value, "context_span_invalid")
    max_spans = config.limits.get(
        "max_context_spans", config.limits["max_selected_sections"]
    )
    if len(spans) > max_spans:
        raise _violation(value, "context_span_limit")

    by_id = {sec.section_id: sec for sec in value.paper_sections}
    intervals: dict[str, list[tuple[int, int]]] = {}
    ordered_section_ids: list[str] = []
    blocks: list[str] = []
    selected_chars = 0
    for span in spans:
        if not isinstance(span, ContextSpan):
            raise _violation(value, "context_span_invalid")
        sec = by_id.get(span.section_id) if isinstance(span.section_id, str) else None
        if sec is None:
            raise _violation(value, "context_span_invalid")
        if (
            not isinstance(span.start, int)
            or isinstance(span.start, bool)
            or not isinstance(span.end, int)
            or isinstance(span.end, bool)
            or span.start < 0
            or span.end < span.start
            or span.end > len(sec.text)
            or (span.end == span.start and bool(sec.text))
        ):
            raise _violation(value, "context_span_invalid")
        intervals.setdefault(span.section_id, []).append((span.start, span.end))
        if span.section_id not in ordered_section_ids:
            ordered_section_ids.append(span.section_id)
        selected_chars += span.end - span.start
        blocks.append(sec.context_span_block(span.start, span.end))

    for section_intervals in intervals.values():
        ordered = sorted(section_intervals)
        if any(current[0] < previous[1] for previous, current in zip(ordered, ordered[1:])):
            raise _violation(value, "context_span_overlap")

    if selected_chars > config.limits["max_context_span_chars"]:
        raise _violation(value, "context_span_limit")
    if tuple(ordered_section_ids) != output.selected_section_ids:
        raise _violation(value, "selected_section_invalid")
    return "".join(blocks)


def failure_feedback(
    reason: str,
    stage: str,
    *,
    code: str | None = None,
    case: str | None = None,
) -> dict:
    feedback = {
        "passed": False,
        "error": reason,
        "reason": reason,
        "stage": stage,
        "stages": [{
            "name": stage,
            "passed": False,
            "detail": code or reason,
            **({"code": code} if code is not None else {}),
            **({"case": case} if case is not None else {}),
        }],
    }
    if code is not None:
        feedback["code"] = code
    if case is not None:
        feedback["case"] = case
    return feedback



_MAX_REPRESENTATIVES_PER_TYPE = 2


def validate_candidate_layout(config, backend, source: bytes, records: list[dict]):
    """Run a bounded adversarial validation suite over diverse representative inputs.

    A single representative is insufficient: a candidate that happens to satisfy
    the contract on one record could fail on another claim type, evidence shape,
    or caption profile (e.g. claim == caption, dual-caption ordering) and would
    otherwise resurface as an infrastructure failure. A bounded, deterministic set
    of representatives per claim type present in the membership is validated (two
    runs each for determinism + output invariants) so such candidates are rejected
    here, before full evaluation. The selection is bounded so validation time is
    independent of membership size.
    """
    from .data import stored_record_to_candidate_input
    from .sandbox import validate_and_run

    by_type: dict = {}
    for rec in records:
        by_type.setdefault(rec["claim_type"], []).append(rec)
    if not by_type:
        representatives = [records[0]]
    else:
        representatives = []
        for t in config.claim_types:
            for rec in by_type.get(t, [])[:_MAX_REPRESENTATIVES_PER_TYPE]:
                representatives.append(rec)
    results = [
        validate_and_run(source, stored_record_to_candidate_input(rec), config, backend, runs=2)
        for rec in representatives
    ]
    for r in results:
        if not r.passed:
            return r
    return results[0]
