"""Immutable domain contracts for the SciVer Code Meta-Harness.

These dataclasses are the fixed, versioned public seam between trusted control
plane code and untrusted candidate code. Candidate code may construct text only
from these immutable inputs and must return these immutable outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ClaimType = Literal["direct", "analytical", "parallel", "sequential"]
EvidenceKind = Literal["chart", "table"]
MessageLayout = Literal[
    "images_then_text",
    "text_then_images",
    "interleaved",
    "caption_before_each_image",
]


@dataclass(frozen=True)
class PaperSection:
    """A single immutable paper section available for text selection.

    Contains only the immutable section fields needed to construct text. It
    carries no source path, sample identity, or dataset membership.
    """

    section_id: str
    parent_section_id: str | None
    section_name: str
    text: str

    def context_block(self) -> str:
        """The exact text block emitted for this section by the baseline."""
        return f"{self.section_name}:\n{self.text}\n"

    def context_span_block(self, start: int, end: int) -> str:
        """Render an exact source-text span with its immutable section heading."""
        return f"{self.section_name}:\n{self.text[start:end]}\n"


@dataclass(frozen=True)
class EvidenceDescriptor:
    """Non-sensitive evidence metadata exposed to candidate code."""

    kind: EvidenceKind
    caption: str
    width: int
    height: int


@dataclass(frozen=True)
class ContextSpan:
    """Character-offset provenance into one ``PaperSection.text`` value."""

    section_id: str
    start: int
    end: int


@dataclass(frozen=True)
class MessagePlan:
    """A closed request layout; trusted code still materializes every part."""

    layout: MessageLayout = "images_then_text"


@dataclass(frozen=True)
class CandidateInput:
    """The immutable, public input handed to candidate code for text building.

    Field notes:
      captions contains one or two caption strings, already in the frozen
      evidence order (item1 then item2 for parallel/sequential claims).
    """

    claim_type: ClaimType
    claim: str
    requested_section_ids: tuple[str, ...]
    paper_sections: tuple[PaperSection, ...]
    captions: tuple[str, ...]
    evidence: tuple[EvidenceDescriptor, ...] = ()

    @property
    def is_single_evidence(self) -> bool:
        return self.claim_type in ("direct", "analytical")

    @property
    def single_caption(self) -> str:
        if not self.is_single_evidence or not self.captions:
            raise ValueError("single caption is only defined for single-evidence claims")
        return self.captions[0]

    @property
    def tuple_captions(self) -> tuple[str, str]:
        if self.is_single_evidence or len(self.captions) < 2:
            raise ValueError("two captions are only defined for dual-evidence claims")
        return self.captions[0], self.captions[1]


@dataclass(frozen=True)
class CandidateOutput:
    """The immutable, bounded text produced by candidate code.

    - user_text: the full rendered text prompt sent to the solver text slot.
    - context_text: the exact context portion used inside user_text (so the
      trusted evaluator can measure context efficiency deterministically).
    - selected_section_ids: the ordered, unique section ids selected.

    - context_spans: exact character ranges into paper section text.
    - message_plan: one closed layout implemented by the trusted builder.

    Candidate code never references or embeds evidence image bytes. The trusted
    message builder keeps evidence identity and image order frozen.
    """

    user_text: str
    context_text: str
    selected_section_ids: tuple[str, ...]
    context_spans: tuple[ContextSpan, ...]
    message_plan: MessagePlan


def derivate_claim_type(value: str) -> ClaimType:
    if value not in ("direct", "analytical", "parallel", "sequential"):
        raise ValueError(f"unsupported claim_type: {value!r}")
    return value


def serialize_input(value: CandidateInput) -> dict:
    """Serialize a CandidateInput to a plain JSON-compatible dict."""
    return {
        "claim_type": value.claim_type,
        "claim": value.claim,
        "requested_section_ids": list(value.requested_section_ids),
        "paper_sections": [
            {
                "section_id": s.section_id,
                "parent_section_id": s.parent_section_id,
                "section_name": s.section_name,
                "text": s.text,
            }
            for s in value.paper_sections
        ],
        "captions": list(value.captions),
        "evidence": [
            {
                "kind": item.kind,
                "caption": item.caption,
                "width": item.width,
                "height": item.height,
            }
            for item in value.evidence
        ],
    }


def deserialize_input(data: dict) -> CandidateInput:
    """Reconstruct a CandidateInput from its serialized dict."""
    return CandidateInput(
        claim_type=derivate_claim_type(data["claim_type"]),
        claim=data["claim"],
        requested_section_ids=tuple(data["requested_section_ids"]),
        paper_sections=tuple(
            PaperSection(
                section_id=sec["section_id"],
                parent_section_id=sec.get("parent_section_id"),
                section_name=sec["section_name"],
                text=sec["text"],
            )
            for sec in data["paper_sections"]
        ),
        captions=tuple(data["captions"]),
        evidence=tuple(
            EvidenceDescriptor(
                kind=item["kind"],
                caption=item["caption"],
                width=item["width"],
                height=item["height"],
            )
            for item in data.get("evidence", [])
        ),
    )


def serialize_output(value: CandidateOutput) -> dict:
    return {
        "user_text": value.user_text,
        "context_text": value.context_text,
        "selected_section_ids": list(value.selected_section_ids),
        "context_spans": [
            {"section_id": span.section_id, "start": span.start, "end": span.end}
            for span in value.context_spans
        ],
        "message_plan": {"layout": value.message_plan.layout},
    }


def deserialize_output(data: dict) -> CandidateOutput:
    return CandidateOutput(
        user_text=data["user_text"],
        context_text=data["context_text"],
        selected_section_ids=tuple(data["selected_section_ids"]),
        context_spans=tuple(
            ContextSpan(
                section_id=span["section_id"],
                start=span["start"],
                end=span["end"],
            )
            for span in data["context_spans"]
        ),
        message_plan=MessagePlan(
            layout=data["message_plan"]["layout"]
        ),
    )
