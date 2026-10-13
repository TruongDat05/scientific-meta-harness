from __future__ import annotations

import base64

import pytest

from meta_harness.contracts import (
    CandidateInput,
    CandidateOutput,
    ContextSpan,
    EvidenceDescriptor,
    MessagePlan,
    PaperSection,
    deserialize_input,
    deserialize_output,
    serialize_input,
    serialize_output,
)
from meta_harness.sandbox import ProcessBackend, SandboxConfig, validate_and_run
from meta_harness.solver import build_request
from meta_harness.validation import OutputViolation, validate_output


def _input() -> CandidateInput:
    return CandidateInput(
        claim_type="direct",
        claim="The value rises by 5 kg.",
        requested_section_ids=("1",),
        paper_sections=(PaperSection("1", None, "Results", "The value rises by 5 kg."),),
        captions=("Figure 1 shows mass over time.",),
        evidence=(EvidenceDescriptor("chart", "Figure 1 shows mass over time.", 8, 8),),
    )


def _output(value, spans, layout="images_then_text"):
    context = "".join(
        value.paper_sections[0].context_span_block(span.start, span.end)
        for span in spans
    )
    return CandidateOutput(
        user_text=(
            f"Claim: {value.claim}\nContext: {context}"
            f"Caption: {value.single_caption}\n\n"
            "Answer yes only when supported. Answer: $ANSWER"
        ),
        context_text=context,
        selected_section_ids=("1",),
        context_spans=spans,
        message_plan=MessagePlan(layout),
    )


def test_contract_round_trip_and_provenance_validation(test_config):
    value = _input()
    output = _output(value, (ContextSpan("1", 0, 24),))
    assert deserialize_input(serialize_input(value)) == value
    assert deserialize_output(serialize_output(output)) == output
    validate_output(value, output, test_config)

    invalid = _output(value, (ContextSpan("1", -1, 3),))
    with pytest.raises(OutputViolation, match="context_span_invalid"):
        validate_output(value, invalid, test_config)


def test_candidate_executes_only_through_validated_contract(test_config):
    source = b'''\
from meta_harness.contracts import CandidateOutput, ContextSpan, MessagePlan
def build_text_input(value):
    span = ContextSpan("1", 0, 24)
    context = value.paper_sections[0].context_span_block(0, 24)
    prompt = f"Claim: {value.claim}\\nContext: {context}Caption: {value.single_caption}\\n\\nAnswer yes only when supported. Answer: $ANSWER"
    return CandidateOutput(prompt, context, ("1",), (span,), MessagePlan("text_then_images"))
'''
    result = validate_and_run(
        source, _input(), test_config, ProcessBackend(SandboxConfig()), runs=2
    )
    assert result.passed, result.report.to_dict()

    rejected = validate_and_run(
        b"import os\ndef build_text_input(value): return value\n",
        _input(),
        test_config,
        ProcessBackend(SandboxConfig()),
    )
    assert not rejected.passed


def test_multimodal_packaging_preserves_layout_and_image_order(test_config):
    first = b"\x89PNG\r\n\x1a\nA"
    second = b"\x89PNG\r\n\x1a\nB"
    built = build_request(
        "prompt",
        (first, second),
        test_config,
        message_plan=MessagePlan("interleaved"),
    )
    content = built.messages[0]["content"]
    assert content[0]["image_url"]["url"].endswith(base64.b64encode(first).decode())
    assert content[1] == {"type": "text", "text": "prompt"}
    assert content[2]["image_url"]["url"].endswith(base64.b64encode(second).decode())
