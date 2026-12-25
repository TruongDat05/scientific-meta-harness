"""Behavioral checks for candidate prompt structure."""

import pytest

from meta_harness.contracts import (
    CandidateInput,
    CandidateOutput,
    ContextSpan,
    MessagePlan,
    PaperSection,
)
from meta_harness.validation import OutputViolation, validate_output


def _case(claim_type="direct", captions=("Same caption",)):
    value = CandidateInput(
        claim_type=claim_type,
        claim="A claim",
        requested_section_ids=("1",),
        paper_sections=(PaperSection("1", None, "Section", "Body"),),
        captions=captions,
    )
    context = value.paper_sections[0].context_block()
    return value, context


def _output(context, user):
    return CandidateOutput(
        user_text=user,
        context_text=context,
        selected_section_ids=("1",),
        context_spans=(ContextSpan("1", 0, 4),),
        message_plan=MessagePlan("images_then_text"),
    )


def test_multiline_caption_is_validated_as_one_slot(test_config):
    value, context = _case(captions=("Caption line one\nCaption line two",))
    user = (
        f"Claim: A claim\nContext: {context}"
        "Caption: Caption line one\nCaption line two\n\n"
        "Answer: $ANSWER yes no\n"
    )
    validate_output(value, _output(context, user), test_config)


def test_caption_blank_lines_and_trailing_newlines_are_preserved(test_config):
    value, context = _case(
        "parallel",
        ("Figure 1:\n\nFirst result.\n", "Table 1:\nSecond result.\n"),
    )
    first, second = value.tuple_captions
    user = (
        f"Claim: A claim\nContext: {context}"
        f"item1 Caption: {first}\nitem2 Caption: {second}\n\n"
        "Answer: $ANSWER yes\n"
    )
    validate_output(value, _output(context, user), test_config)


def test_dual_template_does_not_require_incidental_no_text(test_config):
    value, context = _case("parallel", ("Figure A.", "Table B."))
    user = (
        f"Claim: A claim\nContext: {context}"
        "item1 Caption: Figure A.\nitem2 Caption: Table B.\n\n"
        "Only answer yes. Answer: $ANSWER\n"
    )
    assert "no" not in user
    validate_output(value, _output(context, user), test_config)


def test_rejects_duplicate_context_block(test_config):
    value, context = _case()
    user = (
        f"Claim: A claim\nContext: {context}Context: {context}"
        "Caption: Same caption\nAnswer: $ANSWER yes no\n"
    )
    with pytest.raises(OutputViolation, match="context_slot_invalid"):
        validate_output(value, _output(context, user), test_config)


def test_rejects_context_after_caption(test_config):
    value, context = _case()
    user = (
        f"Claim: A claim\nCaption: Same caption\nContext: {context}"
        "Answer: $ANSWER yes no\n"
    )
    with pytest.raises(OutputViolation, match="context_slot_invalid"):
        validate_output(value, _output(context, user), test_config)


def test_rejects_single_caption_with_item_label(test_config):
    value, context = _case()
    user = (
        f"Claim: A claim\nContext: {context}"
        "item1 Caption: Same caption\nAnswer: $ANSWER yes no\n"
    )
    with pytest.raises(OutputViolation, match="caption_slots_invalid"):
        validate_output(value, _output(context, user), test_config)


def test_identical_dual_captions_require_distinct_ordered_labels(test_config):
    value, context = _case("parallel", ("Same caption", "Same caption"))
    valid = (
        f"Claim: A claim\nContext: {context}"
        "item1 Caption: Same caption\n"
        "item2 Caption: Same caption\nAnswer: $ANSWER yes no\n"
    )
    validate_output(value, _output(context, valid), test_config)
    duplicated_label = valid.replace("item2 Caption:", "item1 Caption:")
    with pytest.raises(OutputViolation, match="caption_slots_invalid"):
        validate_output(value, _output(context, duplicated_label), test_config)


@pytest.mark.parametrize("selected", [(["1"],), ({"id": "1"},), (None,), "1"])
def test_invalid_section_ids_produce_safe_candidate_error(test_config, selected):
    value, context = _case()
    output = CandidateOutput(
        user_text=f"Claim: A claim\nContext: {context}Caption: Same caption\n\nAnswer: $ANSWER yes\n",
        context_text=context,
        selected_section_ids=selected,
        context_spans=(ContextSpan("1", 0, 4),),
        message_plan=MessagePlan("images_then_text"),
    )
    with pytest.raises(OutputViolation, match="selected_section_invalid"):
        validate_output(value, output, test_config)
