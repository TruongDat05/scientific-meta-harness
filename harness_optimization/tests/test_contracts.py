from meta_harness.contracts import (
    CandidateInput,
    CandidateOutput,
    ContextSpan,
    MessagePlan,
    PaperSection,
    deserialize_input,
    serialize_input,
)


def _make_input():
    return CandidateInput(
        claim_type="direct",
        claim="A claim.",
        requested_section_ids=("3", "3.1"),
        paper_sections=(
            PaperSection("3", None, "Section 3", "text3"),
            PaperSection("3.1", "3", "Section 3.1", "text31"),
            PaperSection("4", None, "Section 4", "text4"),
        ),
        captions=("Caption.",),
    )


def test_input_immutable():
    ci = _make_input()
    with __import__("pytest").raises(Exception):
        ci.claim = "mutated"


def test_output_immutable():
    co = CandidateOutput(
        user_text="u",
        context_text="c",
        selected_section_ids=("3",),
        context_spans=(ContextSpan("3", 0, 5),),
        message_plan=MessagePlan("images_then_text"),
    )
    with __import__("pytest").raises(Exception):
        co.user_text = "x"


def test_serialization_round_trip():
    ci = _make_input()
    data = serialize_input(ci)
    back = deserialize_input(data)
    assert back == ci


def test_paper_section_context_block():
    ps = PaperSection("3", None, "Section 3", "body")
    assert ps.context_block() == "Section 3:\nbody\n"


def test_caption_accessors():
    single = CandidateInput(
        claim_type="analytical", claim="c", requested_section_ids=("1",),
        paper_sections=(), captions=("cap",),
    )
    assert single.single_caption == "cap"
    dual = CandidateInput(
        claim_type="parallel", claim="c", requested_section_ids=("1",),
        paper_sections=(), captions=("a", "b"),
    )
    assert dual.tuple_captions == ("a", "b")
    try:
        dual.single_caption
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
