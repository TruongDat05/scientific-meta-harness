"""Extract figures/tables from flattened LaTeX and render them as PNG files.

The main entry point is :func:`extract_latex_figures_and_tables`.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


__version__ = "2026.09.20.1"


_INITIAL_PDF_OVERFLOW_GUARD_POINTS = 36.0
_MAX_PDF_OVERFLOW_GUARD_POINTS = 1440.0
_PDF_EDGE_BAND_PIXELS = 2


class LatexElementExtractionError(RuntimeError):
    """Raised when LaTeX elements cannot be parsed, compiled, or rendered."""


@dataclass(frozen=True)
class _Element:
    kind: str
    environment: str
    start: int
    end: int
    source: str
    caption: str
    caption_numbered: bool
    labels: tuple[str, ...]
    latex_label: str | None


@dataclass(frozen=True)
class _ElementLocation:
    section: str | None
    paper_part: str


@dataclass(frozen=True)
class _StructureEvent:
    position: int
    kind: str
    name: str = ""
    title: str = ""
    starred: bool = False
    value: int = 0


_FLOAT_NAMES = frozenset({"figure", "figure*", "table", "table*"})
# preview.sty's `floats` option hooks LaTeX's internal @float/@dblfloat macros,
# so it also tries to capture unrelated custom floats. Several implementations
# (notably algorithm.sty) are incompatible with that interception. These
# environments are irrelevant to this extractor and are blanked only in the
# temporary preview source; the user's flattened file is never changed.
_NON_TARGET_FLOAT_NAMES = frozenset(
    {
        "algorithm",
        "algorithm*",
        "listing",
        "listing*",
        "program",
        "program*",
        "sidewaysfigure",
        "sidewaysfigure*",
        "sidewaystable",
        "sidewaystable*",
        "wrapfigure",
        "wraptable",
    }
)
_FLOAT_TOKEN_RE = re.compile(
    r"\\(?P<action>begin|end)\s*\{(?P<name>figure\*?|table\*?)\}"
)
_DOCUMENT_BEGIN_RE = re.compile(r"\\begin\s*\{document\}")
_DOCUMENT_END_RE = re.compile(r"\\end\s*\{document\}")
_LABEL_RE = re.compile(r"\\label\s*\{(?P<label>[^{}]+)\}")
_REFERENCE_RE = re.compile(
    r"\\(?:ref|pageref|autoref|vref|Vref|cref|Cref|cpageref|Cpageref)"
    r"\*?\s*\{(?P<labels>[^{}]+)\}"
)
_CAPTION_RE = re.compile(r"\\caption(?P<star>\*)?(?![A-Za-z@])")
_VERBATIM_BEGIN_RE = re.compile(
    r"\\begin\s*\{(?P<name>verbatim\*?|Verbatim|lstlisting|minted|comment)\}"
)
_SECTION_COMMAND_RE = re.compile(
    r"\\(?P<name>part|chapter|section|subsection|subsubsection|paragraph|subparagraph)"
    r"(?P<star>\*)?(?![A-Za-z@])"
)
_APPENDIX_COMMAND_RE = re.compile(r"\\appendix(?![A-Za-z@])")
_APPENDICES_BEGIN_RE = re.compile(r"\\begin\s*\{appendix(?:es)?\}")
_SET_COUNTER_RE = re.compile(
    r"\\setcounter\s*\{"
    r"(?P<name>part|chapter|section|subsection|subsubsection|paragraph|subparagraph)"
    r"\}\s*\{(?P<value>[+-]?\d+)\}"
)
_FLOAT_SET_COUNTER_RE = re.compile(
    r"\\setcounter\s*\{(?P<name>figure|table)\}"
    r"\s*\{(?P<value>[+-]?\d+)\}"
)
_ABSTRACT_COMMAND_RE = re.compile(r"\\abstract(?![A-Za-z@])")
_AUX_NEWLABEL_RE = re.compile(r"\\newlabel(?![A-Za-z@])")
_PREVIEW_MAPPING_RE = re.compile(
    r"LATEXEXTRACTORPAGE\s+(?P<page>\d+)\s+TARGET\s+(?P<target>\d+)"
)
_CONTROL_WORD_RE = re.compile(r"\\(?P<name>[A-Za-z@]+)")
_NEWIF_RE = re.compile(r"\\newif\s*\\(?P<name>if[A-Za-z@]+)")
_TEX_CONDITIONAL_OPENERS = frozenset(
    {
        "if",
        "ifcase",
        "ifcat",
        "ifcsname",
        "ifdefined",
        "ifdim",
        "ifeof",
        "iffalse",
        "iffontchar",
        "ifhbox",
        "ifhmode",
        "ifincsname",
        "ifinner",
        "ifmmode",
        "ifnum",
        "ifodd",
        "iftrue",
        "ifvbox",
        "ifvmode",
        "ifvoid",
        "ifx",
    }
)
_HEADING_LEVELS = (
    "part",
    "chapter",
    "section",
    "subsection",
    "subsubsection",
    "paragraph",
    "subparagraph",
)


def extract_latex_figures_and_tables(
    flattened_tex_file: str | Path,
    output_folder: str | Path,
    *,
    tectonic_executable: str | Path = "tectonic",
    dpi: int = 200,
    preview_border_points: float = 2.0,
    crop_whitespace: bool = True,
    white_threshold: int = 250,
    compilation_timeout: float | None = 300,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """Extract every figure/table float and render it to a PNG image.

    The input must be a flattened LaTeX document: ``figure``, ``figure*``,
    ``table``, and ``table*`` environments are extracted from the main
    document. Figures and tables in definitely inactive literal branches such
    as ``\\iffalse ... \\fi`` are ignored. The original document is compiled
    once with LaTeX's ``preview`` package enabled, which preserves its
    preamble, body-defined macros, and paths relative to the flattened file.
    If preview page counting is ambiguous, the function automatically retries
    one element at a time.

    Paragraphs are associated with an element only when they explicitly
    mention that element's returned ``latex_label`` through ``\\ref`` (or a
    common compatible command such as ``\\autoref`` or ``\\cref``), or contain
    its resolved ``printed_label`` (for example, ``Figure 2.``). References to
    nested subfigure/subtable labels or alternate labels inside the float do
    not associate a paragraph with the parent element. Returned paragraphs
    retain their LaTeX markup.

    Parameters
    ----------
    flattened_tex_file:
        Path to the flattened ``.tex`` file.
    output_folder:
        Folder in which PNG files will be written.
    tectonic_executable:
        Tectonic executable or command name. The default requires ``tectonic``
        on ``PATH``.
    dpi:
        Rasterization resolution.
    preview_border_points:
        Small border retained around each tightly cropped element. This is
        converted from TeX points to pixels for the final whitespace crop.
    crop_whitespace:
        Remove empty or near-white outer rows and columns from each PNG.
    white_threshold:
        RGB channel threshold used for cropping, from 0 through 255. A pixel
        is treated as background when all its channels are at least this
        value. The default removes white and very-near-white margins.
    compilation_timeout:
        Maximum duration, in seconds, for each Tectonic invocation.
    verbose:
        Print Tectonic output and fallback information.

    Returns
    -------
    list of dict
        One dictionary per element, in document order, with ``type``,
        ``image_path``, ``caption``, ``texts``, ``section``, ``paper_part``,
        ``latex_label``, and ``printed_label`` fields. ``paper_part`` is either
        ``"main"`` or ``"appendix"``. ``section`` is always a string;
        ``latex_label`` and ``printed_label`` can be ``None`` for an unlabelled
        or unnumbered float. The caption is returned as metadata but is not
        drawn in the PNG image.

    Raises
    ------
    LatexElementExtractionError
        If the document is malformed, Tectonic compilation fails, the
        ``preview`` package is unavailable, or no PDF rasterizer is installed.

    Notes
    -----
    PNG rendering uses PyMuPDF when installed. Otherwise, it falls back to
    ``pdftocairo`` or ``pdftoppm`` from Poppler. Whitespace cropping uses
    Pillow when available, with a PyMuPDF fallback. With PyMuPDF, page edges
    are also expanded adaptively when a malformed Preview MediaBox clips ink
    from an oversized figure or table.
    """

    tex_file = Path(flattened_tex_file).expanduser().resolve()
    output_dir = Path(output_folder).expanduser().resolve()

    if not tex_file.is_file() or tex_file.suffix.lower() != ".tex":
        raise FileNotFoundError(f"Flattened .tex file does not exist: {tex_file}")
    if dpi <= 0:
        raise ValueError("dpi must be greater than zero")
    if preview_border_points < 0:
        raise ValueError("preview_border_points cannot be negative")
    if (
        isinstance(white_threshold, bool)
        or not isinstance(white_threshold, int)
        or not 0 <= white_threshold <= 255
    ):
        raise ValueError("white_threshold must be an integer from 0 through 255")
    if compilation_timeout is not None and compilation_timeout <= 0:
        raise ValueError("compilation_timeout must be positive or None")

    output_dir.mkdir(parents=True, exist_ok=True)
    source = _read_latex_text(tex_file)
    masked = _mask_non_code(source)
    document_begin, document_end = _document_bounds(masked)
    elements = _extract_elements(
        source,
        masked,
        document_begin=document_begin,
        document_end=document_end,
    )
    if not elements:
        return []

    with tempfile.TemporaryDirectory(
        prefix=f".{tex_file.stem}_extract_",
        dir=output_dir,
    ) as temporary_directory:
        build_root = Path(temporary_directory)
        marked_source = _instrument_preview_targets(source, elements)
        preview_source = _enable_preview(
            marked_source,
            _mask_non_code(marked_source),
            border_points=preview_border_points,
        )
        batch_dir = build_root / "all"
        batch_pdf = _compile_preview_source(
            preview_source,
            source_directory=tex_file.parent,
            build_directory=batch_dir,
            tectonic_executable=tectonic_executable,
            timeout=compilation_timeout,
            verbose=verbose,
        )
        aux_numbers = _extract_aux_reference_numbers(batch_pdf.with_suffix(".aux"))
        printed_labels = _build_printed_labels(
            source,
            masked,
            elements,
            aux_numbers=aux_numbers,
            document_begin=document_begin,
            document_end=document_end,
        )
        referring_texts, reference_positions = _find_referring_paragraph_data(
            source,
            masked,
            elements,
            document_begin=document_begin,
            document_end=document_end,
            printed_labels=printed_labels,
        )
        locations = _find_element_locations(
            source,
            masked,
            elements,
            document_begin=document_begin,
            document_end=document_end,
            reference_positions=reference_positions,
        )
        all_rendered_pages = _render_pdf_pages(
            batch_pdf,
            build_root / "rendered_all",
            dpi=dpi,
            white_threshold=white_threshold,
            recover_overflow=crop_whitespace,
            verbose=verbose,
        )
        mapped_pages = _map_rendered_preview_pages(
            batch_pdf,
            all_rendered_pages,
            element_count=len(elements),
        )

        if all(page is not None for page in mapped_pages):
            rendered_pages = [page for page in mapped_pages if page is not None]
        else:
            mapped_count = sum(page is not None for page in mapped_pages)
            if verbose:
                print(
                    f"Mapped {mapped_count} of {len(elements)} figure/table "
                    "preview page(s); rendering only unresolved elements "
                    "individually."
                )
            rendered_pages = _render_elements_individually(
                source,
                masked,
                elements,
                document_end=document_end,
                existing_pages=mapped_pages,
                source_directory=tex_file.parent,
                build_root=build_root / "individual",
                tectonic_executable=tectonic_executable,
                dpi=dpi,
                border_points=preview_border_points,
                white_threshold=white_threshold,
                recover_overflow=crop_whitespace,
                timeout=compilation_timeout,
                verbose=verbose,
            )

        counters = {"figure": 0, "table": 0}
        results: list[dict[str, Any]] = []
        for index, (element, rendered_page) in enumerate(
            zip(elements, rendered_pages, strict=True)
        ):
            counters[element.kind] += 1
            image_name = (
                f"{_safe_filename_component(tex_file.stem)}_"
                f"{element.kind}_{counters[element.kind]:03d}.png"
            )
            image_path = output_dir / image_name
            if crop_whitespace:
                _crop_png_whitespace(
                    rendered_page,
                    white_threshold=white_threshold,
                    margin_pixels=round(preview_border_points * dpi / 72.0),
                )
            rendered_page.replace(image_path)
            results.append(
                {
                    "type": element.kind,
                    "image_path": str(image_path),
                    "caption": element.caption,
                    "texts": referring_texts[index],
                    "section": locations[index].section,
                    "paper_part": locations[index].paper_part,
                    "latex_label": element.latex_label,
                    "printed_label": printed_labels[index],
                }
            )

    return results


def _read_latex_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def _document_bounds(masked: str) -> tuple[int, int]:
    begin_match = _DOCUMENT_BEGIN_RE.search(masked)
    if begin_match is None:
        raise LatexElementExtractionError("No \\begin{document} was found")
    end_match = _DOCUMENT_END_RE.search(masked, begin_match.end())
    if end_match is None:
        raise LatexElementExtractionError("No \\end{document} was found")
    return begin_match.end(), end_match.start()


def _extract_elements(
    source: str,
    masked: str,
    *,
    document_begin: int,
    document_end: int,
) -> list[_Element]:
    stack: list[tuple[str, int]] = []
    spans: list[tuple[str, int, int]] = []

    for match in _FLOAT_TOKEN_RE.finditer(masked, document_begin, document_end):
        action = match.group("action")
        name = match.group("name")
        if action == "begin":
            stack.append((name, match.start()))
            continue
        if not stack:
            raise LatexElementExtractionError(
                f"Unmatched \\end{{{name}}} near character {match.start()}"
            )
        opening_name, opening_start = stack.pop()
        if opening_name != name:
            raise LatexElementExtractionError(
                "Mismatched float environments: "
                f"\\begin{{{opening_name}}} closed by \\end{{{name}}}"
            )
        spans.append((name, opening_start, match.end()))

    if stack:
        name, start = stack[-1]
        raise LatexElementExtractionError(
            f"Unclosed \\begin{{{name}}} near character {start}"
        )

    elements: list[_Element] = []
    for name, start, end in sorted(spans, key=lambda item: item[1]):
        raw_environment = source[start:end]
        masked_environment = masked[start:end]
        kind = "figure" if name.startswith("figure") else "table"
        labels = tuple(_extract_labels(raw_environment, masked_environment))
        caption, caption_numbered = _extract_caption_details(
            raw_environment,
            masked_environment,
        )
        elements.append(
            _Element(
                kind=kind,
                environment=name,
                start=start,
                end=end,
                source=raw_environment,
                caption=caption,
                caption_numbered=caption_numbered,
                labels=labels,
                latex_label=_select_primary_label(
                    raw_environment,
                    masked_environment,
                    kind=kind,
                ),
            )
        )
    return elements


def _extract_labels(raw: str, masked: str) -> list[str]:
    labels: list[str] = []
    seen: set[str] = set()
    for match in _LABEL_RE.finditer(masked):
        label = raw[match.start("label") : match.end("label")].strip()
        if label and label not in seen:
            seen.add(label)
            labels.append(label)
    return labels


def _extract_caption(raw: str, masked: str) -> str:
    return _extract_caption_details(raw, masked)[0]


def _extract_caption_details(raw: str, masked: str) -> tuple[str, bool]:
    candidates: list[tuple[int, str, bool]] = []
    nested_subfloats = _environment_spans(
        masked,
        names={"subfigure", "subtable"},
    )
    for match in _CAPTION_RE.finditer(masked):
        position = _skip_whitespace(masked, match.end())
        if position < len(masked) and masked[position] == "[":
            optional = _balanced_group(masked, position, "[", "]")
            if optional is None:
                continue
            position = _skip_whitespace(masked, optional[1] + 1)
        if position >= len(masked) or masked[position] != "{":
            continue
        required = _balanced_group(masked, position, "{", "}")
        if required is None:
            continue
        caption = raw[required[0] + 1 : required[1]]
        caption = _normalize_latex_fragment(caption)
        candidates.append((match.start(), caption, not bool(match.group("star"))))

    if not candidates:
        return "", False
    top_level = [
        candidate
        for candidate in candidates
        if not any(start <= candidate[0] < end for start, end in nested_subfloats)
    ]
    selected = (top_level or candidates)[-1]
    return selected[1], selected[2]


def _select_primary_label(raw: str, masked: str, *, kind: str) -> str | None:
    candidates: list[tuple[int, str]] = []
    for match in _LABEL_RE.finditer(masked):
        label = raw[match.start("label") : match.end("label")].strip()
        if label:
            candidates.append((match.start(), label))
    if not candidates:
        return None

    nested_subfloats = _environment_spans(
        masked,
        names={"subfigure", "subtable"},
    )
    top_level = [
        candidate
        for candidate in candidates
        if not any(start <= candidate[0] < end for start, end in nested_subfloats)
    ]
    if not top_level:
        return None
    candidates = top_level
    expected_prefix = re.compile(
        r"^(?:fig|figure)[:._-]" if kind == "figure" else r"^(?:tab|table)[:._-]",
        flags=re.IGNORECASE,
    )
    preferred = [candidate for candidate in candidates if expected_prefix.match(candidate[1])]
    return (preferred or candidates)[-1][1]


def _find_referring_paragraphs(
    source: str,
    masked: str,
    elements: list[_Element],
    *,
    document_begin: int,
    document_end: int,
    printed_labels: list[str | None] | None = None,
) -> list[list[str]]:
    return _find_referring_paragraph_data(
        source,
        masked,
        elements,
        document_begin=document_begin,
        document_end=document_end,
        printed_labels=printed_labels,
    )[0]


def _find_referring_paragraph_data(
    source: str,
    masked: str,
    elements: list[_Element],
    *,
    document_begin: int,
    document_end: int,
    printed_labels: list[str | None] | None = None,
) -> tuple[list[list[str]], list[list[int]]]:
    """Return explicit mention paragraphs and their absolute positions.

    A paragraph is associated only through the element's primary
    ``latex_label`` or its resolved ``printed_label``. Labels belonging to
    nested subfigures/subtables and other aliases inside the float are
    intentionally ignored.
    """

    del source  # Masked text intentionally excludes comments and verbatim data.
    if printed_labels is None:
        printed_labels = [None] * len(elements)
    if len(printed_labels) != len(elements):
        raise ValueError("printed_labels must have one item per element")

    label_to_elements: dict[str, list[int]] = {}
    for index, element in enumerate(elements):
        if element.latex_label:
            label_to_elements.setdefault(element.latex_label, []).append(index)

    printed_label_patterns: list[tuple[int, re.Pattern[str]]] = []
    for index, printed_label in enumerate(printed_labels):
        pattern = _printed_label_mention_pattern(printed_label)
        if pattern is not None:
            printed_label_patterns.append((index, pattern))

    texts: list[list[str]] = [[] for _ in elements]
    seen: list[set[str]] = [set() for _ in elements]
    positions: list[list[int]] = [[] for _ in elements]
    seen_positions: list[set[int]] = [set() for _ in elements]
    if not label_to_elements and not printed_label_patterns:
        return texts, positions

    paragraph_source = list(masked[document_begin:document_end])
    for element in elements:
        start = max(0, element.start - document_begin)
        end = min(len(paragraph_source), element.end - document_begin)
        for position in range(start, end):
            if paragraph_source[position] not in "\r\n":
                paragraph_source[position] = " "
    body = "".join(paragraph_source)

    separator_re = re.compile(r"(?:\r?\n[ \t]*){2,}|\\par(?![A-Za-z@])")
    paragraph_start = 0
    paragraph_ranges: list[tuple[int, int]] = []
    for separator in separator_re.finditer(body):
        paragraph_ranges.append((paragraph_start, separator.start()))
        paragraph_start = separator.end()
    paragraph_ranges.append((paragraph_start, len(body)))

    for paragraph_start, paragraph_end in paragraph_ranges:
        paragraph = body[paragraph_start:paragraph_end]
        if not paragraph.strip():
            continue
        matching_positions: dict[int, set[int]] = {}
        for match in _REFERENCE_RE.finditer(paragraph):
            referenced_labels = [
                label.strip()
                for label in match.group("labels").split(",")
                if label.strip()
            ]
            absolute_position = document_begin + paragraph_start + match.start()
            for label in referenced_labels:
                for index in label_to_elements.get(label, []):
                    matching_positions.setdefault(index, set()).add(absolute_position)
        for index, pattern in printed_label_patterns:
            for match in pattern.finditer(paragraph):
                absolute_position = (
                    document_begin + paragraph_start + match.start()
                )
                matching_positions.setdefault(index, set()).add(absolute_position)
        if not matching_positions:
            continue
        normalized = _normalize_paragraph(paragraph)
        for index, element_positions in matching_positions.items():
            if normalized not in seen[index]:
                seen[index].add(normalized)
                texts[index].append(normalized)
            for position in sorted(element_positions):
                if position not in seen_positions[index]:
                    seen_positions[index].add(position)
                    positions[index].append(position)
    return texts, positions


def _printed_label_mention_pattern(
    printed_label: str | None,
) -> re.Pattern[str] | None:
    """Build a standalone-text matcher for a resolved figure/table label.

    The metadata's conventional final full stop is optional in body prose,
    and either ordinary whitespace or LaTeX's nonbreaking ``~`` can separate
    words. Alphanumeric boundaries prevent ``Figure 1`` from matching
    ``Figure 10``.
    """

    if not printed_label:
        return None
    label = printed_label.strip().rstrip(".").strip()
    parts = re.split(r"[\s~]+", label)
    if not parts or any(not part for part in parts):
        return None
    phrase = r"(?:[\s~]+)".join(re.escape(part) for part in parts)
    return re.compile(
        rf"(?<![A-Za-z0-9]){phrase}"
        rf"(?:\.(?![A-Za-z0-9])|(?![.A-Za-z0-9]))",
        flags=re.IGNORECASE,
    )


def _find_element_locations(
    source: str,
    masked: str,
    elements: list[_Element],
    *,
    document_begin: int,
    document_end: int,
    reference_positions: list[list[int]] | None = None,
) -> list[_ElementLocation]:
    """Assign a non-null section and the float's main/appendix status."""

    events = _extract_structure_events(
        source,
        masked,
        elements,
        document_begin=document_begin,
        document_end=document_end,
    )
    has_chapters = any(
        event.kind == "heading" and event.name == "chapter" for event in events
    )
    numbering_root = "chapter" if has_chapters else "section"
    abstract_spans = _find_abstract_spans(
        masked,
        document_begin=document_begin,
        document_end=document_end,
    )
    if reference_positions is None:
        reference_positions = [[] for _ in elements]
    if len(reference_positions) != len(elements):
        raise ValueError("reference_positions must have one list per element")

    requested_positions = [element.start for element in elements]
    requested_positions.extend(
        position
        for element_positions in reference_positions
        for position in element_positions
    )
    position_locations = _locations_at_positions(
        events,
        requested_positions,
        numbering_root=numbering_root,
        abstract_spans=abstract_spans,
    )

    locations: list[_ElementLocation] = []
    for index, element in enumerate(elements):
        float_location = position_locations[element.start]
        mention_positions = reference_positions[index]

        if _position_in_spans(element.start, abstract_spans) or any(
            _position_in_spans(position, abstract_spans)
            for position in mention_positions
        ):
            section = "Abstract"
        elif float_location.section is not None:
            section = float_location.section
        else:
            section = next(
                (
                    position_locations[position].section
                    for position in sorted(mention_positions)
                    if position_locations[position].section is not None
                ),
                None,
            )
            if section is None:
                section = (
                    "Appendix"
                    if float_location.paper_part == "appendix"
                    else "Main content"
                )

        locations.append(
            _ElementLocation(
                section=section,
                paper_part=float_location.paper_part,
            )
        )
    return locations


def _locations_at_positions(
    events: list[_StructureEvent],
    positions: list[int],
    *,
    numbering_root: str,
    abstract_spans: list[tuple[int, int]],
) -> dict[int, _ElementLocation]:
    """Evaluate structural state at each requested absolute source position."""

    counters = {name: 0 for name in _HEADING_LEVELS}
    current_section: str | None = None
    paper_part = "main"
    event_index = 0
    locations: dict[int, _ElementLocation] = {}

    for position in sorted(set(positions)):
        while event_index < len(events) and events[event_index].position < position:
            event = events[event_index]
            event_index += 1

            if event.kind == "appendix":
                paper_part = "appendix"
                _reset_counters_from(counters, numbering_root)
                current_section = "Appendix"
                continue

            if event.kind == "setcounter":
                counters[event.name] = event.value
                continue

            title = event.title
            if paper_part == "main" and _title_implies_appendix(title):
                paper_part = "appendix"
                _reset_counters_from(counters, numbering_root)

            if event.starred:
                current_section = _format_unnumbered_heading(title, paper_part)
                continue

            level_index = _HEADING_LEVELS.index(event.name)
            counters[event.name] += 1
            for deeper_name in _HEADING_LEVELS[level_index + 1 :]:
                counters[deeper_name] = 0
            number = _format_heading_number(
                counters,
                heading_name=event.name,
                numbering_root=numbering_root,
                appendix=paper_part == "appendix",
            )
            current_section = _format_numbered_heading(
                title,
                number=number,
                paper_part=paper_part,
            )

        locations[position] = _ElementLocation(
            section=(
                "Abstract"
                if _position_in_spans(position, abstract_spans)
                else current_section
            ),
            paper_part=paper_part,
        )
    return locations


def _find_abstract_spans(
    masked: str,
    *,
    document_begin: int,
    document_end: int,
) -> list[tuple[int, int]]:
    spans = [
        (start, end)
        for start, end in _environment_spans(
            masked,
            names={"abstract", "abstract*"},
        )
        if document_begin <= start < end <= document_end
    ]
    for match in _ABSTRACT_COMMAND_RE.finditer(
        masked,
        document_begin,
        document_end,
    ):
        position = _skip_whitespace(masked, match.end())
        if position >= document_end or masked[position] != "{":
            continue
        required = _balanced_group(masked, position, "{", "}")
        if required is not None and required[1] < document_end:
            spans.append((match.start(), required[1] + 1))
    return sorted(spans)


def _extract_structure_events(
    source: str,
    masked: str,
    elements: list[_Element],
    *,
    document_begin: int,
    document_end: int,
) -> list[_StructureEvent]:
    float_spans = [(element.start, element.end) for element in elements]
    events: list[_StructureEvent] = []

    for match in _APPENDIX_COMMAND_RE.finditer(
        masked,
        document_begin,
        document_end,
    ):
        if not _position_in_spans(match.start(), float_spans):
            events.append(_StructureEvent(match.start(), "appendix"))

    for match in _APPENDICES_BEGIN_RE.finditer(
        masked,
        document_begin,
        document_end,
    ):
        if not _position_in_spans(match.start(), float_spans):
            events.append(_StructureEvent(match.start(), "appendix"))

    for match in _SET_COUNTER_RE.finditer(
        masked,
        document_begin,
        document_end,
    ):
        if _position_in_spans(match.start(), float_spans):
            continue
        events.append(
            _StructureEvent(
                position=match.start(),
                kind="setcounter",
                name=match.group("name"),
                value=int(match.group("value")),
            )
        )

    for match in _SECTION_COMMAND_RE.finditer(
        masked,
        document_begin,
        document_end,
    ):
        if _position_in_spans(match.start(), float_spans):
            continue
        position = _skip_whitespace(masked, match.end())
        if position < document_end and masked[position] == "[":
            optional = _balanced_group(masked, position, "[", "]")
            if optional is None:
                continue
            position = _skip_whitespace(masked, optional[1] + 1)
        if position >= document_end or masked[position] != "{":
            continue
        required = _balanced_group(masked, position, "{", "}")
        if required is None or required[1] >= document_end:
            continue
        title = source[required[0] + 1 : required[1]]
        title = _clean_heading_title(title)
        events.append(
            _StructureEvent(
                position=match.start(),
                kind="heading",
                name=match.group("name"),
                title=title,
                starred=bool(match.group("star")),
            )
        )

    # An appendix marker at the same position must take effect before a heading.
    event_priority = {"appendix": 0, "setcounter": 1, "heading": 2}
    return sorted(events, key=lambda event: (event.position, event_priority[event.kind]))


def _reset_counters_from(counters: dict[str, int], name: str) -> None:
    start = _HEADING_LEVELS.index(name)
    for counter_name in _HEADING_LEVELS[start:]:
        counters[counter_name] = 0


def _format_heading_number(
    counters: dict[str, int],
    *,
    heading_name: str,
    numbering_root: str,
    appendix: bool,
) -> str:
    heading_index = _HEADING_LEVELS.index(heading_name)
    root_index = _HEADING_LEVELS.index(numbering_root)

    if heading_name == "part":
        return _to_roman(max(1, counters["part"]))
    if heading_index < root_index:
        return str(counters[heading_name])

    values = [
        counters[name]
        for name in _HEADING_LEVELS[root_index : heading_index + 1]
    ]
    if not values:
        return ""
    if appendix:
        root_value = values[0]
        root_number = _to_alpha(root_value) if root_value > 0 else ""
        remainder = ".".join(str(value) for value in values[1:])
        return ".".join(part for part in (root_number, remainder) if part)
    return ".".join(str(value) for value in values)


def _format_numbered_heading(title: str, *, number: str, paper_part: str) -> str:
    if _plain_heading_text(title).casefold() == "abstract":
        return "Abstract"
    if paper_part == "appendix":
        plain_title = _plain_heading_text(title)
        if re.fullmatch(r"appendix|appendices", plain_title, flags=re.IGNORECASE):
            return " ".join(part for part in ("Appendix", number) if part)
        if re.match(r"^appendix\s+[A-Z](?:\b|[.:])", plain_title):
            return title
        return " ".join(part for part in ("Appendix", number, title) if part)
    return " ".join(part for part in ("Section", number, title) if part)


def _format_unnumbered_heading(title: str, paper_part: str) -> str:
    if _plain_heading_text(title).casefold() == "abstract":
        return "Abstract"
    if paper_part == "appendix":
        plain_title = _plain_heading_text(title)
        if re.match(r"^appendix(?:es)?(?:\b|[.:])", plain_title, flags=re.IGNORECASE):
            return title
        return f"Appendix: {title}" if title else "Appendix"
    return f"Section {title}" if title else "Section"


def _title_implies_appendix(title: str) -> bool:
    plain_title = _plain_heading_text(title)
    return bool(
        re.match(
            r"^(?:appendix|appendices|supplementary|supplemental)(?:\b|[.:])",
            plain_title,
            flags=re.IGNORECASE,
        )
    )


def _clean_heading_title(title: str) -> str:
    title = re.sub(r"\\label\s*\{[^{}]*\}", " ", title)
    return _normalize_latex_fragment(title)


def _plain_heading_text(title: str) -> str:
    text = re.sub(r"\\[A-Za-z@]+\*?", " ", title)
    text = text.translate(str.maketrans({"{": " ", "}": " ", "~": " "}))
    return re.sub(r"\s+", " ", text).strip()


def _position_in_spans(position: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= position < end for start, end in spans)


def _to_alpha(value: int) -> str:
    result = ""
    while value > 0:
        value, remainder = divmod(value - 1, 26)
        result = chr(ord("A") + remainder) + result
    return result


def _to_roman(value: int) -> str:
    numerals = (
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    )
    result = ""
    for number, numeral in numerals:
        count, value = divmod(value, number)
        result += numeral * count
    return result


def _extract_aux_reference_numbers(aux_path: Path) -> dict[str, str]:
    """Read the rendered reference number for each label from a LaTeX .aux."""

    if not aux_path.is_file():
        return {}
    try:
        aux = _read_latex_text(aux_path)
    except OSError:
        return {}

    numbers: dict[str, str] = {}
    for match in _AUX_NEWLABEL_RE.finditer(aux):
        position = _skip_whitespace(aux, match.end())
        label_group = _balanced_group(aux, position, "{", "}")
        if label_group is None:
            continue
        label = aux[label_group[0] + 1 : label_group[1]].strip()
        if not label or label.endswith("@cref"):
            continue

        position = _skip_whitespace(aux, label_group[1] + 1)
        value_group = _balanced_group(aux, position, "{", "}")
        if value_group is None:
            continue
        first_field_start = _skip_whitespace(aux, value_group[0] + 1)
        first_field = _balanced_group(aux, first_field_start, "{", "}")
        if first_field is None or first_field[1] > value_group[1]:
            continue
        value = aux[first_field[0] + 1 : first_field[1]]
        value = _latex_counter_to_text(value)
        if value:
            numbers[label] = value
    return numbers


def _latex_counter_to_text(value: str) -> str:
    value = re.sub(r"\\(?:protect|relax)(?![A-Za-z@])", "", value)
    formatting_command = re.compile(
        r"\\(?:textbf|textit|textrm|textsf|texttt|mathrm|mathbf|mathsf)"
        r"\s*\{([^{}]*)\}"
    )
    previous = None
    while value != previous:
        previous = value
        value = formatting_command.sub(r"\1", value)
    value = value.replace("$", "").replace("~", " ")
    value = value.translate(str.maketrans({"{": "", "}": ""}))
    value = re.sub(r"\\[A-Za-z@]+\*?", "", value)
    return re.sub(r"\s+", " ", value).strip()


def _build_printed_labels(
    source: str,
    masked: str,
    elements: list[_Element],
    *,
    aux_numbers: dict[str, str],
    document_begin: int,
    document_end: int,
) -> list[str | None]:
    """Use resolved .aux numbers, with source-order counters as a fallback."""

    del source
    counter_events = sorted(
        (
            match.start(),
            match.group("name"),
            int(match.group("value")),
        )
        for match in _FLOAT_SET_COUNTER_RE.finditer(
            masked,
            document_begin,
            document_end,
        )
    )
    counters = {"figure": 0, "table": 0}
    event_index = 0
    printed_labels: list[str | None] = []

    for element in elements:
        while (
            event_index < len(counter_events)
            and counter_events[event_index][0] < element.start
        ):
            _, name, value = counter_events[event_index]
            counters[name] = value
            event_index += 1

        if not element.caption_numbered:
            printed_labels.append(None)
            continue
        continued_float = bool(
            re.search(r"\\ContinuedFloat(?![A-Za-z@])", _mask_non_code(element.source))
        )
        if not continued_float or counters[element.kind] == 0:
            counters[element.kind] += 1

        number = (
            aux_numbers.get(element.latex_label, "")
            if element.latex_label is not None
            else ""
        )
        number = number or str(counters[element.kind])
        number = number.rstrip().rstrip(".")
        printed_labels.append(f"{element.kind.title()} {number}.")

    return printed_labels


def _instrument_preview_targets(
    source: str,
    elements: list[_Element],
    *,
    selected_indices: set[int] | None = None,
) -> str:
    """Mark target floats so preview pages can be mapped despite extra pages."""

    edits: list[tuple[int, str]] = []
    for index, element in enumerate(elements):
        if selected_indices is not None and index not in selected_indices:
            continue
        target_id = index + 1
        edits.append(
            (
                element.start,
                f"\\LatexExtractorSetPreviewTarget{{{target_id}}}\n",
            )
        )
        edits.append(
            (
                element.end,
                "\n\\LatexExtractorSetPreviewTarget{0}",
            )
        )
    result = source
    for position, replacement in sorted(edits, key=lambda edit: edit[0], reverse=True):
        result = result[:position] + replacement + result[position:]
    return result


def _enable_preview(source: str, masked: str, *, border_points: float) -> str:
    source, masked = _suppress_non_target_preview_floats(source, masked)
    begin_match = _DOCUMENT_BEGIN_RE.search(masked)
    if begin_match is None:
        raise LatexElementExtractionError("No \\begin{document} was found")

    preamble = source[: begin_match.start()]
    body = source[begin_match.start() :]
    masked_preamble = masked[: begin_match.start()]
    document_class = re.search(r"\\documentclass(?![A-Za-z@])", masked_preamble)
    # preview's dedicated `floats` option hooks LaTeX's @float/@dblfloat
    # internals. Applying PreviewEnvironment directly to figure/table would
    # put a float inside a box and fail with "Not in outer par mode".
    option_command = "\\PassOptionsToPackage{active,tightpage,floats}{preview}\n"
    if document_class is None:
        preamble = option_command + preamble
    else:
        position = document_class.start()
        preamble = preamble[:position] + option_command + preamble[position:]

    preview_setup = (
        "\n% Added by latex_figure_table_extractor.py\n"
        "\\usepackage{preview}\n"
        f"\\setlength\\PreviewBorder{{{border_points:g}pt}}\n"
        "\\makeatletter\n"
        "\\newcount\\LatexExtractorPreviewTarget\n"
        "\\newcount\\LatexExtractorPreviewPage\n"
        "\\global\\LatexExtractorPreviewTarget=0\\relax\n"
        "\\global\\LatexExtractorPreviewPage=0\\relax\n"
        "\\newcommand{\\LatexExtractorSetPreviewTarget}[1]{%\n"
        "  \\global\\LatexExtractorPreviewTarget=#1\\relax}\n"
        "% Preserve caption counters/labels but draw no caption in previews.\n"
        "\\long\\def\\LatexExtractorMakeCaption#1#2{}\n"
        "\\let\\@makecaption\\LatexExtractorMakeCaption\n"
        "\\AtBeginDocument{%\n"
        "  \\let\\@makecaption\\LatexExtractorMakeCaption}\n"
        "\\g@addto@macro\\pr@ship@end{%\n"
        "  \\global\\advance\\LatexExtractorPreviewPage\\@ne\n"
        "  \\typeout{LATEXEXTRACTORPAGE "
        "\\the\\LatexExtractorPreviewPage\\space TARGET "
        "\\the\\LatexExtractorPreviewTarget}}\n"
        "\\makeatother\n"
    )
    return preamble + preview_setup + body


def _suppress_non_target_preview_floats(
    source: str,
    masked: str,
) -> tuple[str, str]:
    """Blank custom floats that conflict with preview's global float hook."""

    spans = _environment_spans(masked, names=set(_NON_TARGET_FLOAT_NAMES))
    if not spans:
        return source, masked
    characters = list(source)
    for start, end in spans:
        for position in range(start, end):
            if characters[position] not in "\r\n":
                characters[position] = " "
    suppressed_source = "".join(characters)
    return suppressed_source, _mask_non_code(suppressed_source)


def _compile_preview_source(
    preview_source: str,
    *,
    source_directory: Path,
    build_directory: Path,
    tectonic_executable: str | Path,
    timeout: float | None,
    verbose: bool,
) -> Path:
    build_directory.mkdir(parents=True, exist_ok=True)
    # Tectonic resolves project-local .sty/.cls files and relative assets from
    # the directory containing the root input file. Therefore, the temporary
    # preview source must sit beside the flattened source, not in build_directory.
    # All generated PDF/log/aux files still go to the isolated build directory.
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="latex_element_preview_",
            suffix=".tex",
            dir=source_directory,
            delete=False,
        ) as temporary_source:
            temporary_source.write(preview_source)
            tex_path = Path(temporary_source.name)
    except OSError as exc:
        raise LatexElementExtractionError(
            "Could not create a temporary preview source beside the flattened "
            f"LaTeX file in {source_directory}: {exc}"
        ) from exc

    pdf_path = build_directory / tex_path.with_suffix(".pdf").name
    command = [
        str(tectonic_executable),
        "-X",
        "compile",
        "--keep-logs",
        "--keep-intermediates",
        "--outdir",
        str(build_directory),
        tex_path.name,
    ]
    try:
        try:
            completed = subprocess.run(
                command,
                cwd=source_directory,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
                check=False,
            )
        finally:
            tex_path.unlink(missing_ok=True)
    except FileNotFoundError as exc:
        raise LatexElementExtractionError(
            f"Tectonic executable was not found: {tectonic_executable}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise LatexElementExtractionError(
            f"Tectonic compilation exceeded {timeout} seconds"
        ) from exc
    except OSError as exc:
        raise LatexElementExtractionError(f"Could not run Tectonic: {exc}") from exc

    output = completed.stdout or ""
    if verbose and output:
        print(output, end="" if output.endswith("\n") else "\n")
    if completed.returncode != 0 or not _is_pdf(pdf_path):
        diagnostic = output[-8000:].strip()
        message = "Tectonic could not compile the figure/table preview"
        if diagnostic:
            message += ":\n" + diagnostic
        raise LatexElementExtractionError(message)
    return pdf_path


def _extract_preview_page_mapping(log_path: Path) -> dict[int, list[int]]:
    """Return target-id -> one-based pages, including untagged target zero."""

    if not log_path.is_file():
        return {}
    try:
        log_text = _read_latex_text(log_path)
    except OSError:
        return {}
    mapping: dict[int, set[int]] = {}
    for match in _PREVIEW_MAPPING_RE.finditer(log_text):
        target = int(match.group("target"))
        page = int(match.group("page"))
        if target >= 0 and page > 0:
            mapping.setdefault(target, set()).add(page)
    return {target: sorted(pages) for target, pages in mapping.items()}


def _map_rendered_preview_pages(
    pdf_path: Path,
    rendered_pages: list[Path],
    *,
    element_count: int,
) -> list[Path | None]:
    """Map rendered pages to source elements, ignoring title/custom pages."""

    log_path = pdf_path.with_suffix(".log")
    mapping = _extract_preview_page_mapping(log_path)
    if not mapping:
        # Positional fallback is reserved for test/minimal compilers that do
        # not create a TeX log. A real log without target markers is
        # ambiguous, even when its page count happens to match.
        if not log_path.is_file() and len(rendered_pages) == element_count:
            return list(rendered_pages)
        return [None] * element_count

    candidate_pages: list[int | None] = []
    for target in range(1, element_count + 1):
        pages = [
            page
            for page in mapping.get(target, [])
            if 1 <= page <= len(rendered_pages)
        ]
        candidate_pages.append(pages[0] if len(pages) == 1 else None)

    page_frequency: dict[int, int] = {}
    for page in candidate_pages:
        if page is not None:
            page_frequency[page] = page_frequency.get(page, 0) + 1
    return [
        rendered_pages[page - 1]
        if page is not None and page_frequency[page] == 1
        else None
        for page in candidate_pages
    ]


def _render_elements_individually(
    source: str,
    masked: str,
    elements: list[_Element],
    *,
    document_end: int,
    existing_pages: list[Path | None] | None = None,
    source_directory: Path,
    build_root: Path,
    tectonic_executable: str | Path,
    dpi: int,
    border_points: float,
    white_threshold: int,
    recover_overflow: bool,
    timeout: float | None,
    verbose: bool,
) -> list[Path]:
    del masked  # Element offsets refer to source; every rewrite is re-masked.
    if existing_pages is None:
        rendered: list[Path | None] = [None] * len(elements)
    else:
        if len(existing_pages) != len(elements):
            raise ValueError("existing_pages must have one entry per element")
        rendered = list(existing_pages)

    for selected_index, selected in enumerate(elements):
        if rendered[selected_index] is not None:
            continue

        one_source = _blank_element_ranges(
            source,
            elements,
            keep_index=selected_index,
        )
        marked_source = _instrument_preview_targets(
            one_source,
            elements,
            selected_indices={selected_index},
        )
        preview_source = _enable_preview(
            marked_source,
            _mask_non_code(marked_source),
            border_points=border_points,
        )
        element_dir = build_root / f"element_{selected_index + 1:04d}"
        pdf_path = _compile_preview_source(
            preview_source,
            source_directory=source_directory,
            build_directory=element_dir,
            tectonic_executable=tectonic_executable,
            timeout=timeout,
            verbose=verbose,
        )
        pages = _render_pdf_pages(
            pdf_path,
            element_dir / "rendered",
            dpi=dpi,
            white_threshold=white_threshold,
            recover_overflow=recover_overflow,
            verbose=verbose,
        )
        mapped = _map_rendered_preview_pages(
            pdf_path,
            pages,
            element_count=len(elements),
        )
        selected_page = mapped[selected_index]
        log_path = pdf_path.with_suffix(".log")
        if selected_page is None and not log_path.is_file() and len(pages) == 1:
            # Compatibility with minimal/fake compilers that do not retain a
            # TeX log. A sole page cannot be ambiguous here.
            selected_page = pages[0]

        if selected_page is None:
            if verbose:
                print(
                    f"Could not identify the page for {selected.environment} "
                    f"element {selected_index + 1} in its original location; "
                    "retrying it immediately before \\end{document}."
                )
            selected_page = _render_relocated_element(
                source,
                elements,
                selected_index=selected_index,
                document_end=document_end,
                source_directory=source_directory,
                build_directory=element_dir / "relocated",
                tectonic_executable=tectonic_executable,
                dpi=dpi,
                border_points=border_points,
                white_threshold=white_threshold,
                recover_overflow=recover_overflow,
                timeout=timeout,
                verbose=verbose,
            )
        rendered[selected_index] = selected_page

    unresolved = [index + 1 for index, page in enumerate(rendered) if page is None]
    if unresolved:
        raise LatexElementExtractionError(
            "Could not render figure/table element(s): "
            + ", ".join(str(index) for index in unresolved)
        )
    return [page for page in rendered if page is not None]


def _blank_element_ranges(
    source: str,
    elements: list[_Element],
    *,
    keep_index: int | None = None,
) -> str:
    """Blank target environments while preserving offsets and line numbers."""

    characters = list(source)
    for index, element in enumerate(elements):
        if index == keep_index:
            continue
        for position in range(element.start, element.end):
            if characters[position] not in "\r\n":
                characters[position] = " "
    return "".join(characters)


def _render_relocated_element(
    source: str,
    elements: list[_Element],
    *,
    selected_index: int,
    document_end: int,
    source_directory: Path,
    build_directory: Path,
    tectonic_executable: str | Path,
    dpi: int,
    border_points: float,
    white_threshold: int,
    recover_overflow: bool,
    timeout: float | None,
    verbose: bool,
) -> Path:
    """Render a target outside a source branch that may never be executed."""

    selected = elements[selected_index]
    target_id = selected_index + 1
    blanked_source = _blank_element_ranges(source, elements)
    insertion = (
        "\n\\LatexExtractorSetPreviewTarget"
        f"{{{target_id}}}\n"
        f"{selected.source}\n"
        "\\LatexExtractorSetPreviewTarget{0}\n"
    )
    relocated_source = (
        blanked_source[:document_end]
        + insertion
        + blanked_source[document_end:]
    )
    preview_source = _enable_preview(
        relocated_source,
        _mask_non_code(relocated_source),
        border_points=border_points,
    )
    pdf_path = _compile_preview_source(
        preview_source,
        source_directory=source_directory,
        build_directory=build_directory,
        tectonic_executable=tectonic_executable,
        timeout=timeout,
        verbose=verbose,
    )
    pages = _render_pdf_pages(
        pdf_path,
        build_directory / "rendered",
        dpi=dpi,
        white_threshold=white_threshold,
        recover_overflow=recover_overflow,
        verbose=verbose,
    )
    mapped = _map_rendered_preview_pages(
        pdf_path,
        pages,
        element_count=len(elements),
    )
    selected_page = mapped[selected_index]
    log_path = pdf_path.with_suffix(".log")
    mapping = _extract_preview_page_mapping(log_path)
    if selected_page is not None:
        return selected_page
    if not log_path.is_file() and len(pages) == 1:
        return pages[0]

    target_pages = mapping.get(target_id, [])
    raise LatexElementExtractionError(
        f"Could not identify a unique preview page for {selected.environment} "
        f"element {target_id}: PDF has {len(pages)} page(s), and the preview "
        f"log associates target {target_id} with page(s) {target_pages or 'none'}"
    )


def _render_pdf_pages(
    pdf_path: Path,
    output_directory: Path,
    *,
    dpi: int,
    white_threshold: int = 250,
    recover_overflow: bool = True,
    verbose: bool = False,
) -> list[Path]:
    """Rasterize PDF pages, recovering ink outside an incorrect page box.

    The ``preview`` package normally gives every extracted float a tight PDF
    page box. Some table/layout macros under-report their vertical extent,
    however, leaving valid drawing operations outside that box. A normal PDF
    rasterization clips those operations and can cut through the final table
    row. PyMuPDF lets us expand the in-memory MediaBox and recover that ink.
    The guard grows only on an edge where rendered ink actually touches the
    boundary, so ordinary elements keep the normal fast path.
    """

    output_directory.mkdir(parents=True, exist_ok=True)
    try:
        import pymupdf  # type: ignore
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore
        except ImportError:
            pymupdf = None

    if pymupdf is not None:
        try:
            document = pymupdf.open(pdf_path)
            scale = dpi / 72.0
            pages: list[Path] = []
            for index, page in enumerate(document):
                pixmap, recovered_edges = _render_page_with_overflow_guard(
                    page,
                    pymupdf=pymupdf,
                    scale=scale,
                    white_threshold=white_threshold,
                    recover_overflow=recover_overflow,
                )
                if verbose and recovered_edges:
                    edge_names = ", ".join(sorted(recovered_edges))
                    print(
                        f"Recovered PDF content beyond the {edge_names} "
                        f"page edge(s) on preview page {index + 1}."
                    )
                destination = output_directory / f"page_{index + 1:04d}.png"
                pixmap.save(destination)
                pages.append(destination)
            document.close()
            return pages
        except Exception as exc:
            raise LatexElementExtractionError(
                f"PyMuPDF could not render {pdf_path}: {exc}"
            ) from exc

    renderer = shutil.which("pdftocairo") or shutil.which("pdftoppm")
    if renderer is None:
        raise LatexElementExtractionError(
            "No PDF rasterizer found. Install PyMuPDF (`pip install pymupdf`) "
            "or make pdftocairo/pdftoppm available on PATH."
        )
    prefix = output_directory / "page"
    command = [renderer, "-png", "-r", str(dpi), str(pdf_path), str(prefix)]
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise LatexElementExtractionError(
            f"PDF rasterization failed:\n{(completed.stdout or '').strip()}"
        )
    return sorted(
        output_directory.glob("page-*.png"),
        key=lambda path: _numeric_page_suffix(path.stem),
    )


def _render_page_with_overflow_guard(
    page: Any,
    *,
    pymupdf: Any,
    scale: float,
    white_threshold: int,
    recover_overflow: bool,
) -> tuple[Any, set[str]]:
    """Render one page and enlarge only boundaries that clip visible ink."""

    matrix = pymupdf.Matrix(scale, scale)
    pixmap = page.get_pixmap(matrix=matrix, alpha=False)
    if not recover_overflow:
        return pixmap, set()

    touching_edges = _pixmap_touching_edges(
        pixmap,
        white_threshold=white_threshold,
        edge_band_pixels=_PDF_EDGE_BAND_PIXELS,
    )
    if not touching_edges:
        return pixmap, set()

    original_media_box = pymupdf.Rect(page.mediabox)
    guards = {"left": 0.0, "top": 0.0, "right": 0.0, "bottom": 0.0}
    recovered_edges: set[str] = set()

    while touching_edges:
        changed = False
        for edge in touching_edges:
            previous_guard = guards[edge]
            next_guard = (
                _INITIAL_PDF_OVERFLOW_GUARD_POINTS
                if previous_guard == 0
                else min(
                    _MAX_PDF_OVERFLOW_GUARD_POINTS,
                    previous_guard * 2,
                )
            )
            if next_guard > previous_guard:
                guards[edge] = next_guard
                recovered_edges.add(edge)
                changed = True
        if not changed:
            break

        # PyMuPDF page coordinates are top-left based, while MediaBox y
        # coordinates are PDF bottom-left based. Extending the rendered bottom
        # therefore means decreasing MediaBox.y0; extending the top means
        # increasing MediaBox.y1.
        expanded_media_box = pymupdf.Rect(
            original_media_box.x0 - guards["left"],
            original_media_box.y0 - guards["bottom"],
            original_media_box.x1 + guards["right"],
            original_media_box.y1 + guards["top"],
        )
        page.set_mediabox(expanded_media_box)
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        touching_edges = _pixmap_touching_edges(
            pixmap,
            white_threshold=white_threshold,
            edge_band_pixels=_PDF_EDGE_BAND_PIXELS,
        )

    return pixmap, recovered_edges


def _pixmap_touching_edges(
    pixmap: Any,
    *,
    white_threshold: int,
    edge_band_pixels: int,
) -> set[str]:
    """Return page edges whose outer pixel band contains visible ink."""

    if pixmap.width <= 0 or pixmap.height <= 0:
        return set()
    band = max(1, edge_band_pixels)
    band_x = min(band, pixmap.width)
    band_y = min(band, pixmap.height)
    samples = pixmap.samples_mv
    color_components = max(1, pixmap.n - int(bool(pixmap.alpha)))
    color_components = min(3, color_components)

    def region_has_ink(
        x_start: int,
        x_end: int,
        y_start: int,
        y_end: int,
    ) -> bool:
        for y in range(y_start, y_end):
            row_offset = y * pixmap.stride
            for x in range(x_start, x_end):
                offset = row_offset + x * pixmap.n
                alpha = samples[offset + pixmap.n - 1] if pixmap.alpha else 255
                for component in range(color_components):
                    value = samples[offset + component]
                    if alpha != 255:
                        value = (value * alpha + 255 * (255 - alpha)) // 255
                    if value < white_threshold:
                        return True
        return False

    edges: set[str] = set()
    if region_has_ink(0, band_x, 0, pixmap.height):
        edges.add("left")
    if region_has_ink(pixmap.width - band_x, pixmap.width, 0, pixmap.height):
        edges.add("right")
    if region_has_ink(0, pixmap.width, 0, band_y):
        edges.add("top")
    if region_has_ink(0, pixmap.width, pixmap.height - band_y, pixmap.height):
        edges.add("bottom")
    return edges


def _crop_png_whitespace(
    image_path: Path,
    *,
    white_threshold: int,
    margin_pixels: int,
) -> None:
    """Crop near-white outer space from a PNG, retaining a small margin."""

    margin_pixels = max(0, margin_pixels)
    try:
        from PIL import Image, ImageChops  # type: ignore
    except ImportError:
        _crop_png_whitespace_with_pymupdf(
            image_path,
            white_threshold=white_threshold,
            margin_pixels=margin_pixels,
        )
        return

    temporary_path: Path | None = None
    cropped_image = None
    try:
        with Image.open(image_path) as image:
            if "A" in image.getbands():
                rgba = image.convert("RGBA")
                white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                white.alpha_composite(rgba)
                rgb = white.convert("RGB")
            else:
                rgb = image.convert("RGB")

            difference = ImageChops.difference(
                rgb,
                Image.new("RGB", rgb.size, (255, 255, 255)),
            )
            red, green, blue = difference.split()
            maximum_difference = ImageChops.lighter(
                ImageChops.lighter(red, green),
                blue,
            )
            tolerance = 255 - white_threshold
            content_mask = maximum_difference.point(
                lambda value: 255 if value > tolerance else 0
            )
            bbox = content_mask.getbbox()
            if bbox is None:
                return
            crop_box = _expand_pixel_bbox(
                bbox,
                width=rgb.width,
                height=rgb.height,
                margin_pixels=margin_pixels,
            )
            padding = _pixel_bbox_padding(
                bbox,
                width=rgb.width,
                height=rgb.height,
                margin_pixels=margin_pixels,
            )
            if (
                crop_box == (0, 0, rgb.width, rgb.height)
                and padding == (0, 0, 0, 0)
            ):
                return
            cropped_region = rgb.crop(crop_box)
            pad_left, pad_top, pad_right, pad_bottom = padding
            if any(padding):
                cropped_image = Image.new(
                    "RGB",
                    (
                        cropped_region.width + pad_left + pad_right,
                        cropped_region.height + pad_top + pad_bottom,
                    ),
                    (255, 255, 255),
                )
                cropped_image.paste(cropped_region, (pad_left, pad_top))
                cropped_region.close()
            else:
                cropped_image = cropped_region
            cropped_image.load()
            dpi_info = image.info.get("dpi")

        with tempfile.NamedTemporaryFile(
            prefix=f".{image_path.stem}_crop_",
            suffix=".png",
            dir=image_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        save_options: dict[str, Any] = {"format": "PNG"}
        if dpi_info is not None:
            save_options["dpi"] = dpi_info
        cropped_image.save(temporary_path, **save_options)
        temporary_path.replace(image_path)
        temporary_path = None
    except (OSError, ValueError) as exc:
        raise LatexElementExtractionError(
            f"Could not crop whitespace from {image_path}: {exc}"
        ) from exc
    finally:
        if cropped_image is not None:
            cropped_image.close()
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _crop_png_whitespace_with_pymupdf(
    image_path: Path,
    *,
    white_threshold: int,
    margin_pixels: int,
) -> None:
    """PyMuPDF fallback for whitespace cropping when Pillow is unavailable."""

    try:
        import pymupdf  # type: ignore
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore
        except ImportError as exc:
            raise LatexElementExtractionError(
                "Whitespace cropping requires Pillow (`pip install Pillow`) "
                "or PyMuPDF (`pip install pymupdf`)"
            ) from exc

    temporary_path: Path | None = None
    try:
        pixmap = pymupdf.Pixmap(image_path)
        if pixmap.colorspace is not None and pixmap.colorspace.n not in (1, 3):
            pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
        bbox = _visible_pixmap_bbox(pixmap, white_threshold=white_threshold)
        if bbox is None:
            return
        crop_box = _expand_pixel_bbox(
            bbox,
            width=pixmap.width,
            height=pixmap.height,
            margin_pixels=margin_pixels,
        )
        padding = _pixel_bbox_padding(
            bbox,
            width=pixmap.width,
            height=pixmap.height,
            margin_pixels=margin_pixels,
        )
        if (
            crop_box == (0, 0, pixmap.width, pixmap.height)
            and padding == (0, 0, 0, 0)
        ):
            return

        cropped = pymupdf.Pixmap(
            pixmap,
            pixmap.width,
            pixmap.height,
            pymupdf.Rect(*crop_box),
        )
        pad_left, pad_top, pad_right, pad_bottom = padding
        if any(padding):
            padded = pymupdf.Pixmap(
                pymupdf.csRGB,
                pymupdf.IRect(
                    0,
                    0,
                    cropped.width + pad_left + pad_right,
                    cropped.height + pad_top + pad_bottom,
                ),
                False,
            )
            padded.clear_with(255)
            cropped.set_origin(pad_left, pad_top)
            padded.copy(cropped, cropped.irect)
            cropped = padded
        else:
            cropped.set_origin(0, 0)
        cropped.set_dpi(pixmap.xres, pixmap.yres)
        with tempfile.NamedTemporaryFile(
            prefix=f".{image_path.stem}_crop_",
            suffix=".png",
            dir=image_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        cropped.save(temporary_path)
        temporary_path.replace(image_path)
        temporary_path = None
    except (OSError, RuntimeError, ValueError) as exc:
        raise LatexElementExtractionError(
            f"Could not crop whitespace from {image_path}: {exc}"
        ) from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _visible_pixmap_bbox(
    pixmap: Any,
    *,
    white_threshold: int,
) -> tuple[int, int, int, int] | None:
    """Return the exclusive pixel bounds of non-background pixmap content."""

    samples = pixmap.samples_mv
    color_components = max(1, pixmap.n - int(bool(pixmap.alpha)))
    color_components = min(3, color_components)
    left = pixmap.width
    top = pixmap.height
    right = -1
    bottom = -1

    for y in range(pixmap.height):
        row_offset = y * pixmap.stride
        for x in range(pixmap.width):
            offset = row_offset + x * pixmap.n
            alpha = samples[offset + pixmap.n - 1] if pixmap.alpha else 255
            visible = False
            for component in range(color_components):
                value = samples[offset + component]
                if alpha != 255:
                    value = (value * alpha + 255 * (255 - alpha)) // 255
                if value < white_threshold:
                    visible = True
                    break
            if visible:
                left = min(left, x)
                top = min(top, y)
                right = max(right, x + 1)
                bottom = max(bottom, y + 1)

    if right < 0:
        return None
    return left, top, right, bottom


def _expand_pixel_bbox(
    bbox: tuple[int, int, int, int],
    *,
    width: int,
    height: int,
    margin_pixels: int,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = bbox
    return (
        max(0, left - margin_pixels),
        max(0, top - margin_pixels),
        min(width, right + margin_pixels),
        min(height, bottom + margin_pixels),
    )


def _pixel_bbox_padding(
    bbox: tuple[int, int, int, int],
    *,
    width: int,
    height: int,
    margin_pixels: int,
) -> tuple[int, int, int, int]:
    """Return padding needed when the requested margin lies off-canvas."""

    left, top, right, bottom = bbox
    return (
        max(0, margin_pixels - left),
        max(0, margin_pixels - top),
        max(0, right + margin_pixels - width),
        max(0, bottom + margin_pixels - height),
    )


def _mask_non_code(text: str) -> str:
    characters = list(text)
    index = 0
    while index < len(characters):
        if characters[index] == "%" and not _is_escaped(text, index):
            end = text.find("\n", index)
            if end < 0:
                end = len(text)
            for position in range(index, end):
                characters[position] = " "
            index = end
        else:
            index += 1

    comment_masked = "".join(characters)
    for match in list(_VERBATIM_BEGIN_RE.finditer(comment_masked)):
        name = match.group("name")
        end_re = re.compile(r"\\end\s*\{" + re.escape(name) + r"\}")
        end_match = end_re.search(comment_masked, match.end())
        end = end_match.end() if end_match else len(comment_masked)
        for position in range(match.start(), end):
            if characters[position] not in "\r\n":
                characters[position] = " "
    return _mask_inactive_literal_conditionals("".join(characters))


def _mask_inactive_literal_conditionals(text: str) -> str:
    r"""Mask branches proven inactive by ``\iffalse`` or ``\iftrue``.

    Other TeX conditionals are retained because their value cannot generally
    be determined without executing TeX. They are nevertheless tracked for
    nesting when they are primitive conditionals or were declared via
    ``\newif`` in this source.
    """

    conditional_openers = set(_TEX_CONDITIONAL_OPENERS)
    conditional_openers.update(
        match.group("name") for match in _NEWIF_RE.finditer(text)
    )

    # Each frame stores (known condition result, currently in else branch).
    # None means that both branches are potentially active.
    stack: list[tuple[bool | None, bool]] = []
    characters = list(text)
    previous_token_end = 0

    def branch_is_definitely_active() -> bool:
        return all(
            result is None or result != in_else
            for result, in_else in stack
        )

    def blank(start: int, end: int) -> None:
        for position in range(start, end):
            if characters[position] not in "\r\n":
                characters[position] = " "

    for match in _CONTROL_WORD_RE.finditer(text):
        name = match.group("name")
        if (
            name not in conditional_openers
            and name not in {"else", "or", "fi"}
        ):
            continue

        active_before_token = branch_is_definitely_active()
        if not active_before_token:
            blank(previous_token_end, match.end())

        if name in conditional_openers:
            if name == "iffalse":
                result: bool | None = False
            elif name == "iftrue":
                result = True
            else:
                result = None
            stack.append((result, False))
        elif name == "else" and stack:
            result, in_else = stack[-1]
            stack[-1] = (result, not in_else)
        elif name == "fi" and stack:
            stack.pop()
        # \or only separates unknown \ifcase branches, all of which remain
        # potentially active for static analysis.

        previous_token_end = match.end()

    if not branch_is_definitely_active():
        blank(previous_token_end, len(text))
    return "".join(characters)


def _environment_spans(text: str, *, names: set[str]) -> list[tuple[int, int]]:
    names_pattern = "|".join(re.escape(name) for name in sorted(names))
    token_re = re.compile(
        r"\\(?P<action>begin|end)\s*\{(?P<name>" + names_pattern + r")\}"
    )
    stacks: dict[str, list[int]] = {name: [] for name in names}
    spans: list[tuple[int, int]] = []
    for match in token_re.finditer(text):
        name = match.group("name")
        if match.group("action") == "begin":
            stacks[name].append(match.start())
        elif stacks[name]:
            spans.append((stacks[name].pop(), match.end()))
    return spans


def _balanced_group(
    text: str,
    start: int,
    opening: str,
    closing: str,
) -> tuple[int, int] | None:
    if start >= len(text) or text[start] != opening:
        return None
    depth = 0
    for index in range(start, len(text)):
        character = text[index]
        if character not in (opening, closing) or _is_escaped(text, index):
            continue
        if character == opening:
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return start, index
    return None


def _is_escaped(text: str, index: int) -> bool:
    slash_count = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        slash_count += 1
        index -= 1
    return slash_count % 2 == 1


def _skip_whitespace(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def _normalize_latex_fragment(text: str) -> str:
    return re.sub(r"\s+", " ", _mask_non_code(text)).strip()


def _normalize_paragraph(text: str) -> str:
    lines = [line.rstrip() for line in text.strip().splitlines()]
    return "\n".join(lines).strip()


def _safe_filename_component(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return sanitized or "paper"


def _numeric_page_suffix(stem: str) -> int:
    match = re.search(r"(\d+)$", stem)
    return int(match.group(1)) if match else 0


def _is_pdf(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size <= 8:
            return False
        with path.open("rb") as stream:
            return stream.read(5) == b"%PDF-"
    except OSError:
        return False


__all__ = [
    "LatexElementExtractionError",
    "extract_latex_figures_and_tables",
]
