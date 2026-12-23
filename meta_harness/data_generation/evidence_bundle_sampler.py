"""Sample scientific evidence contexts from a flattened LaTeX paper.

Python 3.10+, standard library only. No network requests or global RNG changes.

Usage::

    from evidence_bundle_sampler import sample_evidence_bundles
    bundles, report = sample_evidence_bundles(
        structural_index, figures_tables, n_bundles=8, seed=42,
        include_appendix=True, return_report=True,
    )

The first argument has ``output_file`` and nested ``sections`` as in the
LaTeX flattener's structural index. The second is a sequence of dictionaries
with ``type``, ``image_path``, ``caption``, ``texts``, ``section``,
``paper_part``, ``latex_label`` and ``printed_label``. Unknown fields are ignored;
an optional ``entities`` list supplies curated terms for pair similarity.

Important behavior
------------------
* Reads output_file once; paragraphs always come from that source, not from
  unverified snippets in ``texts``. Those snippets only help rank source matches.
* Masks comments, figure/table bodies and boilerplate before finding references.
  Formatting wrappers are simplified, but mathematics and unknown macros remain
  LaTeX. This is a conservative source parser, NOT a complete TeX interpreter.
  Custom macro expansion and arbitrary TeX conditionals are not evaluated.
* Source captions can repair incorrect labels/section metadata. Duplicate labels
  and printed numbers never cause distinct images to be silently merged.
* Samples singletons and unordered pairs, balances section/visual usage, uses
  80% affinity sampling plus 20% exploration by default, and limits visual reuse.
* Uses co-reference, direct caption references, specific sections, and IDF-weighted
  lexical overlap. The last is a proxy for entity overlap, not semantic analysis.
* Captions and complete paragraphs share the text budget. Default token counts
  are estimates (ceil(characters/4)); pass token_counter for an exact tokenizer.
* Returns candidate contexts, not verified claims or gold supporting evidence.
  No image readability or semantic compatibility is asserted without an external
  check. Set check_image_paths=True to check existence, not image readability.

Output
------
Each bundle is JSON-serializable and contains ``visuals``, ``paragraphs``, a
ready-to-use ``context_text`` (captions + section headings + paragraph text),
``sampling``, ``validation`` and source provenance. Send context_text and images
to the claim generator; do not send sampling scores as scientific evidence.
Source line numbers are one-based and inclusive. Paragraph IDs are local to the
source SHA256; visual IDs are stable for the same source and metadata.

Optional validator
------------------
``bundle_validator(bundle)`` returns bool, or a JSON-serializable dictionary::

    {"accept": True, "reason": "..."}

To request one repair before a final verdict, return::

    {"accept": False, "add_source_lines": [[120, 130]], "reason": "..."}

Only existing eligible source paragraphs intersecting those ranges are added;
the budget still applies, no text is invented, and the callback runs again once.
Callback exceptions propagate instead of being misreported as dataset rejections.
The callback may wrap your VLM API and inspect source separately if necessary.

Limitations
-----------
The source must correspond to the structural index. A line-count mismatch is
reported and section boundaries are rebuilt from source headings. Normal LaTeX
figure/table environments and standard reference commands are supported. Printed
reference ranges and custom macros are not expanded. Section/equation references
retrieve limited context, not an entire dependency proof. If a budget/cap prevents
the requested count, fewer bundles are returned with an explicit shortfall.
"""

from __future__ import annotations

import bisect
import copy
import hashlib
import itertools
import json
import math
import random
import re
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

__all__ = ["sample_evidence_bundles"]
__version__ = "1.0.0"

_FLOATS = {
    "figure", "figure*", "table", "table*", "wrapfigure", "wraptable",
    "sidewaysfigure", "sidewaystable", "SCfigure", "SCtable", "longtable",
}
_HIDDEN_ENVS = _FLOATS | {
    "tabular", "tabular*", "tabularx", "tabulary", "tikzpicture",
    "algorithm", "algorithm*", "algorithmic", "algorithm2e",
    "verbatim", "Verbatim", "lstlisting", "minted", "comment",
    "thebibliography", "filecontents", "filecontents*",
}
_LEVELS = {"part": 0, "chapter": 1, "section": 2, "subsection": 3,
           "subsubsection": 4, "paragraph": 5, "subparagraph": 6}
_EXCLUDED_TITLE = re.compile(
    r"\b(?:related work|acknowledg\w*|references|bibliography|"
    r"(?:neurips\s+)?paper checklist|checklist|impact statement)\b", re.I
)
_COMMAND = re.compile(r"\\([A-Za-z@]+|[^A-Za-z\s])\*?")
_ENV = re.compile(r"\\(begin|end)\s*\{([^{}]+)\}")
_REF_NAMES = {"ref", "cref", "Cref", "autoref", "Autoref", "subref",
              "eqref", "vref", "Vref", "crefrange", "Crefrange"}
_STOP = set("""a an and are as at be been being both but by can could did do does
    each for from had has have here how if in into is it its may more most must
    no not of on one only or other our out over per same see should than that
    the their them then there these they this those through to two under up use
    used using was we were what when where which while will with within without
    would you figure figures fig figs table tables section sections results
    result shown show shows also paper experiment experiments respectively
    textbf textit texttt emph footnotesize small cite citep citet ref cref
    begin end left right top bottom approach proposed model models method
    methods performance compared comparison different demonstrate demonstrates
    demonstrate increasing increase increases scaling scale depth networks
    network across set task tasks setting settings""".split())


def _digest(value: str, length: int = 16) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _mask(text: str, spans: Sequence[tuple[int, int]]) -> str:
    """Replace characters by spaces without moving any original offsets."""
    chars = list(text)
    for start, end in spans:
        for i in range(max(start, 0), min(end, len(chars))):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


def _strip_comments(text: str) -> str:
    spans = []
    for match in re.finditer("%", text):
        pos, backslashes = match.start(), 0
        j = pos - 1
        while j >= 0 and text[j] == "\\":
            backslashes += 1
            j -= 1
        if backslashes % 2 == 0:
            end = text.find("\n", pos)
            spans.append((pos, len(text) if end < 0 else end))
    return _mask(text, spans)


def _group(text: str, pos: int, opening: str = "{") -> tuple[str, int] | None:
    """Read a balanced TeX argument, allowing escaped braces."""
    while pos < len(text) and text[pos].isspace():
        pos += 1
    closing = "}" if opening == "{" else "]"
    if pos >= len(text) or text[pos] != opening:
        return None
    start, depth, i = pos + 1, 1, pos + 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == opening:
            depth += 1
        elif text[i] == closing:
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    return None


def _argument(text: str, command_end: int) -> tuple[str, int] | None:
    optional = _group(text, command_end, "[")
    return _group(text, optional[1] if optional else command_end)


def _command_args(text: str, names: set[str]):
    for match in _COMMAND.finditer(text):
        if match.group(1) in names:
            arg = _argument(text, match.end())
            if arg is not None:
                yield match.group(1), arg[0], match.start(), arg[1]


def _environment_spans(text: str) -> tuple[list[tuple[int, int]], list[dict]]:
    hidden, floats, stack = [], [], []
    for match in _ENV.finditer(text):
        kind, name = match.groups()
        if name not in _HIDDEN_ENVS:
            continue
        if kind == "begin":
            stack.append((name, match.start(), match.end()))
            continue
        found = next((i for i in range(len(stack) - 1, -1, -1)
                      if stack[i][0] == name), None)
        if found is None:
            continue
        _, start, content_start = stack.pop(found)
        hidden.append((start, match.end()))
        if name in _FLOATS:
            content = text[content_start:match.start()]
            captions = list(_command_args(content, {"caption"}))
            labels = [a for _, a, _, _ in _command_args(content, {"label"})]
            floats.append({"start": start, "end": match.end(), "env": name,
                           "caption": captions[0][1] if captions else "",
                           "labels": labels})
    # An unclosed hidden environment is unsafe to use as prose.
    hidden.extend((start, len(text)) for _, start, _ in stack)
    return hidden, sorted(floats, key=lambda f: f["start"])


def _inactive_spans(text: str) -> list[tuple[int, int]]:
    spans, depth, start = [], 0, 0
    for match in re.finditer(r"\\(if[a-zA-Z@]*|fi)\b", text):
        name = match.group(1)
        if name == "iffalse" and depth == 0:
            start, depth = match.start(), 1
        elif depth and name.startswith("if"):
            depth += 1
        elif depth and name == "fi":
            depth -= 1
            if depth == 0:
                spans.append((start, match.end()))
    if depth:
        spans.append((start, len(text)))
    return spans


def _render_text(text: str) -> str:
    """Conservative LaTeX simplification; preserve unknown commands and math."""
    wrappers = {"textbf", "textit", "texttt", "textrm", "textsf", "textnormal",
                "emph", "underline", "mbox"}
    for _ in range(8):
        replacements = list(_command_args(text, wrappers))
        if not replacements:
            break
        # Apply only outer, nonoverlapping matches; handle nested wrappers later.
        selected, previous_end = [], -1
        for _, content, start, end in replacements:
            if start >= previous_end:
                selected.append((start, end, content))
                previous_end = end
        for start, end, content in reversed(selected):
            text = text[:start] + content + text[end:]
    text = re.sub(r"\\(?:footnotesize|scriptsize|small|normalsize|large|centering|"
                  r"raggedright|noindent|bfseries|itshape)\b\s*", "", text)
    text = re.sub(r"\\(?:vspace|hspace)\*?\s*\{[^{}]*\}", " ", text)
    text = re.sub(r"\\(?:label)\s*\{[^{}]*\}", "", text)
    text = re.sub(r"\\(?:item)(?:\[[^]]*\])?\s*", " ", text)
    text = re.sub(r"\\(?:begin|end)\s*\{(?:itemize|enumerate|description)\}", " ", text)
    text = text.replace("~", " ")
    # Leave escaped math delimiters, operators and symbols intact.
    text = re.sub(r"\\([%&#_])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _normal(text: str) -> str:
    return re.sub(r"\s+", " ", _render_text(text)).casefold().strip(" .")


def _snippet_text(text: str) -> str:
    text = _strip_comments(text)
    text = _mask(text, _inactive_spans(text))
    hidden, _ = _environment_spans(text)
    hidden.extend((start, end) for _, _, start, end in
                  _command_args(text, set(_LEVELS)))
    return _normal(_mask(text, hidden))


def _references(text: str) -> list[str]:
    labels = []
    for name, arg, _, end in _command_args(text, _REF_NAMES):
        labels.extend(x.strip() for x in arg.split(",") if x.strip())
        if name.lower() == "crefrange":
            second = _group(text, end)
            if second:
                labels.append(second[0].strip())
    for match in re.finditer(r"\\hyperref\s*\[([^]]+)\]", text):
        labels.append(match.group(1).strip())
    return list(dict.fromkeys(labels))


def _terms(text: str) -> set[str]:
    text = re.sub(r"\\(?:cite\w*|ref|cref|Cref|autoref)\*?(?:\[[^]]*\])*"
                  r"\s*\{[^{}]*\}", " ", text)
    text = re.sub(r"\\[A-Za-z@]+", " ", _render_text(text))
    return {word.casefold() for word in re.findall(r"[A-Za-z][A-Za-z0-9_+.-]*", text)
            if len(word) > 2 and word.casefold() not in _STOP}


def _flatten_sections(items: Sequence[Mapping], parent: tuple = ()) -> list[dict]:
    result = []
    for item in items:
        start, end = int(item["start_line"]), int(item["end_line"])
        section = {"id": f"s:{start}", "title": str(item.get("title", "")),
                   "level": item.get("level", "section"),
                   "start_line": start, "end_line": end}
        path = parent + (section["title"],)
        section["path"] = list(path)
        result.append(section)
        result.extend(_flatten_sections(item.get("subsections", []), path))
    return result


def _section_at(line: int, sections: Sequence[dict]) -> dict:
    matching = [s for s in sections if s["start_line"] <= line <= s["end_line"]]
    if matching:
        return max(matching, key=lambda s: (len(s["path"]), s["start_line"]))
    return {"id": "s:unassigned", "title": "", "path": [], "level": "section",
            "start_line": 1, "end_line": 10**12}


def _source_index(structure: Mapping, source: str, issues: list[str]) -> dict:
    starts = [0] + [m.end() for m in re.finditer("\n", source)]
    line_count = len(source.splitlines())
    line_of = lambda offset: bisect.bisect_right(starts, offset)
    clean = _strip_comments(source)
    clean = _mask(clean, _inactive_spans(clean))
    hidden, floats = _environment_spans(clean)
    body = _mask(clean, hidden)
    document = re.search(r"\\begin\s*\{document\}", body)
    if document:
        body = _mask(body, [(0, document.end())])
    end_document = re.search(r"\\end\s*\{document\}", body)
    if end_document:
        body = _mask(body, [(end_document.start(), len(body))])

    headings = list(_command_args(body, set(_LEVELS)))
    sections = _flatten_sections(structure.get("sections", []))
    expected_lines = structure.get("line_count")
    mismatch = expected_lines is not None and int(expected_lines) != line_count
    invalid = any(s["start_line"] < 1 or s["end_line"] > line_count
                  or s["end_line"] < s["start_line"] for s in sections)
    if not sections or mismatch or invalid:
        if mismatch or invalid:
            issues.append("Structural line ranges do not match output_file; "
                          "section boundaries were rebuilt from source headings.")
        sections, stack = [], []
        for i, (level, title, start, _) in enumerate(headings):
            while stack and _LEVELS[stack[-1]["level"]] >= _LEVELS[level]:
                stack.pop()
            next_start = next((other[2] for other in headings[i + 1:]
                               if _LEVELS[other[0]] <= _LEVELS[level]), len(source))
            section = {"id": f"s:{line_of(start)}", "title": _render_text(title),
                       "level": level, "start_line": line_of(start),
                       "end_line": line_count if next_start == len(source) else line_of(next_start) - 1,
                       "path": [s["title"] for s in stack] + [_render_text(title)]}
            sections.append(section)
            stack.append(section)

    appendix_match = re.search(r"\\appendi(?:x|ces)\b", body)
    appendix_line = line_of(appendix_match.start()) if appendix_match else None
    excluded = []
    for section in sections:
        if _EXCLUDED_TITLE.search(section["title"]):
            a = starts[min(section["start_line"] - 1, len(starts) - 1)]
            b = starts[section["end_line"]] if section["end_line"] < len(starts) else len(source)
            excluded.append((a, b))
    heading_spans = [(start, end) for _, _, start, end in headings]
    command_spans = [(start, end) for _, _, start, end in
                     _command_args(body, {"label", "bibliography", "bibliographystyle",
                                          "includegraphics", "input", "include"})]
    body = _mask(body, excluded + heading_spans + command_spans)
    body = re.sub(r"\\(?:appendix|appendices|maketitle|newpage|clearpage)\b",
                  lambda m: " " * len(m.group()), body)
    # Do not add the abstract automatically; it frequently summarizes findings.
    abstract = re.search(r"\\begin\s*\{abstract\}.*?\\end\s*\{abstract\}", body, re.S)
    if abstract:
        body = _mask(body, [abstract.span()])
    cuts = {0, len(body)}
    for match in re.finditer(r"\n[ \t]*\n", body):
        cuts.update(match.span())
    for start, end in heading_spans + hidden:
        cuts.update((start, end))
    cuts = sorted(cuts)
    paragraphs = []
    for left, right in zip(cuts, cuts[1:]):
        part = body[left:right]
        if not part.strip():
            continue
        start = left + len(part) - len(part.lstrip())
        end = right - (len(part) - len(part.rstrip()))
        raw = body[start:end].strip()
        text = _render_text(raw)
        if len(re.findall(r"[A-Za-z]{2,}", text)) < 3:
            continue
        section = _section_at(line_of(start), sections)
        paragraph = {
            "id": f"p:{line_of(start)}:{line_of(end - 1)}:{_digest(raw, 8)}",
            "text": text, "latex": raw,
            "start_line": line_of(start), "end_line": line_of(end - 1),
            "section_id": section["id"], "section_path": section["path"],
            "section_level": section["level"],
            "paper_part": "appendix" if appendix_line and line_of(start) >= appendix_line else "main",
            "reference_labels": _references(raw), "visual_ids": [],
        }
        paragraphs.append(paragraph)
    for figure in floats:
        figure["start_line"] = line_of(figure["start"])
        figure["end_line"] = line_of(figure["end"] - 1)
        figure["section"] = _section_at(figure["start_line"], sections)
        figure["paper_part"] = ("appendix" if appendix_line and
                                  figure["start_line"] >= appendix_line else "main")
    label_lines = {arg: line_of(start) for _, arg, start, _ in
                   _command_args(clean, {"label"})}
    return {"paragraphs": paragraphs, "sections": sections, "floats": floats,
            "label_lines": label_lines, "appendix_line": appendix_line,
            "line_count": line_count}


def _match_float(record: Mapping, floats: Sequence[dict]) -> dict | None:
    caption = _normal(str(record.get("caption", "")))
    exact = [f for f in floats if caption and _normal(f["caption"]) == caption]
    if len(exact) == 1:
        return exact[0]
    label = str(record.get("latex_label", "")).strip()
    labelled = [f for f in (exact or floats) if label and label in f["labels"]]
    if len(labelled) == 1:
        candidate = labelled[0]
        if not caption or not candidate["caption"] or SequenceMatcher(
                None, caption, _normal(candidate["caption"])).ratio() >= 0.5:
            return candidate
    if caption:
        ranked = sorted(((SequenceMatcher(None, caption, _normal(f["caption"])).ratio(), i)
                         for i, f in enumerate(floats)), reverse=True)
        if ranked and ranked[0][0] >= 0.92 and (len(ranked) == 1 or
                                              ranked[0][0] - ranked[1][0] >= 0.08):
            return floats[ranked[0][1]]
    return None


def _printed_key(label: str) -> tuple[str, str] | None:
    match = re.search(r"\b(fig(?:ure)?s?|tables?)\.?\s*([A-Za-z]?\d+(?:\.\d+)*[A-Za-z]?)",
                      label, re.I)
    if match:
        kind = "table" if match.group(1).lower().startswith("tab") else "figure"
        return kind, match.group(2).casefold()
    return None


def _normalize_visuals(records: Sequence[Mapping], index: dict, source_path: Path,
                       include_appendix: bool, check_paths: bool,
                       issues: list[str]) -> list[dict]:
    visuals, seen = [], {}
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"Visual record {position} must be a mapping.")
        kind = str(record.get("type", "")).casefold()
        if kind not in {"figure", "table", "chart"}:
            issues.append(f"Skipped visual record {position}: unsupported type {kind!r}.")
            continue
        path_value = record.get("image_path")
        if not path_value:
            issues.append(f"Skipped visual record {position}: missing image_path.")
            continue
        path = Path(str(path_value)).expanduser()
        if not path.is_absolute():
            path = source_path.parent / path
        path = path.resolve()
        if check_paths and not path.is_file():
            issues.append(f"Skipped visual record {position}: image file does not exist: {path}")
            continue
        matched = _match_float(record, index["floats"])
        original_label = str(record.get("latex_label", "")).strip()
        labels = matched["labels"] if matched and matched["labels"] else ([original_label] if original_label else [])
        caption = (matched["caption"] if matched and matched["caption"] else
                   str(record.get("caption", "")))
        if not caption.strip():
            issues.append(f"Skipped visual record {position}: no caption could be resolved.")
            continue
        part = str(record.get("paper_part", "main")).casefold()
        if matched and index["appendix_line"] is not None:
            part = matched["paper_part"]
        if not include_appendix and part == "appendix":
            continue
        identity = ("source", matched["start"], matched["end"]) if matched else (
            "image", str(path), _normal(caption))
        if identity in seen:
            existing = seen[identity]
            existing["input_indices"].append(position)
            issues.append(f"Merged duplicate rendering record {position} into {existing['id']}.")
            continue
        visual_id = "v:" + _digest(str(path) + "\0" + _normal(caption))
        if original_label and matched and original_label not in labels:
            issues.append(f"Corrected label {original_label!r} for record {position} "
                          f"from source caption match: {labels!r}.")
        visual = {
            "id": visual_id, "type": kind, "image_path": str(path),
            "caption": _render_text(caption), "caption_latex": caption,
            "latex_label": labels[0] if labels else "", "latex_labels": labels,
            "original_latex_label": original_label,
            "printed_label": str(record.get("printed_label", "")),
            "paper_part": part, "input_section": str(record.get("section", "")),
            "input_indices": [position],
            "source_span": ({"start_line": matched["start_line"],
                             "end_line": matched["end_line"]} if matched else None),
            "source_match": "caption_or_label" if matched else "unmatched",
            "_float_section": matched["section"] if matched else None,
            "_snippets": [_snippet_text(str(t)) for t in record.get("texts", [])],
            "_entities": [str(t).casefold() for t in record.get("entities", [])],
        }
        visuals.append(visual)
        seen[identity] = visual
    return visuals


def _link_evidence(visuals: list[dict], index: dict, include_appendix: bool,
                   issues: list[str]) -> list[dict]:
    # All records, including out-of-scope ones, are supplied to this function so
    # duplicate printed/LaTeX labels are detected before scope filtering.
    label_map, printed_map = defaultdict(list), defaultdict(list)
    for visual in visuals:
        for label in visual["latex_labels"]:
            label_map[label].append(visual["id"])
        key = _printed_key(visual["printed_label"])
        if key:
            printed_map[key].append(visual["id"])
    for name, entries in (("LaTeX", label_map), ("printed", printed_map)):
        for label, ids in entries.items():
            if len(set(ids)) > 1:
                issues.append(f"Ambiguous {name} label {label!r}; references using "
                              "that label alone were not linked to either visual.")
    by_visual = defaultdict(list)
    for paragraph in index["paragraphs"]:
        ids = set()
        for label in paragraph["reference_labels"]:
            resolved = label_map.get(label, [])
            if len(resolved) == 1:
                ids.add(resolved[0])
        # A numeric boundary prevents Figure 1 from matching Figure 10.
        for match in re.finditer(
            r"\b(fig(?:ure)?s?|tables?)\.?\s+([A-Za-z]?\d+(?:\.\d+)*[A-Za-z]?)(?![\w.])",
            paragraph["text"], re.I,
        ):
            key = _printed_key(match.group())
            resolved = printed_map.get(key, [])
            if len(resolved) == 1:
                ids.add(resolved[0])
        paragraph["visual_ids"] = sorted(ids)
        if include_appendix or paragraph["paper_part"] != "appendix":
            for visual_id in ids:
                by_visual[visual_id].append(paragraph)
    for visual in visuals:
        linked = by_visual[visual["id"]]
        # Prefer substantive direct discussion, with supplied snippets as a hint.
        ranked = sorted(linked, key=lambda p: (-_discussion_score(p, visual), p["start_line"]))
        visual["_paragraphs"] = ranked
        if ranked:
            primary = ranked[0]
            visual["discussion_section_id"] = primary["section_id"]
            visual["discussion_section_path"] = primary["section_path"]
            visual["_section_level"] = primary["section_level"]
        elif visual["_float_section"]:
            section = visual["_float_section"]
            visual["discussion_section_id"] = section["id"]
            visual["discussion_section_path"] = section["path"]
            visual["_section_level"] = section["level"]
        else:
            section = _match_section_name(visual["input_section"], index["sections"])
            visual["discussion_section_id"] = section["id"]
            visual["discussion_section_path"] = section["path"]
            visual["_section_level"] = section["level"]
        descriptor = visual["caption"] + " " + " ".join(p["text"] for p in ranked[:2])
        visual["_terms"] = set(visual["_entities"]) if visual["_entities"] else _terms(descriptor)
        visual["_caption_refs"] = [label for label in _references(visual["caption_latex"])
                                    if len(label_map.get(label, [])) == 1]
    return [p for p in index["paragraphs"]
            if include_appendix or p["paper_part"] != "appendix"]


def _discussion_score(paragraph: dict, visual: dict) -> float:
    normal = _normal(paragraph["text"])
    snippet_match = any(len(normal) >= 30 and normal in snippet for snippet in visual["_snippets"])
    overlap = len(_terms(paragraph["text"]) & _terms(visual["caption"]))
    introductory = any(re.search(r"\b(?:introduction|conclusion)\b", p, re.I)
                       for p in paragraph["section_path"])
    return 3 * snippet_match + min(overlap, 10) + min(len(normal) / 300, 3) - 4 * introductory


def _match_section_name(name: str, sections: Sequence[dict]) -> dict:
    normal = _normal(name)
    matches = [s for s in sections if _normal(s["title"]) and normal.endswith(_normal(s["title"]))]
    return max(matches, key=lambda s: len(s["title"])) if matches else _section_at(-1, sections)


def _pair_scores(visuals: Sequence[dict]) -> dict[tuple[str, str], dict]:
    frequency = Counter(term for v in visuals for term in v["_terms"])
    weights = {term: 0.25 + math.log((len(visuals) + 1) / (count + 1))
               for term, count in frequency.items()}
    scores = {}
    for a, b in itertools.combinations(visuals, 2):
        if a["image_path"] == b["image_path"]:
            continue
        a_pars, b_pars = {p["id"] for p in a["_paragraphs"]}, {p["id"] for p in b["_paragraphs"]}
        common = sorted(a_pars & b_pars)
        caption_link = bool(set(a["_caption_refs"]) & set(b["latex_labels"]) or
                            set(b["_caption_refs"]) & set(a["latex_labels"]))
        same_section = (a["discussion_section_id"] == b["discussion_section_id"]
                        and a["discussion_section_id"] != "s:unassigned"
                        and _LEVELS.get(a["_section_level"], 0) >= 3)
        union, shared = a["_terms"] | b["_terms"], a["_terms"] & b["_terms"]
        total = sum(weights[t] for t in sorted(union))
        overlap = sum(weights[t] for t in sorted(shared)) / total if total else 0.0
        score = 3.0 * bool(common) + 3.0 * caption_link + 2.0 * overlap + float(same_section)
        scores[tuple(sorted((a["id"], b["id"])))] = {
            "score": score, "co_reference_paragraph_ids": common,
            "caption_reference": caption_link, "same_specific_section": same_section,
            "weighted_term_overlap": overlap,
            "shared_terms": sorted(shared, key=lambda t: (-weights[t], t))[:20],
            "overlap_method": "idf_weighted_terms",
        }
    return scores


def _public(record: dict) -> dict:
    return copy.deepcopy({key: value for key, value in record.items()
                          if not key.startswith("_")})


def _context_text(visuals: Sequence[dict], paragraphs: Sequence[dict]) -> str:
    parts = []
    for visual in visuals:
        # Internal IDs remain unambiguous even when printed labels are wrong.
        label = ", ".join(visual["latex_labels"]) or "unlabelled"
        parts.append(f"[{visual['id']} | {visual['type']} | {label}]\n"
                     f"Caption: {visual['caption']}")
    for paragraph in sorted(paragraphs, key=lambda p: (p["start_line"], p["id"])):
        heading = " > ".join(paragraph["section_path"])
        parts.append(f"[{paragraph['id']} | {heading}]\n{paragraph['text']}")
    return "\n\n".join(parts)


def _count(text: str, token_counter: Callable[[str], int] | None) -> int:
    count = token_counter(text) if token_counter else math.ceil(len(text) / 4)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("token_counter must return a nonnegative integer.")
    return count


def _build_context(visuals: list[dict], paragraphs: list[dict], index: dict,
                   token_counter: Callable | None, max_tokens: int,
                   max_paragraphs: int, require_body_text: bool) -> tuple[list[dict], dict, str | None]:
    chosen: dict[str, dict] = {}
    reasons: dict[str, list[str]] = defaultdict(list)
    omitted = set()

    def add(paragraph: dict, reason: str) -> bool:
        key = paragraph["id"]
        if key in chosen:
            if reason not in reasons[key]:
                reasons[key].append(reason)
            return True
        text = _context_text(visuals, list(chosen.values()) + [paragraph])
        if len(chosen) >= max_paragraphs or _count(text, token_counter) > max_tokens:
            omitted.add(key)
            return False
        chosen[key] = paragraph
        reasons[key].append(reason)
        return True

    if _count(_context_text(visuals, []), token_counter) > max_tokens:
        return [], {}, "captions_exceed_budget"

    if len(visuals) == 2:
        common = {p["id"] for p in visuals[0]["_paragraphs"]} & {
            p["id"] for p in visuals[1]["_paragraphs"]}
        bridges = [p for p in paragraphs if p["id"] in common]
        bridges.sort(key=lambda p: (-sum(_discussion_score(p, v) for v in visuals), p["start_line"]))
        for paragraph in bridges:
            if add(paragraph, "co_reference"):
                break

    for visual in visuals:
        if any(visual["id"] in p["visual_ids"] for p in chosen.values()):
            continue
        options = list(visual["_paragraphs"])
        reason = "direct_reference"
        if not options:
            # Local fallback is only a candidate association, not gold evidence.
            section_id = visual["discussion_section_id"]
            candidates = [p for p in paragraphs if p["section_id"] == section_id
                          and section_id != "s:unassigned"]
            options = sorted(candidates, key=lambda p: (
                -len(_terms(p["text"]) & visual["_terms"]),
                abs(p["start_line"] - (visual["source_span"] or {"start_line": p["start_line"]})["start_line"]),
                p["start_line"],
            ))
            reason = "section_fallback"
        found = any(add(paragraph, reason) for paragraph in options)
        if options and not found:
            return [], {}, "discussion_exceeds_budget"
        if not found and require_body_text:
            return [], {}, "no_source_discussion"

    # Resolve clear local antecedents before spending budget on optional context.
    positions = {p["id"]: i for i, p in enumerate(paragraphs)}
    for paragraph in list(chosen.values()):
        i = positions[paragraph["id"]]
        if i and re.match(r"(?:This|These|Such|To test this|To investigate this|"
                          r"However|In contrast|As a result)\b", paragraph["text"]):
            previous = paragraphs[i - 1]
            if previous["section_id"] == paragraph["section_id"]:
                if not add(previous, "antecedent"):
                    return [], {}, "antecedent_exceeds_budget"

    # Resolve non-visual section/equation references by source line; never pull
    # a table's LaTeX body into the text context.
    labels = list(dict.fromkeys(
        [label for v in visuals for label in _references(v["caption_latex"])] +
        [label for p in chosen.values() for label in p["reference_labels"]]
    ))
    unresolved = []
    for label in labels:
        line = index["label_lines"].get(label)
        if line is None:
            unresolved.append(label)
            continue
        if any(f["start_line"] <= line <= f["end_line"] for f in index["floats"]):
            continue
        containing = [p for p in paragraphs if p["start_line"] <= line <= p["end_line"]]
        if not containing:
            section = _section_at(line, index["sections"])
            containing = [p for p in paragraphs if line <= p["start_line"] <= line + 12
                          and section["title"] in p["section_path"]][:1]
        if not containing or not add(containing[0], "referenced_definition"):
            unresolved.append(label)

    # Additional direct discussion retains qualifications when they are nearby.
    for visual in visuals:
        for paragraph in visual["_paragraphs"][:2]:
            add(paragraph, "additional_discussion")

    # Add at most one related setup/metric paragraph, using transparent lexical
    # matching. This is bounded retrieval, not guaranteed dependency closure.
    terms = set().union(*(v["_terms"] for v in visuals))
    methods = []
    for paragraph in paragraphs:
        if paragraph["id"] in chosen:
            continue
        if any(re.search(r"setup|preliminar|method|metric|hyperparameter|evaluation|"
                         r"experimental detail", title, re.I) for title in paragraph["section_path"]):
            shared = len(terms & _terms(paragraph["text"]))
            if shared >= 2:
                methods.append((shared, paragraph))
    methods.sort(key=lambda item: (-item[0], item[1]["start_line"]))
    for _, paragraph in methods:
        if add(paragraph, "related_setup"):
            break

    result = []
    for paragraph in sorted(chosen.values(), key=lambda p: (p["start_line"], p["id"])):
        item = _public(paragraph)
        item["selection_reasons"] = reasons[paragraph["id"]]
        result.append(item)
    return result, {"unresolved_reference_labels": sorted(set(unresolved)),
                    "omitted_paragraph_ids_due_to_budget": sorted(omitted - set(chosen)),
                    "dependency_check": "bounded_heuristic"}, None


def _validate_bundle(bundle: dict, validator: Callable, paragraphs: list[dict],
                     token_counter: Callable | None, max_tokens: int,
                     max_paragraphs: int) -> tuple[bool, dict]:
    def call():
        verdict = validator(copy.deepcopy(bundle))
        if isinstance(verdict, bool):
            return {"accept": verdict}
        if not isinstance(verdict, Mapping) or not isinstance(verdict.get("accept"), bool):
            raise ValueError("bundle_validator must return bool or a mapping with boolean 'accept'.")
        verdict = copy.deepcopy(dict(verdict))
        json.dumps(verdict)  # Fail clearly instead of returning a non-JSON bundle.
        return verdict

    verdict = call()
    requests = verdict.get("add_source_lines", [])
    if not requests:
        return verdict["accept"], {"status": "callback", "verdict": verdict, "repair_applied": False}
    if not isinstance(requests, list):
        raise ValueError("add_source_lines must be a list of [start_line, end_line] ranges.")
    wanted = {}
    for span in requests:
        if (not isinstance(span, (list, tuple)) or len(span) != 2 or
                any(isinstance(x, bool) or not isinstance(x, int) for x in span) or
                span[0] < 1 or span[1] < span[0]):
            raise ValueError("Invalid add_source_lines range.")
        matches = [p for p in paragraphs if p["start_line"] <= span[1] and p["end_line"] >= span[0]]
        if not matches:
            return False, {"status": "callback", "verdict": verdict,
                           "repair_applied": False, "reason": "requested_context_unavailable"}
        for paragraph in matches:
            wanted[paragraph["id"]] = paragraph
    expanded = {p["id"]: p for p in bundle["paragraphs"]}
    additions = set(wanted) - set(expanded)
    if not additions:
        return False, {"status": "callback", "verdict": verdict,
                       "repair_applied": False, "reason": "repair_added_no_context"}
    for key in sorted(additions):
        item = _public(wanted[key])
        item["selection_reasons"] = ["validator_requested"]
        expanded[key] = item
    ordered = sorted(expanded.values(), key=lambda p: (p["start_line"], p["id"]))
    context = _context_text(bundle["visuals"], ordered)
    count = _count(context, token_counter)
    if len(ordered) > max_paragraphs or count > max_tokens:
        return False, {"status": "callback", "verdict": verdict,
                       "repair_applied": False, "reason": "requested_context_exceeds_budget"}
    bundle["paragraphs"], bundle["context_text"] = ordered, context
    bundle["text_token_count"] = count
    second = call()
    accepted = second["accept"] and not second.get("add_source_lines")
    return accepted, {"status": "callback", "verdict": second,
                      "initial_verdict": verdict, "repair_applied": True}


def sample_evidence_bundles(
    structural_index: Mapping[str, Any],
    figures_tables: Sequence[Mapping[str, Any]],
    *,
    n_bundles: int = 8,
    seed: int | str | None = 42,
    pair_fraction: float = 0.5,
    exploration_probability: float = 0.2,
    max_visual_uses: int = 3,
    include_appendix: bool = True,
    max_text_tokens: int = 2000,
    max_paragraphs: int = 8,
    max_attempts: int | None = None,
    min_pair_score: float = 0.15,
    require_body_text: bool = True,
    balance_modalities: bool = True,
    check_image_paths: bool = False,
    token_counter: Callable[[str], int] | None = None,
    bundle_validator: Callable[[dict], bool | Mapping[str, Any]] | None = None,
    return_report: bool = False,
) -> list[dict] | tuple[list[dict], dict]:
    """Return candidate bundles using the two input objects from the extractor.

    Parameters
    ----------
    structural_index:
        Contains output_file and nested sections. Relative output_file paths are
        resolved against the current directory. Image paths are resolved against
        output_file's parent. Neither input is mutated.
    figures_tables:
        Extracted visual records. ``texts`` are retrieval hints, never copied into
        bundles without source grounding. Duplicate labels produce diagnostics.
    n_bundles / pair_fraction:
        Desired total and pair fraction. Quotas are soft when candidates run out.
        Set pair_fraction=0 or 1 for strictly singleton-only or pair-only output.
    seed:
        Local random.Random seed. A fixed non-None seed makes selection repeatable
        for the same inputs, options, Python version and deterministic callbacks.
    max_visual_uses:
        Hard reuse cap across accepted bundles, including both members of pairs.
    include_appendix:
        Applies to visuals AND paragraphs. True by default because the supplied
        example stores every table in its appendix.
    min_pair_score:
        Minimum heuristic affinity without a validator; set 0 for unrestricted
        exploration. With bundle_validator, low-scoring pairs may be accepted by
        the callback. A high score never establishes scientific compatibility.
    require_body_text:
        Require a source paragraph for each visual. With False, captions alone
        are allowed when no discussion is available (but not as a budget bypass).
    bundle_validator:
        Optional local/VLM check. See the module docstring for the callback and
        one-repair protocol. The sampler itself never makes API calls.
    return_report:
        False: list of bundles. True: (bundles, report). The report records metadata
        issues, rejections, coverage, quotas, and shortfalls. Without a report,
        a summary UserWarning is emitted if issues/shortfalls occur.

    Other options control token/paragraph budgets, exploration, file existence,
    modality coverage and a finite attempt limit. The report specifies whether
    token counts were estimated. max_text_tokens excludes image tokens.
    """
    if not isinstance(structural_index, Mapping):
        raise TypeError("structural_index must be a mapping.")
    if isinstance(figures_tables, (str, bytes, Mapping)) or not isinstance(figures_tables, Sequence):
        raise TypeError("figures_tables must be a list/sequence of visual mappings.")
    for name, value, minimum in (
        ("n_bundles", n_bundles, 0), ("max_visual_uses", max_visual_uses, 1),
        ("max_text_tokens", max_text_tokens, 1), ("max_paragraphs", max_paragraphs, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    for name, value in (("pair_fraction", pair_fraction),
                        ("exploration_probability", exploration_probability)):
        if not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1.")
    if not isinstance(min_pair_score, (float, int)) or not math.isfinite(min_pair_score) or min_pair_score < 0:
        raise ValueError("min_pair_score must be finite and nonnegative.")
    if max_attempts is not None and (isinstance(max_attempts, bool) or
                                   not isinstance(max_attempts, int) or max_attempts < 0):
        raise ValueError("max_attempts must be None or a nonnegative integer.")
    for name, callback in (("token_counter", token_counter), ("bundle_validator", bundle_validator)):
        if callback is not None and not callable(callback):
            raise TypeError(f"{name} must be callable or None.")
    if seed is not None and not isinstance(seed, (int, str)):
        raise TypeError("seed must be an integer, string or None.")
    if not structural_index.get("output_file"):
        raise ValueError("structural_index['output_file'] is required.")
    path = Path(str(structural_index["output_file"])).expanduser().resolve()
    try:
        source_bytes = path.read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Flattened LaTeX file not found: {path}. "
                                "Run on the machine holding output_file or update that path.") from exc
    source = source_bytes.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    issues: list[str] = []
    index = _source_index(structural_index, source, issues)
    # Build reference maps before scope filtering, preserving ambiguity checks.
    all_visuals = _normalize_visuals(figures_tables, index, path, True, check_image_paths, issues)
    paragraphs = _link_evidence(all_visuals, index, include_appendix, issues)
    visuals = [v for v in all_visuals if include_appendix or v["paper_part"] != "appendix"]
    visuals.sort(key=lambda v: v["id"])
    by_id = {v["id"]: v for v in visuals}
    pair_scores = _pair_scores(visuals)
    requested_pairs = int(math.floor(n_bundles * pair_fraction + 0.5))
    desired = {1: n_bundles - requested_pairs, 2: requested_pairs}
    enabled_sizes = ([1] if pair_fraction == 0 else [2] if pair_fraction == 1 else [1, 2])
    rng = random.Random(seed)
    attempts_limit = max_attempts if max_attempts is not None else max(40, n_bundles * 20)
    attempted: set[tuple[str, ...]] = set()
    accepted, rejections = [], Counter()
    uses, section_uses, kind_uses, pair_kind_uses, size_uses = (Counter() for _ in range(5))
    attempts = 0

    def modality(v: dict) -> str:
        return "table" if v["type"] == "table" else "figure"

    def choose(items, weights):
        return rng.choices(items, weights=weights, k=1)[0]

    while len(accepted) < n_bundles and attempts < attempts_limit:
        available = [v for v in visuals if uses[v["id"]] < max_visual_uses]
        available_ids = {v["id"] for v in available}
        single_ids = [v["id"] for v in available if (v["id"],) not in attempted]
        neighbors: dict[str, list[str]] = defaultdict(list)
        for key in pair_scores:
            a, b = key
            if key not in attempted and a in available_ids and b in available_ids:
                neighbors[a].append(b)
                neighbors[b].append(a)
        sizes = [s for s in enabled_sizes if (single_ids if s == 1 else neighbors)]
        if not sizes:
            break
        deficits = [max(0, desired[s] - size_uses[s]) for s in sizes]
        size = choose(sizes, deficits if any(deficits) else [1] * len(sizes))
        anchors = single_ids if size == 1 else sorted(neighbors)
        sections: dict[str, list[str]] = defaultdict(list)
        for visual_id in anchors:
            sections[by_id[visual_id]["discussion_section_id"]].append(visual_id)
        section_ids = sorted(sections)
        section_id = choose(section_ids, [1 / (1 + section_uses[s]) for s in section_ids])
        ids = sections[section_id]
        weights = [1 / ((1 + uses[v]) * (1 + kind_uses[modality(by_id[v])])
                        if balance_modalities else (1 + uses[v])) for v in ids]
        anchor_id = choose(ids, weights)
        selected_ids = [anchor_id]
        route, pair_info = "singleton", None
        if size == 2:
            partners = sorted(neighbors[anchor_id])
            weights = []
            for partner in partners:
                key = tuple(sorted((anchor_id, partner)))
                pair_kind = "+".join(sorted((modality(by_id[anchor_id]), modality(by_id[partner]))))
                weight = pair_scores[key]["score"] / (1 + uses[partner])
                if balance_modalities:
                    weight /= 1 + pair_kind_uses[pair_kind]
                weights.append(weight)
            if rng.random() < exploration_probability or not any(weights):
                partner = rng.choice(partners)
                route = "exploration"
            else:
                partner = choose(partners, weights)
                route = "affinity"
            selected_ids.append(partner)
            pair_info = copy.deepcopy(pair_scores[tuple(sorted(selected_ids))])
        key = tuple(sorted(selected_ids))
        attempted.add(key)
        attempts += 1
        if pair_info and pair_info["score"] < min_pair_score and bundle_validator is None:
            rejections["low_pair_affinity"] += 1
            continue
        # Presentation order is source order, not anchor order.
        selected = sorted((by_id[v] for v in selected_ids), key=lambda v: (
            (v["source_span"] or {"start_line": 10**12})["start_line"], v["id"]))
        context_paragraphs, context_notes, failure = _build_context(
            selected, paragraphs, index, token_counter, max_text_tokens,
            max_paragraphs, require_body_text,
        )
        if failure:
            rejections[failure] += 1
            continue
        context = _context_text(selected, context_paragraphs)
        bundle = {
            "bundle_id": "b:" + _digest(source_hash + "\0" + "\0".join(key)),
            "paper_title": str(structural_index.get("title", "")),
            "source": {"output_file": str(path), "sha256": source_hash},
            "visual_ids": [v["id"] for v in selected],
            "visuals": [_public(v) for v in selected],
            "paragraphs": context_paragraphs, "context_text": context,
            "text_token_count": _count(context, token_counter),
            "token_count_method": "custom" if token_counter else "estimated_chars_div_4",
            "sampling": {"version": __version__, "seed": seed, "anchor_id": anchor_id,
                         "route": route, "size": size, "pair_affinity": pair_info,
                         "selection_attempt": attempts},
            "context_notes": context_notes,
            "validation": {"status": "heuristic_only",
                           "image_readability_checked": False,
                           "scientific_compatibility_checked": False},
        }
        if bundle_validator is not None:
            valid, verdict = _validate_bundle(bundle, bundle_validator, paragraphs,
                                              token_counter, max_text_tokens, max_paragraphs)
            bundle["validation"] = verdict
            if not valid:
                rejections["validator_rejected"] += 1
                continue
        # Include context in the ID because budgets/callback repairs may change it.
        bundle["bundle_id"] = "b:" + _digest(source_hash + "\0" + "\0".join(key) +
                                                "\0" + bundle["context_text"])
        accepted.append(bundle)
        size_uses[size] += 1
        for visual in selected:
            uses[visual["id"]] += 1
            section_uses[visual["discussion_section_id"]] += 1
            kind_uses[modality(visual)] += 1
        if size == 2:
            pair_kind_uses["+".join(sorted(modality(v) for v in selected))] += 1

    report = {
        "sampler_version": __version__, "source_file": str(path), "source_sha256": source_hash,
        "requested_bundles": n_bundles, "returned_bundles": len(accepted),
        "shortfall": n_bundles - len(accepted), "attempts": attempts,
        "attempt_limit": attempts_limit, "eligible_visuals": len(visuals),
        "eligible_paragraphs": len(paragraphs),
        "requested_sizes": {"singleton": desired[1], "pair": desired[2]},
        "returned_sizes": {"singleton": size_uses[1], "pair": size_uses[2]},
        "visual_usage": dict(sorted(uses.items())),
        "section_usage": dict(sorted(section_uses.items())),
        "modality_usage": dict(sorted(kind_uses.items())),
        "pair_modality_usage": dict(sorted(pair_kind_uses.items())),
        "unique_visuals_used": len(uses), "rejections": dict(sorted(rejections.items())),
        "issues": list(dict.fromkeys(issues)),
        "settings": {"seed": seed, "include_appendix": include_appendix,
                     "pair_fraction": pair_fraction, "exploration_probability": exploration_probability,
                     "max_visual_uses": max_visual_uses, "max_text_tokens": max_text_tokens,
                     "max_paragraphs": max_paragraphs, "min_pair_score": min_pair_score,
                     "require_body_text": require_body_text, "balance_modalities": balance_modalities,
                     "check_image_paths": check_image_paths,
                     "semantic_validator_supplied": bundle_validator is not None,
                     "token_count_method": "custom" if token_counter else "estimated_chars_div_4"},
    }
    if return_report:
        return accepted, report
    if issues or report["shortfall"]:
        warnings.warn(f"Evidence sampler returned {len(accepted)}/{n_bundles} bundles "
                      f"with {len(report['issues'])} metadata issue(s). Use return_report=True "
                      "to inspect diagnostics.", UserWarning, stacklevel=2)
    return accepted
