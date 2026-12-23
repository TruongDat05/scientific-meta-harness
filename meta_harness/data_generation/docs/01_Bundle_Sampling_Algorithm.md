# SySClaim — Bundle sampling: algorithm and implementation

Technical release documentation for `sample_evidence_bundles()` in `evidence_bundle_sampler.py`, version **1.0.0**.

## 1. Purpose and scope

The sampler turns a flattened LaTeX paper and its extracted figure/table metadata into a small collection of candidate evidence contexts. A context contains one visual or an unordered pair of visuals, their captions, and complete source paragraphs selected to help interpret them. It is the input to factual inventory extraction, rather than a set of claims or an annotation of gold supporting evidence.

The implementation combines conservative source parsing, reference resolution, an explicit pair-affinity score, and sampling that discourages repeated use of the same visual, section, or modality. It uses Python's standard library and makes no model or network calls. A caller may supply a semantic validator; any model calls made inside that callback belong to the caller.

The important distinction is between **candidate association** and **scientific support**. Two visuals can share a section or vocabulary while discussing incompatible experiments. The sampler records why it selected them; later stages must establish whether their evidence supports a claim.

## 2. Inputs and the source-of-truth rule

`structural_index` is a mapping with an `output_file` path and, normally, nested `sections`. Section records identify a title, level, one-based inclusive start/end lines, and optional subsections. A title and expected line count may also be present. Relative `output_file` paths are resolved from the working directory.

`figures_tables` is a sequence of mappings. Relevant fields include `type`, `image_path`, `caption`, `texts`, `section`, `paper_part`, `latex_label`, and `printed_label`. An optional `entities` list can replace automatically extracted lexical terms for similarity scoring. Supported visual types are `figure`, `table`, and `chart`; charts count with figures when balancing modalities.

The function reads the flattened source file once. It decodes UTF-8 with an optional byte-order mark and normalizes line endings for parsing. The source SHA-256 is computed from the original bytes, before normalization. Image paths are resolved against the flattened source file's parent directory.

The metadata's `texts` field supplies retrieval hints only. Its content is never copied into a bundle as a paragraph. Returned paragraph text must be recovered from the flattened source. This prevents a stale or incorrectly associated metadata excerpt from silently becoming scientific evidence. Neither input object is mutated.

## 3. Control flow

```mermaid
flowchart TD
    A["Source and visual metadata"] --> B["Parse eligible paragraphs"]
    B --> C["Normalize visuals and resolve references"]
    C --> D["Score all visual pairs"]
    D --> E["Choose an untried singleton or pair"]
    E --> F{"Affinity and context budgets pass?"}
    F -->|No| J["Record rejection"]
    F -->|Yes| G{"Validator supplied?"}
    G -->|No| I["Accept candidate bundle"]
    G -->|Yes| H["Validate and optionally add source context once"]
    H -->|Accept| I
    H -->|Reject| J
    I --> K{"Quota or stopping limit reached?"}
    J --> K
    K -->|No| E
    K -->|Yes| L["Return bundles and optional report"]
```

## 4. Conservative parsing of the flattened paper

### 4.1 Preserve offsets while removing unusable material

The parser masks unwanted characters with spaces while preserving newline positions. It can therefore recover source line numbers after removing material that must not be treated as prose. Comments begin at an unescaped percent sign; an odd number of preceding backslashes prevents that sign from starting a comment.

Known figure/table environments and other non-prose environments are tracked with an environment stack. Their spans are masked from body paragraphs. Captions, labels, and source spans are still recovered from recognized float environments. An unclosed hidden environment is masked through the end of the source, which favors omission over accidentally interpreting a table body as text.

Explicit `iffalse` blocks are masked, including nested conditionals inside those blocks. This does not constitute general TeX conditional evaluation. Preamble material before the document environment and material after its end are masked when those delimiters exist.

### 4.2 Recover and repair section boundaries

Nested supplied section records are flattened into paths such as `Experiments > Ablations`. A paragraph is assigned to the deepest matching section, breaking a remaining tie by the latest start line.

If no sections are supplied, their ranges are invalid, or the supplied line count differs from the file's line count, boundaries are rebuilt from recognized source headings. The heading hierarchy determines each path; a heading's extent ends before the next heading of equal or higher level. A mismatch or invalid supplied range also produces a diagnostic.

Sections with titles matching related work, acknowledgments, references/bibliography, checklists, or impact statements are excluded. The abstract is also masked rather than automatically added as evidence. Appendix status is inferred from the appendix marker when possible.

### 4.3 Form paragraphs without importing table data

Blank lines, heading spans, and hidden-environment spans define paragraph cut points. Empty pieces and pieces with fewer than three alphabetic words of length at least two are discarded. Formatting wrappers such as bold and emphasis are simplified through a bounded sequence of replacements. Unknown commands and mathematics remain; the implementation is deliberately not a complete TeX interpreter.

Each retained paragraph records its simplified text, masked-source LaTeX fragment, section path, paper part, reference labels, and one-based inclusive source line range. Its local ID combines that range with a shortened hash of the fragment. Interpret paragraph IDs within the corresponding source hash.

## 5. Normalize visual records and repair metadata

For each record, the sampler checks the record type, supported visual kind, path, and recoverable caption. `check_image_paths=True` additionally requires the resolved file to exist. It does not open or decode the image and does not establish readability.

Visual-to-float matching uses the following precedence:

1. A unique normalized caption match is preferred.
2. A unique LaTeX-label match is accepted when the caption is absent or sufficiently compatible. The caption similarity threshold for this check is 0.5.
3. A fuzzy caption match is accepted only when the best similarity is at least 0.92 and exceeds the runner-up by at least 0.08.

`SequenceMatcher` provides these string similarities. A matched source float can correct an incorrect input label, caption, section, or appendix association. This repair is reported.

Duplicate rendering records are merged when they identify the same matched source float. Unmatched records are deduplicated by resolved image path and normalized caption. Distinct images are not merged simply because their printed numbers or labels coincide. The visual ID hashes the resolved path and normalized caption, so moving the same image to a new absolute path can change its ID.

All normalized visuals participate in ambiguity detection before appendix filtering. Otherwise an excluded appendix item could leave a duplicate label looking falsely unique in the main paper.

## 6. Connect visuals to source discussion

The sampler constructs maps from LaTeX labels and printed labels to visual IDs. A reference resolves only when it maps to exactly one visual. Ambiguous labels produce issues and do not link the paragraph to either visual by that label alone. Printed-number matching uses boundaries so that a reference to Figure 1 does not accidentally match Figure 10.

Supported reference commands include common `ref`, `cref`, `autoref`, subfigure, equation, and hyperreference forms. Range handling recovers explicit endpoints; it does not expand arbitrary printed ranges or custom macros.

Directly linked paragraphs are ranked for each visual by:

```text
discussion_score =
    3 × snippet_match
  + min(shared_caption_terms, 10)
  + min(normalized_paragraph_characters / 300, 3)
  - 4 × introduction_or_conclusion
```

Here, `snippet_match` means that a normalized source paragraph of at least 30 characters occurs inside an input hint snippet. Lexical overlap favors substantive discussion; the length term rewards some context; the last term discourages broad introductory or concluding summaries. These are retrieval heuristics, not evidence-quality probabilities.

The best direct discussion determines a visual's discussion section. If none exists, the sampler falls back to the matched float's section, then to matching the supplied section name. The visual's term set comes from curated `entities` when supplied; otherwise it comes from its caption and two best discussion paragraphs after stop-word removal.

## 7. Pair-affinity calculation

Every unordered pair with different resolved image paths receives a transparent score. Let `N` be the number of eligible visuals and `df(t)` the number whose term set contains term `t`:

```text
w(t) = 0.25 + log((N + 1) / (df(t) + 1))
overlap(A, B) = sum(w(t), shared terms) / sum(w(t), union terms)

pair_score(A, B) =
    3 × has_common_reference_paragraph
  + 3 × caption_references_the_other_visual
  + 2 × overlap(A, B)
  + 1 × shares_specific_discussion_section
```

An empty term union yields zero overlap. A specific discussion section must be assigned and have at least subsection depth. Sharing a broad top-level section does not earn that final point. Common paragraphs and caption references provide stronger association signals than vocabulary alone.

The result retains component values, common paragraph IDs, and up to 20 shared terms ordered by weight. It is not a learned semantic score and is not normalized to a probability.

## 8. Sampling policy and diversity accounting

### 8.1 Singleton and pair targets

The desired pair count is `floor(n_bundles × pair_fraction + 0.5)`. The rest are singleton targets. With the default request of eight bundles and a pair fraction of 0.5, the soft targets are four of each.

At exactly zero or one, `pair_fraction` enables only singletons or only pairs respectively. Intermediate fractions enable both sizes and permit the mix to change when candidates run out. The selected size is weighted by its remaining positive deficit; once all available deficits are zero, available sizes receive equal weights.

### 8.2 Choose an anchor

Available visuals must be below the hard reuse cap. Singleton keys and pair keys already attempted are removed. Candidate anchors are grouped by discussion section. A section is sampled with weight `1 / (1 + section_uses)`, then an anchor within it with inverse visual usage and, when enabled, inverse modality usage.

This two-level procedure encourages section coverage before choosing among individual visuals. The weights change only after acceptance. Failed candidates count as attempts, but do not consume accepted-use capacity.

### 8.3 Choose a partner

For a pair, the affinity-route weight is the pair score divided by `1 + partner_uses`. With modality balancing, it is also divided by `1 + pair_modality_uses`. With probability 0.2 by default, the partner is chosen uniformly from available partners instead. Uniform choice is also used if all affinity weights are zero.

Exploration changes selection probability; it does not bypass acceptance rules. Without a callback, even an explored pair must meet `min_pair_score`. With a callback, low-affinity pairs can proceed to semantic validation. The heuristic score is still recorded.

Selected visuals are presented in source order, rather than anchor order. Their unordered key is marked attempted before context construction, so a rejected key is not sampled repeatedly within the same invocation.

## 9. Construct a budgeted text context

The budget covers the rendered captions, section headings, identifiers, and paragraphs produced by `_context_text()`. It excludes image tokens. The default estimate is `ceil(characters / 4)`; a supplied tokenizer can replace it. The custom counter must return a nonnegative integer.

Paragraphs are added whole and deduplicated by ID. Their priority is:

1. For a pair, add the best paragraph referencing both visuals, if one fits.
2. Ensure each visual has discussion. Prefer direct references; otherwise rank paragraphs from its discussion section by lexical overlap and proximity.
3. Add a preceding same-section paragraph when a chosen paragraph starts with an antecedent-dependent phrase such as “This,” “However,” or “In contrast.”
4. Resolve selected non-visual references to a containing paragraph or limited nearby definition context. Float bodies are never imported.
5. Attempt additional direct discussion from each visual's first two linked paragraphs.
6. Add at most one related setup, metric, methods, or evaluation paragraph sharing at least two terms.

If captions alone exceed the budget, the candidate is rejected. Failure to fit required discussion or an antecedent also rejects it. Optional additions can be omitted with diagnostics. `require_body_text=False` permits a caption-only candidate when discussion is absent; it does not permit dropping existing required discussion simply to evade the budget.

Reference retrieval is bounded. Unresolved references and budget omissions remain visible in `context_notes`; the algorithm does not claim full dependency closure.

## 10. Optional validation and one context repair

The validator receives a deep copy of the candidate bundle. It returns a Boolean or a JSON-serializable mapping containing Boolean `accept`. It may request existing source context using `add_source_lines`, a list of inclusive line ranges.

For a repair, the sampler finds eligible source paragraphs intersecting those ranges, deduplicates them, adds them whole, and rebuilds the context. It rejects requests with unavailable context, no new context, or an expanded context exceeding either budget. A repaired candidate is submitted once more. The second verdict must accept and request no further additions.

The callback cannot add invented prose through this protocol. Its exceptions propagate; they are not misreported as ordinary scientific rejections. Also, callback validation does not automatically mean that image readability or scientific compatibility has been established: the callback's actual procedure determines those assurances.

## 11. Identity, outputs, and stopping

The final bundle ID hashes the original source-byte hash, sorted visual IDs, and final `context_text`. Including context makes budget changes and validator repairs visible in identity. The initial ID observed by a validator is provisional; the final ID is recomputed after validation.

| Output field | Meaning |
|---|---|
| `source` | Resolved source path and original-byte SHA-256. |
| `visuals`, `visual_ids` | Public visual records in presentation order. |
| `paragraphs` | Complete selected source paragraphs, locators, and selection reasons. |
| `context_text` | Ready-to-use captions and prose. |
| `text_token_count`, `token_count_method` | Custom count or explicit character-based estimate. |
| `sampling` | Seed, route, size, affinity details, and attempt number. |
| `context_notes` | Unresolved references and omitted optional context. |
| `validation` | Heuristic-only status or the callback verdict/repair record. |

The loop stops at the requested accepted count, the attempt limit, or exhaustion of untried candidates respecting reuse caps. The default attempt limit is `max(40, 20 × n_bundles)`. Shortfalls are valid outputs. With `return_report=True`, the second return value records requested/returned sizes, rejections, usage, issues, settings, and coverage. Otherwise, metadata issues or a shortfall produce a summary `UserWarning`.

## 12. Pseudocode

```text
validate arguments
read source bytes, hash bytes, normalize text
index paragraphs, sections, floats and labels
normalize all visual records and detect reference ambiguity
link eligible source discussion; apply appendix scope
compute pair scores and initialize a local random generator

while accepted_count < requested_count and attempts < limit:
    build untried singleton/pair choices under accepted-use caps
    stop if no enabled choice remains
    choose size by target deficit
    choose section, anchor, and optional partner
    mark unordered choice attempted
    reject a low-affinity pair if no validator can assess it
    construct complete-paragraph context under both budgets
    reject if required context cannot be supplied
    if validator exists:
        validate; optionally add eligible source paragraphs once
        reject unless the final verdict accepts
    compute final content-sensitive bundle ID
    append bundle and update accepted-use counters

return bundles, optionally with diagnostics and shortfall
```

## 13. Worked example

This example is illustrative; it is not a measured run. A paper has an accuracy table and a latency table. Their captions identify the tested methods without stating the numerical results. One body paragraph references both tables and explains that they use the same evaluation protocol.

The reference resolver associates that paragraph with both visuals. Their pair receives three affinity points for a common referencing paragraph, with possible additional points for caption references, term overlap, or a shared subsection. If the pair is drawn, the common paragraph is the first context candidate. Setup context can be added if it fits.

Suppose a long mandatory discussion paragraph exceeds the remaining text budget. The sampler rejects that pair as `discussion_exceeds_budget`; it does not shorten the paragraph into a potentially unqualified statement. A later candidate can still succeed. Conversely, if both captions and necessary discussion fit, the pair is accepted as a candidate context. Reading the actual accuracy or latency values remains the inventory extractor's job.

## 14. Cost, reproducibility, and limitations

Pair construction explicitly considers all unordered visual pairs, so its pair count is quadratic in the number of eligible visuals. Linking references and repeatedly scoring candidate context can add substantial source-text work. The implementation precomputes pairs rather than promising linear memory. Exact runtime depends on caption matching, paragraph count, and token-counter or validator cost.

A non-`None` seed uses a local `random.Random` instance and leaves global RNG state unchanged. Repeatability requires the same source, resolved paths, metadata, settings, Python behavior, and deterministic callbacks. A fixed seed cannot make a stochastic external validator deterministic.

The parser does not expand custom TeX macros, execute TeX, guarantee image readability, infer arbitrary semantic dependencies, or establish scientific compatibility. Raw table LaTeX is intentionally absent from prose context. These limits explain why downstream extraction and claim validation remain necessary.

## 15. Implementation map

| Procedure | Source symbols and lines |
|---|---|
| Mask and simplify source | `_mask`, `_strip_comments`, `_environment_spans`, `_inactive_spans`, `_render_text`, lines 131–259. |
| Index source and sections | `_source_index`, lines 318–413. |
| Normalize visual metadata | `_match_float`, `_normalize_visuals`, lines 416–509. |
| Ground discussion and pair affinity | `_link_evidence`, `_discussion_score`, `_pair_scores`, lines 512–617. |
| Build and repair contexts | `_build_context`, `_validate_bundle`, lines 645–816. |
| Sample, account, and return | `sample_evidence_bundles`, lines 819–1067. |

The parameter reference and exact source fingerprint below are generated from the documented source snapshot.

## 16. Complete API reference

The signature and declared defaults below were extracted from the documented Python source. A `None` default may resolve to a different effective value as described in the algorithm and parameter table. Keyword-only parameters follow `*`.

```python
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
    ...
```

Types and constants in the signature belong to the source module. The body is omitted here because the preceding sections explain its procedure.

| Parameter | Declared default | Algorithmic effect |
|---|---|---|
| `structural_index` | `required` | Flattened-paper metadata; output_file is required and section ranges are used or rebuilt. |
| `figures_tables` | `required` | Sequence of extracted visual metadata records; texts are retrieval hints, not authoritative body evidence. |
| `n_bundles` | `8` | Desired accepted bundle count; a nonnegative integer and a soft target when the search cannot fill it. |
| `seed` | `42` | Seed for a local random.Random instance; an integer/string or None. |
| `pair_fraction` | `0.5` | Desired pair proportion. Exactly 0 or 1 restricts enabled sizes; intermediate values use soft quotas. |
| `exploration_probability` | `0.2` | Probability of uniform partner selection rather than affinity-weighted selection. |
| `max_visual_uses` | `3` | Hard reuse cap per visual across accepted bundles, counting each pair member. |
| `include_appendix` | `True` | Include appendix visuals and paragraphs while still detecting ambiguous labels before scope filtering. |
| `max_text_tokens` | `2000` | Budget for rendered captions, identifiers, headings, and paragraphs; excludes images. |
| `max_paragraphs` | `8` | Hard maximum count of complete paragraphs in a candidate or repaired context. |
| `max_attempts` | `None` | Attempt cap; None resolves to max(40, 20 times n_bundles). Rejected combinations consume attempts. |
| `min_pair_score` | `0.15` | Minimum heuristic pair affinity without a validator; a callback can assess low-scoring pairs. |
| `require_body_text` | `True` | Require source discussion for each visual. False permits missing discussion, not dropping available required text to evade budget. |
| `balance_modalities` | `True` | Apply inverse accepted-use weighting to figure/table anchors and pair modality combinations. |
| `check_image_paths` | `False` | Check image-file existence during normalization; does not decode or inspect image contents. |
| `token_counter` | `None` | Optional callable returning a nonnegative integer count; None uses ceil(characters/4). |
| `bundle_validator` | `None` | Optional Boolean/mapping callback with one bounded request for existing source paragraphs. |
| `return_report` | `False` | Return (bundles, report) instead of only bundles; without the report, issues/shortfalls can emit a UserWarning. |

## 17. Source snapshot and documentation basis

- Source file: `evidence_bundle_sampler.py`.
- Module version: `1.0.0`.
- Entry point: `sample_evidence_bundles`, source lines 819–1067.
- Documentation date: 17 December 2026.
- Source size: 52964 bytes; 1067 lines.

SHA-256 of the exact documented source bytes:

```text
1285f6a2b7295f1269814c24ded947935ffa1f5b7f0b0871240319d57c7c6b35
```

This document describes the saved implementation and labels its examples as illustrative. Source inspection and document validation do not establish live model acceptance rates, human annotation accuracy, or a new benchmark result. Historical notes in module docstrings are superseded by the active default paths and signatures described here.
