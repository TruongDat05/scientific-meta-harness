# SySClaim — Factual inventory: algorithm and implementation

Technical release documentation for `extract_factual_inventory()` in `factual_inventory_extractor.py`, version **1.6.0**.

## 1. Purpose and design

The function converts one candidate evidence bundle into a ranked inventory of source-located facts. It separates observations read from image pixels from statements quoted from captions and paragraphs, then proposes links between those two groups. The inventory gives claim generation a compact planning representation with stable local references and explicit reading-status information.

Its procedure is deliberately staged. Visual extraction uses the image without caption or paragraph evidence. Text extraction uses original captions and paragraphs without reading pixels. A second visual request rereads eligible printed numbers without seeing their proposed answers. Alignment happens after extraction, using the resulting records. These information boundaries reduce several opportunities for one stage to repeat another stage's unsupported guess.

An inventory is a construction aid. It is not a gold annotation and must not replace original evidence when assessing the eventual claim. A repeated model reading is a consistency check, not independent ground truth.

## 2. Input contract and model roles

`bundle` must contain a nonempty `bundle_id`, at least one visual in `visuals`, and a `paragraphs` list. Every visual needs a unique ID and an image path. Paragraph IDs and generated caption IDs must also be unique within the prepared source catalogue.

The required `client` is a `VLLMChatClient` used for text extraction and alignment. `vision_client`, when supplied, handles visual extraction and numeric readback. If omitted, `client` handles all stages and must have `supports_images=True`. Setting that flag is a configuration declaration; it cannot add vision capability to a text-only model.

The bundled client accepts an OpenAI-compatible chat-completions endpoint. A production client requires an endpoint, authorization token, and served model name, supplied directly or through its environment variables. A custom `requester` callback permits an offline or alternative transport while retaining the response contract. The extractor does not create or host model servers.

The selection defaults are **eight visual facts per image**, **twelve text facts across all captions and paragraphs**, and **sixteen alignment links**. These are upper bounds. A source with fewer suitable observations should produce fewer records.

## 3. Overall procedure

```mermaid
flowchart TD
    A["Validate bundle and client roles"] --> B["Load images and catalogue text sources"]
    B --> C["Extract ranked image-only observations"]
    C --> D["Normalize and locate visual facts"]
    D --> E["Extract source-quoted text facts"]
    E --> F{"Numeric readback enabled?"}
    F -->|Yes| G["Blindly reread eligible printed scalars"]
    F -->|No| H["Mark second reading skipped"]
    G --> I["Propose visual-text alignment links"]
    H --> I
    I --> J["Assemble inventory and runtime records"]
```

The implementation runs the extraction stages in order. It does not parallelize image requests or make a text request for every paragraph. All available text is considered together in one logical text-extraction request.

## 4. Prepare original evidence

`_prepare_bundle()` validates IDs, reads image bytes, and computes a SHA-256 for each image. The image reader recognizes PNG, JPEG, GIF, and WebP by their signatures and rejects images larger than 32 MiB for inline transmission. Signature recognition does not amount to a full image decode or establish scientific readability.

Each visual is represented internally by its ID, original path, bytes/MIME type, hash, source span, and printed label. The bytes are encoded as an `image_url` data part only when building a model request.

Nonempty captions become separate text sources with IDs of the form `visual_id + ':caption'`. Nonempty paragraphs retain their original IDs, source line ranges, and section paths. The text source catalogue distinguishes captions from paragraphs, so a later fact can be traced to its actual origin.

The preparation step reads the individual source records. It does not treat the bundle's concatenated `context_text` as an undifferentiated authority. This preserves source-level provenance for quote checking and later evidence removal.

## 5. Extract claim-worthy visual observations

### 5.1 Request boundary and selection objective

For each image, `_extract_visual()` sends the image with a small JSON payload containing its visual ID and requested top-K. Captions, body paragraphs, and proposed observations are absent from that first visual request.

The prompt asks for concise, scoped observations rather than an exhaustive transcription. Preferred candidates include comparisons, trends, extrema, ablation effects, limitations, and central measurements. It discourages headers, row names, layout facts, missing entries, and ordinary isolated values. Conditions, units, negation, and uncertainty must remain in the observation when necessary.

Each observation normally supplies `statement`, `kind`, `locator`, usefulness `score`, and `reading_status`. For one scalar, it may add a displayed `value.raw`, unit, precision, entity, metric, and conditions. A relation involving multiple measurements should keep those values in its statement instead of forcing them into a single scalar field.

The usefulness scale asks for central or useful findings with scores 3–5. The score is not a calibrated confidence. The extractor's local normalization recognizes valid scores from 1–5 and can retain older or incomplete score fields; the later claim generator applies its own explicit significance threshold. Thus the prompt's desired selection policy should not be mistaken for a deterministic local threshold guarantee.

### 5.2 Compact responses and backward compatibility

Version 1.6 requests a compact response: rank is implicit in array order, `score` is flat, and redundant structure/coverage explanations are omitted. `_expand_compact_facts()` restores compatible public fields locally. It does not invent a significance explanation or an unreported visual structure.

Older responses with explicit ranks, nested significance objects, or structure/coverage fields are still accepted. Empty compatibility fields mean “unreported,” rather than “the entire visual was inspected and found complete.”

### 5.3 Ordering, triviality filtering, deduplication, and capping

Model arrays are inspected through a bounded item reader. `_ranked_items()` first applies any high-precision triviality filter, then orders candidates. A valid explicit rank takes precedence. Without one, a higher valid score and then a claim-bearing fact kind provide fallback priorities; original model order breaks remaining ties.

Visual triviality filtering removes mechanically recognizable missing-cell statements and structural entries from tables, charts, and heatmaps. Diagram structure can still be factual. This narrow filter does not attempt to solve scientific usefulness through string rules.

Deduplication uses the normalized, case-folded statement. Surviving candidates are capped at K and their ranks are made contiguous. Subsequent schema or provenance checks can remove more candidates, so the final count can be below K. The code does not issue additional requests to refill those vacancies.

## 6. Normalize visual facts

`_visual_facts()` requires a nonempty statement, a specific image locator, and one of four kinds: `measurement`, `relation`, `structure`, or `qualitative`. Unknown kinds are omitted. Unknown reading statuses become `ambiguous` rather than being treated as clear.

Each retained record receives a local ID such as `VF0001`. The numbering spans the visual facts of that inventory; it is not a globally unique identifier across all bundles. Records retain their source ID, image path/hash, source span, locator, statement, optional entity/metric/conditions, significance, precision, uncertainty, and verification status.

Numeric normalization uses `Decimal`. The simple displayed-number parser accepts a single signed decimal or scientific-notation scalar, optionally ending with `%`. It does not interpret a range, a plus/minus interval, a plotted bar position, or arbitrary arithmetic. A percent literal is kept on its displayed scale: `72.4%` represents numeric `72.4`, rather than `0.724`.

If `numeric` is absent, it can be parsed from an unambiguous raw literal. If an explicitly displayed raw number and a separately supplied numeric field disagree, the fact becomes ambiguous and an issue is recorded. Unknown precision labels become `not_applicable`. This default does not certify numerical exactness.

All visual facts start as `needs_review`. Only the later eligible numeric-readback procedure can upgrade a record to `matched_second_read`. Non-numeric relations and qualitative observations can therefore remain `needs_review` even when their reading status is clear.

## 7. Extract and ground text facts

All nonempty caption and paragraph sources are sent together to `_text_facts()`. The prompt asks for the shortest contiguous exact quote that fully supports one useful fact, including antecedents, scope, and qualifiers. Compact responses reuse the quote as the statement instead of requesting a separate paraphrase.

Text facts are classified as:

| Kind | Intended meaning |
|---|---|
| `experimental_context` | A definition, protocol, condition, or other context needed to interpret observations. |
| `reported_finding` | A finding explicitly stated in the source text. |
| `author_interpretation` | An interpretation or inference attributed to the paper's authors. |

After ranking and deduplication, a text fact must name an existing source and an allowed kind. Its quote must occur as a contiguous substring of that source after whitespace normalization. This check is case-sensitive and does not accept paraphrases, ellipses, or a quote assembled from separate fragments. Invalid records are discarded with issues.

The resulting `TF0001`-style record retains the quote, statement, source type, location, optional scope and value, and significance. Its verification field becomes `quote_checked_against_source`. That label authenticates the quote's occurrence; it does not establish that an author interpretation is an objective observation. Legacy responses may contain a separate statement, and substring checking alone does not verify that statement's semantic equivalence to the quote.

An empty text catalogue skips this model stage. Otherwise the top-K applies across the combined source pool, so a highly informative caption can compete with a paragraph for the same text-fact budget.

## 8. Independent numeric image readback

### 8.1 Which records are checked

With `verify_visuals=True`, the extractor selects visual facts that are clear, have `exact_as_displayed` precision, and contain a parsed numeric value. It groups them by image. A single second-reading request per eligible image can contain several location probes.

Approximate chart readings, non-numeric observations, and ambiguous or unreadable facts do not receive this automatic numeric agreement check. An image with no eligible scalar produces no readback request.

### 8.2 Keep the proposed answer out of the request

Each probe contains the fact ID, locator, and kind. It omits the original statement, proposed value, caption, and paragraphs. The same original image is attached. If a target literal appears in a locator, a helper attempts to redact it and records that the locator was contaminated. Even if the reread later agrees, such a record remains `needs_review`.

This is an independent request, not necessarily a different model. Shared model biases can therefore persist across reads. The separation primarily prevents direct answer copying through the request payload.

### 8.3 Agreement decision

| Condition | Result |
|---|---|
| No corresponding clear reread, or no usable numeric value | `needs_review`. |
| Reread raw value conflicts with its own numeric representation | `needs_review`. |
| First and second numeric values differ | `disagreed_with_second_read`. |
| Both units exist but differ after stripping/case folding | `needs_review`. |
| Exactly one reading supplies a unit | `needs_review`. |
| Locator contained the target answer | `needs_review`. |
| Values agree, units agree in presence and text, and probe was uncontaminated | `matched_second_read`. |

Numeric equality uses `Decimal`, so values such as `72.40` and `72.4` compare equal while their original raw strings remain available. The unit comparison here is conservative text comparison; it does not perform general physical unit conversion.

When `verify_visuals=False`, visual facts are marked `second_read_skipped`. This option changes a real validation step, unlike verbosity, which affects diagnostics only.

## 9. Propose cross-source alignment

`_align()` receives normalized visual facts and quote-checked text facts. It does not attach images and does not resend every original paragraph. For text records it uses the supporting quote, adding a separate statement only when that statement differs from the quote.

The allowed relations are `defines_scope`, `reports_same_observation`, `interprets_observation`, and `conflicts_with_observation`. The prompt prioritizes essential scope and conflicts, permits grouped text IDs for one visual fact/relation, and rejects broad topical similarity as an adequate link.

Local checks ensure that the visual ID exists, every referenced text-fact ID exists, and the relation belongs to the allowed vocabulary. Each retained link is marked `model_proposed`; the code does not elevate its semantic correctness to a verified fact. Conflict links also appear in the inventory's `conflicts` list so that claim planning can exclude the affected premises.

Alignment is skipped if either side is empty. Reaching the alignment limit produces an issue because more links may have been omitted. The code considers only the first bounded segment of the returned link array; invalid items do not trigger an unbounded search for replacements.

## 10. Cache behavior and why it is safe to interpret narrowly

The image client's in-memory cache stores successful image-only extraction responses and successful numeric-readback responses. Extraction keys include the compact protocol version, client identity, visual ID, image hash, top-K, output limits, and thinking setting. Readback keys include their protocol version, client identity, image hash, probes, and relevant settings.

The client identity includes endpoint, model, sampling settings, and image capability. A cached response is deep-copied before normalization. The cache avoids repeated extraction when a visual is reused across bundles with compatible inputs. It does not cache an entire inventory or every text/alignment request.

The image hash prevents reuse after the bytes change under the same path. A cache hit means that an equivalent request was answered earlier by that client; it is not a fresh independent observation. Cache state is in-memory and disappears when the client is replaced unless the caller explicitly retains that object.

## 11. Model requests, output limits, and failure handling

The default output ceilings are 2048 tokens for visual extraction, 2048 for text extraction, 768 for readback, and 1024 for alignment. Each is further capped by `client.max_tokens`. A stage value of `None` uses the client's limit. These are completion ceilings, not desired answer lengths or input-context limits.

`enable_thinking=False` is sent through the compatible chat-template argument by default; `None` omits it. Server/template support determines its effect. This option does not guarantee that a gateway honors the request or that completion usage excludes internal reasoning.

The client's default `retries=2` permits up to three attempts for retryable failures. Delays follow `min(2**attempt, 4)` seconds. Certain request/configuration HTTP errors are non-retryable. A completion explicitly truncated at its output limit is also non-retryable at that unchanged budget: the caller must increase the relevant limit or reduce the requested content.

The inventory extractor has no single global request cap. With V visuals, R images containing eligible numeric probes, and nonempty text/alignment inputs, the normal logical-request count is `V + 1 + R + 1`, before caching and retries. For two images with numeric readback on both, that is six logical requests. Cache hits, empty stages, or failures change the count.

A request or required-schema failure can abort the function. The batch wrapper stops and re-raises on a failed bundle; it is not a best-effort distributed job runner. In contrast, individual malformed facts or links that the normalization code explicitly knows how to discard become issues and allow the run to continue.

## 12. Output structure and diagnostics

| Field | Content |
|---|---|
| `bundle_id`, `model`, `models` | Input identity and configured text/vision model roles. |
| `selection_policy` | Ranked top-K mode, limits, compact schema, and text selection statistics. |
| `visual_structure` | Per-image provenance, selection counts, and reported/unreported structure and coverage. |
| `visual_facts` | Image-located observations and reading statuses. |
| `experimental_context` | Text facts of that kind. |
| `text_reported_findings` | Source-quoted findings. |
| `author_interpretations` | Source-quoted author interpretations requiring attribution. |
| `alignment_links`, `conflicts` | Model-proposed links and the conflict subset. |
| `missing_context`, `issues` | Missing prerequisites, rejected record details, and limitations. |
| `derived_facts` | Empty in this implementation; arithmetic belongs to later claim planning. |
| `calls_usage` | Usage for successful JSON requests made during this inventory. |
| `runtime` | Timings, logical requests, actual attempts, retries, failures, cache hits, and logging errors. |

`verbose=True` prints live stage and attempt information. A `log_callback` redirects progress messages and enables them without verbose output. Callback failures disable logging and are recorded; they must not cause another model request or change extraction results. Runtime counters are collected even in silent mode.

When one client serves both roles, usage records are returned once with the shared role. With separate clients, their role-specific usage records are combined; this list should not be assumed to be a globally chronological trace.

## 13. Pseudocode

```text
validate parameters, client roles, and top-K aliases
catalogue original captions/paragraphs; load and hash images
for each visual:
    reuse cached extraction or request image-only observations
    restore compact fields; rank, filter, deduplicate and cap
normalize retained observations into source-located visual facts
request ranked text facts over the combined original text catalogue
discard facts lacking a valid source and exact supporting quote
if numeric verification is enabled:
    for each image with clear exact scalar facts:
        construct answer-free location probes
        reuse cached readback or reread the original image
        compare numeric values, unit presence/text, and contamination flags
else:
    mark visual second reads skipped
if visual and text facts both exist:
    request and validate bounded alignment links
assemble fact groups, conflicts, provenance, usage and runtime
return inventory
```

## 14. Worked example and downstream interpretation

This example is illustrative. A bundle contains an accuracy table for methods A and B and a paragraph describing the common evaluation split. The visual model may return a useful comparative observation, while the text model quotes the split definition and labels it `experimental_context`. Alignment can propose that the quote defines the observation's scope.

If the model also selects A's printed `92.0%` measurement as a useful scalar, the record can retain entity A, metric accuracy, its row/column locator, and exact displayed precision. The independent request gets that row/column location without `92.0`. Agreement on `92.0` and `%` yields `matched_second_read`; a reread of `90.0` yields `disagreed_with_second_read`.

The comparative observation need not contain a scalar value object, and the top-K rubric may prefer it over separate ordinary cells. Consequently, a good inventory for direct claims may still lack the operands needed for arithmetic. The entailed generator can diagnose this and optionally recover additional original-source operands. The extractor itself does not derive the accuracy gap or promise a particular reasoning-type yield.

## 15. Companion functions and implementation map

`extract_many_inventories()` processes bundles sequentially, reusing supplied clients and their caches while preserving per-bundle counters. `visualize_factual_inventory()` creates optional per-fact image cards using Pillow; it does not participate in extraction or validation. Pillow is unnecessary for the core extraction procedure.

| Procedure | Source symbols and lines |
|---|---|
| Client transport, retries, and usage | `VLLMChatClient`, lines 428–662. |
| Compact expansion and selection | `_expand_compact_facts`, `_ranked_items`, lines 695–775. |
| Source preparation | `_prepare_bundle`, lines 816–866. |
| Visual extraction and normalization | `_extract_visual`, `_visual_facts`, lines 869–992. |
| Text grounding | `_text_facts`, lines 995–1065. |
| Numeric consistency checking | `_verify_visuals`, lines 1068–1152. |
| Alignment | `_align`, lines 1155–1211. |
| Main orchestration and batch wrapper | `extract_factual_inventory`, `extract_many_inventories`, lines 1214–1425. |

The parameter reference and source fingerprint below identify the exact documented snapshot.

## 16. Complete API reference

The signature and declared defaults below were extracted from the documented Python source. A `None` default may resolve to a different effective value as described in the algorithm and parameter table. Keyword-only parameters follow `*`.

```python
def extract_factual_inventory(
    bundle: Mapping[str, Any],
    client: VLLMChatClient,
    *,
    vision_client: VLLMChatClient | None = None,
    verify_visuals: bool = True,
    top_k_visual_facts: int = _DEFAULT_TOP_K_VISUAL_FACTS,
    top_k_text_facts: int = _DEFAULT_TOP_K_TEXT_FACTS,
    max_alignment_links: int = 16,
    max_visual_facts: int | None = None,
    max_text_facts: int | None = None,
    verbose: bool = False,
    log_callback: Callable[[str], None] | None = None,
    visual_max_output_tokens: int | None = 2048,
    text_max_output_tokens: int | None = 2048,
    readback_max_output_tokens: int | None = 768,
    alignment_max_output_tokens: int | None = 1024,
    enable_thinking: bool | None = False,
) -> dict:
    ...
```

Types and constants in the signature belong to the source module. The body is omitted here because the preceding sections explain its procedure.

| Parameter | Declared default | Algorithmic effect |
|---|---|---|
| `bundle` | `required` | Original evidence bundle with identified visuals, captions, and paragraphs. |
| `client` | `required` | Bundled client for text extraction and alignment; also vision when no separate vision client is supplied. |
| `vision_client` | `None` | Optional image-capable client for extraction and numeric rereading. |
| `verify_visuals` | `True` | Run independent checks for eligible clear exact numeric facts; False marks second readings skipped. |
| `top_k_visual_facts` | `8` | Hard upper bound for selected observations per image before later fact-validation omissions. |
| `top_k_text_facts` | `12` | Hard upper bound over all caption/paragraph text facts together. |
| `max_alignment_links` | `16` | Maximum bounded segment of model alignment proposals considered; invalid entries are discarded. |
| `max_visual_facts` | `None` | Deprecated alias for top_k_visual_facts; conflicting explicitly changed settings are rejected. |
| `max_text_facts` | `None` | Deprecated alias for top_k_text_facts; conflicting explicitly changed settings are rejected. |
| `verbose` | `False` | Progress output control. The detailed behavior and content exposure differ by module as explained in the main text. |
| `log_callback` | `None` | Optional progress-message sink; enables reporting and isolates callback failures from model execution. |
| `visual_max_output_tokens` | `2048` | Visual-extraction completion ceiling; None uses the client ceiling. |
| `text_max_output_tokens` | `2048` | Combined-text extraction completion ceiling; None uses the client ceiling. |
| `readback_max_output_tokens` | `768` | Numeric second-reading completion ceiling; None uses the client ceiling. |
| `alignment_max_output_tokens` | `1024` | Cross-source alignment completion ceiling; None uses the client ceiling. |
| `enable_thinking` | `False` | Compatible vLLM chat-template thinking request for extraction stages; None omits the switch. |

## 17. Source snapshot and documentation basis

- Source file: `factual_inventory_extractor.py`.
- Module version: `1.6.0`.
- Entry point: `extract_factual_inventory`, source lines 1214–1378.
- Documentation date: 17 December 2026.
- Source size: 87624 bytes; 1733 lines.

SHA-256 of the exact documented source bytes:

```text
3f36ecf4e3228054c714f925403864ceff0a745b1c14ad010ee8c92cdab82137
```

This document describes the saved implementation and labels its examples as illustrative. Source inspection and document validation do not establish live model acceptance rates, human annotation accuracy, or a new benchmark result. Historical notes in module docstrings are superseded by the active default paths and signatures described here.
