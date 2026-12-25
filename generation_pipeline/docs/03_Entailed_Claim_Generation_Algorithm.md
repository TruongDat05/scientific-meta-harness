# SySClaim — Entailed claims: algorithm and implementation

Technical release documentation for `generate_entailed_claims()` in `entailed_claim_generator.py`, version **2.1.0+sysclaim.1** (upstream 2.1.0 with the validation corrections described below).

## 1. Objective and operating principle

The function constructs scientific claims from an evidence bundle and its factual inventory. Its default procedure selects a small evidence set, validates an explicit reasoning plan, produces a self-contained sentence, verifies that sentence against original evidence, and removes evidence to check whether the visual and selected substantive sources are necessary.

This separation matters because a fluent sentence is easy to generate from plausible inventory statements. It is harder to establish that the original images support that sentence, that it actually requires its declared reasoning type, and that the selected evidence is not redundant. Those questions are addressed by distinct gates rather than by asking one model response to generate and certify a claim together.

Version 2.1 defaults to **evidence-first candidate selection**. Python enumerates and ranks minimal candidate combinations. Straightforward arithmetic and numeric selectors can be planned locally. Ambiguous combinations are shortlisted using original evidence and an image-capable model. A separate final request evaluates the finished claim. The older text-planning path remains selectable as `candidate_selection='legacy'`.

## 2. Inputs, clients, and return contract

The required inputs are `bundle`, `inventory`, and `planner_client`. The bundle provides visual paths, captions, paragraphs, and source IDs. The inventory provides source-located visual facts, quote-checked text facts, significance scores, readback status, and alignment/conflict records. A nonempty inventory bundle ID must agree with the bundle ID.

The text planner and writer must be `VLLMChatClient` instances. `verbalizer_client` defaults to `planner_client`; `verifier_client` defaults to the verbalizer. With default verification enabled, the verifier must support images. In the evidence-first path it also handles separate candidate-shortlisting and bounded evidence-recovery requests. These roles can use the same model, but their requests have different information boundaries.

The return value is a result mapping containing accepted `claims`, explicit `shortfalls`, rejected-candidate records, evidence eligibility information, discovery/selection diagnostics, configuration, and request usage. The default target is one accepted claim for each of `direct`, `parallel`, `sequential`, and `analytical`, not a guarantee that all four exist.

## 3. Algorithm overview

```mermaid
flowchart TD
    A["Bundle and factual inventory"] --> B["Filter facts and build search graph"]
    B --> C["Select a minimal candidate plan"]
    C --> D{"Plan and source checks pass?"}
    D -->|No| J["Record rejection and update feedback"]
    D -->|Yes| E["Draft or verbalize the claim"]
    E --> F{"Wording contract passes?"}
    F -->|No| J
    F -->|Yes| G["Verify against original evidence"]
    G --> H{"Full verdict and removal checks pass?"}
    H -->|Yes| I["Accept claim with its plan"]
    H -->|No| J
    J --> K{"Another supported candidate or recovery allowed?"}
    K -->|Yes| C
    K -->|No| L["Return accepted claims and shortfalls"]
    I --> M{"Requested type quotas filled?"}
    M -->|No| C
    M -->|Yes| L
```

The generator is lazy: it completes wording and verification for one plan before asking for the next. Reaching a quota stops consumption of that type's plan iterator, preventing an unnecessary model call for a plan that will not be used.

## 4. Construct an eligible fact catalogue

### 4.1 Resolve sources and copy facts

`prepare_claim_evidence()` builds separate catalogues for visual sources and text sources. Captions remain distinct from their images. Facts are copied from the four supported inventory groups and assigned a modality. Every fact needs a unique ID across those groups.

The routine does not initially read image bytes or call a model. It validates references against the bundle and prepares a private catalogue, leaving the original inventory unchanged. Invented or unresolved fact IDs cannot enter a valid plan.

### 4.2 Apply eligibility rules

A primary fact needs a nonempty statement, a valid usefulness score at or above `min_significance_score` (default 3), and an original source. Any fact participating in an inventory conflict is excluded.

For visual facts, the default requires clear readings. Approximate readings are disabled unless explicitly allowed. A fact marked `disagreed_with_second_read` is excluded. An exact displayed numeric value requires `matched_second_read` when `require_second_read=True`. This is a conditional numeric rule: the routine does not claim that every qualitative fact has received a second independent reading.

For text facts, the verification marker must be `quote_checked_against_source` and the quote must again match the original source after whitespace normalization. This recheck prevents a stale inventory quote from surviving after a source-text change.

With `include_supporting_facts=True`, a fact rejected only for a lower valid significance score may be retained as `supporting_only`. It must still pass all remaining eligibility checks. A missing score is not enough to qualify. Supporting facts can supply a baseline, definition, or bridge in a compound plan, but each plan needs at least one primary fact. Direct plans use primary facts only.

### 4.3 Recover a missing numeric field conservatively

When enabled, `_recover_numeric_field()` can populate an absent numeric value from a complete verified raw literal. For visual facts this requires a clear exact displayed value with matched second read; for text facts it requires a quote-checked source and a literal present in that quote. Units must be compatible. It does not parse intervals, derive arithmetic, repair a disagreement, or change the user's inventory.

The recovered field receives provenance and is reported only if the fact survives eligibility. This is local representation repair, distinct from the optional later model-assisted discovery of additional evidence.

## 5. Build a graph for search, not for proof

Eligible facts become graph nodes. Explicit non-conflict alignment links contribute edges with strength 1.0. Additional edges can express same source (0.35), same entity (0.85), same metric (0.8), compatible nonempty units (0.55), sufficient lexical overlap, or an explicit cross-source bridge key (0.9).

Lexical overlap qualifies when Jaccard overlap is at least 0.18 or at least three non-stopword terms are shared. Its strength is capped at 0.75. A pair can carry several relation labels; its strength is the maximum supported heuristic weight, not their sum.

Bridge search looks for grounded labels or phrases in facts containing cues such as definitions, mappings, variants, or selectors. It can retain short labels such as “AC” that ordinary word-overlap filtering would miss. Generic words such as “performance” are not accepted as adequate bridge keys alone.

Connectedness is a structural necessary condition for multi-fact plans. It does not prove entailment, comparability, or a real sequential dependency. A strong search edge must never be reported as an independently verified scientific relationship.

## 6. Reasoning-type contracts

| Type | Required structure | Excluded shortcuts |
|---|---|---|
| `direct` | Exactly one eligible visual fact; one reading step. | Text-only plans, multiple facts, arithmetic, or external rules. |
| `parallel` | At least two distinct sources supplying independent, complementary observations, followed by synthesis. | Restatements, unnecessary context, arithmetic, or a sequential dependency disguised as a conjunction. |
| `sequential` | At least two sources connected by an explicit intermediate dependency and an ordered chain of at least three steps. | A list of reads, shared topic alone, or naming the selected answer so that the upstream evidence becomes unnecessary. |
| `analytical` | Exactly one validated calculation or one explicitly supplied domain rule applied to declared premises. | Invented rules, unvalidated numeric results, or declaring both calculation and rule as the plan's analytical mechanism. |

Every plan needs at least one visual fact. Analytical reasoning need not span multiple sources: two exact operands within one table can support a real calculation. Source count and reasoning type are related constraints, not interchangeable definitions.

### 6.1 Direct plans

With `direct_plans_locally=True`, Python orders eligible primary visual facts and constructs singleton plans without a planner request. A direct claim can still need a writer request and original-evidence checks. Local planning does not mean local semantic verification.

Before wording, a source-contribution precheck rejects a fact whose entire selected visual observation is already stated in a surviving caption. The objective is a visual-dependent claim, not a statement whose truth can be copied from its caption.

### 6.2 Parallel plans and source contribution

Parallel plans support conjunction, contrast, consistent-pattern, or tradeoff synthesis. The code constructs independent read steps and a final combine/compare step. It rejects selected sources that merely restate observations available elsewhere.

Redundancy checks consider explicit same-observation alignments, identical scoped statements, matching entity/metric/value/unit tuples, and literal coverage by a surviving caption. These rules can detect clear redundancy, but they are conservative string/metadata checks. Model verification and source ablation remain necessary to assess semantic redundancy.

### 6.3 Sequential dependencies

A sequential dependency must partition all selected facts into nonempty disjoint upstream and downstream sets. It must cross substantive sources and declare a supported kind: selection, entity resolution, definition, condition, or relation. A concrete intermediate result and explanation of why it is needed are required.

Each later step must consume the immediately preceding step. Facts must belong to the plan, dependencies must name earlier steps, every selected fact must appear, and downstream evidence must be introduced after all upstream evidence. Each step records its output and later steps describe their use of the previous output. Domain-rule application belongs to analytical plans.

The local numeric-selector pattern reads two comparable values from one visual, selects the entity with the larger or smaller displayed value, and looks up that entity in another source. Candidate values must have equal metric, units, and scope, distinct entities, and no tie. The lookup must match the selected entity and scope in another source. Python recomputes the selected identity rather than trusting a model-supplied winner.

“Larger displayed value” is deliberately separate from “better method.” Inferring a metric's utility direction would require a justified scientific rule. The claim must preserve the selection criterion and keep the lookup dependent on it.

### 6.4 Analytical arithmetic and supplied rules

The calculation engine requires two distinct ordered fact IDs, parsed numeric values, matching normalized units, and compatible known metrics. It uses `Decimal` with precision 28. It never evaluates an arbitrary expression supplied by a model.

| Operation | Python calculation | Output unit |
|---|---|---|
| `difference` | `a - b` | Operand unit. |
| `absolute_difference` | `abs(a - b)` | Operand unit. |
| `ratio` | `a / b`, with nonzero `b` | Dimensionless. |
| `percent_change` | `(a - b) / abs(b) * 100`, with nonzero baseline `b` | `%`. |
| `percentage_point_difference` | `a - b`, with percentage-compatible operands | Percentage points. |

For a rule-based plan, the caller supplies a unique rule ID, statement, and provenance. Optional applicable metrics and required units constrain use. The model may select a declared rule; it may not invent one. Python can check IDs and declared applicability, while the semantic adequacy of the premises and rule application remains a verification task.

## 7. Default evidence-first candidate search

### 7.1 Enumerate minimal opportunities

`_candidate_opportunities()` constructs small candidate evidence sets. It searches compatible two-fact arithmetic, independent cross-source parallel observations, explicit three-fact numeric-selection chains, and grounded cross-source bridge candidates. It skips known restatements and rejects obvious source-coverage risks.

Candidates are ranked using source-redundancy risk, uncertainty language, statement complexity, verified numeric readings, and usefulness. A diversity procedure then discourages one source pair or repeated fact from occupying the entire shortlist. Priority values order proposals; they are not acceptance probabilities.

### 7.2 Use deterministic plans when the operation is concrete

Compatible arithmetic and explicit numeric-selector chains can proceed directly to plan validation. In the evidence-first implementation, a locally ready parallel combination also requires selected facts to have numeric values with matched second reads; qualitative conjunctions normally pass through original-evidence shortlisting instead of a blind textual join.

Every emitted plan still passes the same ordinary validation and source-contribution checks. Deterministic construction only saves a proposal call.

### 7.3 Ask the verifier client to shortlist ambiguous combinations

Remaining candidates are grouped into batches of up to six with at most two images. The union of facts must respect `max_planner_facts_per_call` and the serialized packet must fit `planner_input_char_budget`. Python reduces the batch rather than silently increasing these limits.

The shortlist request includes candidate IDs, compact fact information, original images/passages, allowed rules, and bounded rejection feedback. The response can select up to three candidate IDs. An unknown or duplicate ID is rejected. A nonlocal sequential choice must also name a supplied grounded bridge key, dependency kind, intermediate result, and necessity explanation. Python assembles the bookkeeping and steps, then validates the result.

The shortlist is a proposal stage. Its choices and judgments are not copied into the final claim verifier as evidence. Screened skeletons and completed batches are tracked so identical failed combinations are not repeatedly proposed.

### 7.4 Candidate and call limits

By default, a direct type receives a candidate allowance equal to its claim quota. Other types receive the quota plus three fallback candidates, capped at twenty. An explicit `candidate_plans_per_type` overrides that allowance for all types.

`max_planner_calls_per_type=2` caps logical shortlist/planner calls, including empty or invalid replies. `max_planning_windows_per_type=2` bounds shortlist batches or legacy windows per search pass. Recovery shares the per-type call and candidate limits. `max_llm_calls=40` caps actual requests across every stage, including retries.

## 8. Legacy text-planning path

With `candidate_selection='legacy'`, the generator uses connected fact windows and the text planner for more complex plans. Feasibility checks skip impossible pools before a request: for example, a compound type cannot be supported by a single available source when it requires two, and arithmetic cannot proceed without compatible operands or a supplied rule.

Windows obey fact-count and serialized-character limits. The planner is asked for one plan at a time. Empty replies, duplicate plans, or an invalid plan close the window by default. `planning_rounds >= 2` allows at most one targeted repair per window; larger values do not create unlimited retry rounds.

The implementation retains local direct and optional local compound construction in this path. Switching to legacy changes candidate proposal; it does not relax the wording or final evidence gates.

## 9. Bounded recovery of missing original evidence

If compound search remains unfilled, `evidence_expansion=True` permits up to two targeted passes by default, adding at most six facts in total to the private catalogue. A target is not repeatedly retried after failure. A parallel search can prioritize missing analytical operands when later requested types would benefit.

Each pass inspects at most two original images. Source ranking favors results tables for arithmetic and existing bridge opportunities for sequential reasoning. Text retrieval is capped at the smaller of 8000 characters or half the recovery input budget; original-source excerpts favor captions, definitions, mappings, and relevant terms.

New visual measurements require a valid original source, exact scalar, entity, metric, locator, significance, and scope. A separate second-read request receives locations without proposed numeric answers. Unlike the inventory extractor's initial image-only readback, this recovery request may include selected original captions as interpretation context. Acceptance of a new visual fact requires agreement on numeric value, unit, entity, metric, and conditions.

New text bridges must match exact supplied original quotes. The recovery code excludes known conflicted or disagreed observations, duplicates, and attempts to smuggle the same failed observation back under a new ID. New `EV`/`ET` facts keep discovery provenance and are included in plan snapshots so downstream refutation can resolve them even though the original inventory was not modified.

Recovery is bounded retrieval from the bundle. It cannot add an external paper, manufacture a missing measurement, or guarantee that a previously unsupported reasoning type becomes feasible.

## 10. Validate and canonicalize the evidence plan

`_validate_plan()` checks the requested type, synthesis vocabulary, fact count, unique eligible IDs, at least one visual premise, graph connectedness, calculation/rule validity, and type-specific constraints. It returns errors before dereferencing missing calculations or rules, so malformed planner output becomes an explicit rejection.

Python builds canonical read/synthesis/calculation steps for direct, parallel, and analytical plans. Sequential semantic fields must be supplied or grounded by a valid selector; bookkeeping alone cannot create a real dependency.

The canonical plan retains fact IDs, source IDs, selected graph edges, fact snapshots, dependency/selection information, calculation or rule, and a plan key. Visual snapshots include locators and conditions; text snapshots include exact quotes, scope, and an attribution flag for author interpretations. These records explain construction and support later replay. They are not fed to the final verifier as substitutes for originals.

## 11. Produce a sentence under a wording contract

The generator first tries a validated planner draft when enabled. For a calculated draft, a `{{DV1}}` placeholder must be present so Python can insert its own derived value. Next it can use a conservative local compound template. If neither produces acceptable wording, the writer sees the selected plan and facts, not the unused inventory or images.

All wording paths share local checks. The candidate must use exactly the selected fact IDs and derived-value IDs, contain 20–1000 characters, avoid internal evidence references, and be self-contained rather than saying “Table 2 shows.” Numbers must come from selected facts, allowed scope, or the deterministic derived value. Declaring the right IDs alone is insufficient.

Parallel wording requires separate source atoms: literal clauses anchored in the sentence and assigned to one substantive source each. Together they must cover every selected fact and source. Numeric atoms must retain the reading, entity, recognized metric/unit, and distinguishing experimental conditions. This prevents a writer from omitting one branch while retaining its ID in metadata.

A local selector must preserve its explicit two-entity population, metric, and larger/smaller criterion. Its actual semantic necessity is assessed later. Up to one targeted compound wording repair per type is allowed by default, either after local wording errors or after a claim is entailed but fails the reasoning-type test. A repair preserves the plan and must be verified afresh. Failed source necessity calls for a different evidence plan, not simply a relabeled sentence.

## 12. Build the final verification packet

For this generator, full verification uses the selected visual sources, their associated captions, and selected substantive text sources. Long text is reduced using excerpts centered on exact selected quotes, with declared per-source and total allocation settings. It does not automatically verify against every unselected paragraph or image in the bundle.

The packet contains the claim, declared reasoning type, original image manifest with locator hints, original text excerpts, and any supplied domain rule. It omits inventory statements and proposal verdicts. Locator hints and declared type remain construction context; “independent verification” here means a separate evidence assessment, not complete blinding to every annotation or use of a different model.

Captions intentionally survive removal of their images. A caption stating the whole result should therefore cause a visual-necessity failure. Text budget settings govern excerpt allocation, not model tokenizer counts. The implementation's per-source minimum allocation can also make the nominal total an allocation target rather than an unconditional hard aggregate cap for every unusual source layout; inspect the emitted packet strategy when changing limits or plan sizes.

## 13. Acceptance gates and evidence ablations

### 13.1 Full-evidence verdict

The verifier returns four constrained judgments. To proceed, `entailment`, `visual_needed`, and `reasoning_type_valid` must all be `yes`, while `conflict` must be `no`. A nonempty legacy `unsupported_fragments` diagnostic also rejects the claim, even when the four verdicts otherwise pass. Missing, invalid, uncertain, or unusable verdicts fail closed. Later ablations are skipped after a full-evidence failure.

### 13.2 Text-only check

All images are removed while selected original text and captions remain. The reduced request must report `insufficient`. A `sufficient` result reveals a text-only route; `uncertain` also fails to establish visual necessity. The algorithm never converts uncertainty into a successful removal check.

### 13.3 Remove each substantive source

With the default `run_source_ablations=True`, each declared substantive source is removed in turn. The full packet's excerpts and image bytes are fixed before removal; a reduced packet only deletes evidence and never reallocates the surviving text excerpts. Every reduced packet must be insufficient for the complete claim. The first failed or uncertain removal stops remaining checks and records which sources were not tested.

Image and caption are separate sources. Removing an image does not automatically remove its caption, which makes surviving caption shortcuts observable. Identical reduced packets can reuse an ablation result within that claim; the cache includes the claim, remaining evidence and image-byte hashes, and ignores only bookkeeping omission flags. It does not reuse semantic verdicts across different claims or runs.

### 13.4 Effects of configuration changes

If per-source ablations are disabled, a claim can pass the enabled full/text-only gates without demonstrated necessity of every selected source; the all-sources field remains unset. If `verify_claims=False`, outputs carry label `candidate_entailed` and `validation.passed=None`. They are not validated parents for the default refuted generator.

These switches change what was established. Release users should read the returned configuration and validation fields rather than treating every item in `claims` as having undergone identical checks.

## 14. Request control and malformed-output recovery

The module uses its own bounded request helper rather than relying on the inventory client's ordinary single-image JSON call. It supports multiple original images and records actual attempts globally.

Per-stage completion limits are capped by client limits. An incomplete truncated JSON response can trigger a larger completion allowance, up to twice the initial allowance and never beyond the client's limit. A context-limit error moves the allowance downward; a bounded search handles competing context and completion requirements. Successful larger allowances can be reused for comparable requests within the run.

For verifier/ablation requests, `verifier_json_mode='auto'` starts with schema-constrained output. Only an explicit unsupported-format error permits fallback to JSON-object mode and then prompt-only mode. Capability is cached by client configuration. Local schema validation remains active in every mode.

The parser can remove conventional fences, completed thinking prefixes, harmless wrappers, or trailing commas without inventing fields or choosing a favorable verdict. Duplicate JSON keys, multiple competing objects, non-finite numbers, incomplete output, and reasoning without a final verdict are not accepted. At most one formatting-correction reask is allowed when client retry settings permit it. Persistent output-protocol failure can stop the current type's search; authentication, transport, and configuration failures can raise.

Every actual request, including adaptive retries and formatting fallbacks, counts toward the global budget. On exhaustion, completed claims are returned with shortfalls. A candidate with incomplete validation is never accepted.

## 15. Result structure and interpretation

| Field | Interpretation |
|---|---|
| `claims` | Accepted records with sentence, label, type, plan, derived values, validation, and generation metadata. |
| `eligibility` | Eligible, primary/supporting, filtered, and recovered numeric fact information; graph edges. |
| `support_diagnostics` | Structural opportunities and missing operands/bridges; not estimated success probabilities. |
| `candidate_selection` | Evidence-shortlist pool sizes and screening outcomes. |
| `evidence_expansion` | Recovery targets, new facts, and rejected discoveries. |
| `shortfalls` | Unfilled claim counts by requested reasoning type. |
| `rejected_candidates` | Local, model-output, wording, verification, and budget failures. |
| `configuration` | Effective algorithms, limits, switches, and validation policy. |
| `calls_usage`, `call_summary` | Successful-call usage plus all-attempt counters, timing, retries, caches, and reported token coverage. |

Token accounting uses reported usage; missing counts remain unknown rather than being estimated from character length. Request wall time includes serialization, networking, and server work. It is not pure model inference time. Logging is silent by default; level 2 adds detailed operational diagnostics without requesting longer model answers.

## 16. Pseudocode

```text
validate configuration and resolve client roles
copy eligible facts; retain permitted supporting premises
build search graph and initialize global request tracker
for each requested reasoning type:
    lazily enumerate/select validated candidate plans
    optionally recover bounded missing original evidence
    for each valid plan within that type's allowance:
        try a checked planner draft, local wording, then writer
        reject wordings that violate the plan contract
        optionally repair a wording within the per-type allowance
        if verification is enabled:
            require all full-evidence judgments
            require text-only insufficiency
            require insufficiency after each enabled source removal
            reject at the first failed/uncertain gate
        else:
            mark candidate_entailed and validation not run
        append the accepted record with a copied evidence plan
        stop consuming plans when the type quota is met
stop safely if actual request budget is exhausted
return claims, shortfalls, rejections, provenance and request accounting
```

## 17. Worked examples

These examples describe intended reasoning, not measured acceptance. Assume original table T1 reports A accuracy 92% and B accuracy 88%; T2 reports A latency 12 ms and B latency 18 ms under explicitly compatible conditions. Captions identify columns without repeating those readings. Exact operands have survived the required readback checks or bounded evidence recovery.

| Type | Illustrative claim and plan |
|---|---|
| Direct | “Under protocol P, A achieves 92% test accuracy on D1.” One visual measurement from T1. |
| Parallel | “Under protocol P, A achieves 92% accuracy on D1 and has latency 12 ms.” Independent atoms from T1 and T2. |
| Sequential | “Among A and B on D1, the method with the higher test accuracy has latency 12 ms under protocol P.” Read A/B accuracy, select A, then read the selected row in T2. |
| Analytical | “On D1 under protocol P, A's test accuracy exceeds B's by 4 percentage points.” Read 92 and 88; Python computes the displayed-scale difference. |

If the sequential sentence instead simply states “A has latency 12 ms,” T1 becomes unnecessary. If the analytical sentence omits its computed gap and states two raw values, it may express parallel reading rather than analytical reasoning. If the paragraph already states all those numbers, text-only ablation can reject the apparently multimodal claim.

The table is not a promise that an inventory's top-K extraction will supply every cell, that all scopes are interchangeable, or that a verifier will classify an example as intended. Those assumptions must be checked against the actual bundle.

## 18. Computational behavior and limitations

Fact-graph construction and pair opportunity search inspect fact pairs. Numeric selectors can additionally inspect a lookup catalogue, producing cubic worst-case combinational work before bounded output limits. Lazy limits bound model requests and emitted candidate plans; they do not make all preprocessing linear.

Acceptance depends on original evidence readability, model judgment, prompt/template behavior, source completeness, and real reasoning opportunities. Eligibility and plan validity are necessary conditions. They do not prove scientific truth. Even a model-assessed source-removal test can be mistaken, and selected-source verification can miss an unselected conflicting passage. No live yield, calibration, or human-annotation accuracy is claimed by this documentation.

For reproducibility, preserve the source fingerprint, configuration, bundle/source hashes, model identifiers, server/template settings, and actual request accounting. A model name or zero temperature alone does not guarantee identical responses across server revisions.

## 19. Implementation map

| Procedure | Source symbols and lines |
|---|---|
| Eligibility and evidence graph | `prepare_claim_evidence`, with helpers, lines 1387–1767. |
| Arithmetic and plan validation | `_calculation`, `_canonical_steps`, `_validate_plan`, lines 1790–2124. |
| Dependency and source contribution | `_sequential_dependency_errors`, `_source_contribution_errors`, lines 2127–2234. |
| Candidate opportunities | `_candidate_opportunities`, lines 2386–2596. |
| Original-source recovery | `_expand_original_evidence`, lines 2618–2846. |
| Legacy/evidence-first search | `_iter_candidate_plans` through `_iter_search_plans`, lines 3140–3709. |
| Wording and contracts | `_verbalizations` through `_planner_draft_wordings`, lines 3774–4079. |
| Original-evidence packets and gates | `_evidence_packet`, `_verify_claim`, lines 4119–4339. |
| Orchestration and batch wrapper | `generate_entailed_claims`, `generate_many_claim_sets`, lines 4359–5076. |

The batch wrapper matches inventories to bundles by bundle ID and processes them in bundle order. It is not an asynchronous scheduler. The appendices below give exact parameters and the source fingerprint.

## 20. Complete API reference

The signature and declared defaults below were extracted from the documented Python source. A `None` default may resolve to a different effective value as described in the algorithm and parameter table. Keyword-only parameters follow `*`.

```python
def generate_entailed_claims(
    bundle: Mapping[str, Any],
    inventory: Mapping[str, Any],
    planner_client: VLLMChatClient,
    *,
    verbalizer_client: VLLMChatClient | None = None,
    verifier_client: VLLMChatClient | None = None,
    reasoning_types: Sequence[str] = REASONING_TYPES,
    candidate_plans_per_type: int | None = None,
    max_claims_per_type: int = 1,
    verbalizations_per_plan: int = 1,
    planning_rounds: int = 1,
    max_facts_per_plan: int = 4,
    max_planner_facts_per_call: int = 14,
    planner_input_char_budget: int = 18000,
    max_planning_windows_per_type: int = 2,
    max_verifier_chars_per_source: int = 4000,
    max_verifier_text_chars: int = 16000,
    planner_max_output_tokens: int = 2048,
    verbalizer_max_output_tokens: int = 768,
    verifier_max_output_tokens: int = 1024,
    ablation_max_output_tokens: int = 512,
    min_significance_score: int = 3,
    allow_approximate_visuals: bool = False,
    require_second_read: bool = True,
    domain_rules: Sequence[Mapping[str, Any]] | None = None,
    verify_claims: bool = True,
    run_source_ablations: bool = True,
    direct_plans_locally: bool = True,
    max_planner_calls_per_type: int | None = 2,
    max_llm_calls: int | None = 40,
    verbose: bool | int = False,
    verifier_json_mode: str = 'auto',
    verifier_enable_thinking: bool | None = None,
    local_compound_plans: bool = True,
    planner_enable_thinking: bool | None = None,
    verbalizer_enable_thinking: bool | None = None,
    recover_missing_numeric_values: bool = True,
    use_planner_drafts: bool = True,
    thinking_token_budgets: Mapping[str, int] | None = None,
    include_supporting_facts: bool = True,
    local_wordings: bool = True,
    max_wording_repairs_per_type: int = 1,
    evidence_expansion: bool = True,
    max_new_evidence_facts: int = 6,
    evidence_max_output_tokens: int = 2048,
    candidate_selection: str = 'evidence_first',
    candidate_selection_max_output_tokens: int = 1024,
    max_evidence_expansions: int = 2,
) -> dict:
    ...
```

Types and constants in the signature belong to the source module. The body is omitted here because the preceding sections explain its procedure.

| Parameter | Declared default | Algorithmic effect |
|---|---|---|
| `bundle` | `required` | Original evidence bundle with identified visuals, captions, and paragraphs. |
| `inventory` | `required` | Source-located factual inventory for the same bundle; copied for private processing. |
| `planner_client` | `required` | Required bundled planning client; also the default writer. Evidence-first selection can instead use the verifier for proposal calls. |
| `verbalizer_client` | `None` | Optional text writer; defaults to the planning client. |
| `verifier_client` | `None` | Original-evidence verification client; image capability is required by the documented default workflow. |
| `reasoning_types` | `('direct', 'parallel', 'sequential', 'analytical')` | Ordered requested types; duplicates are removed and all entries must belong to the four supported types. |
| `candidate_plans_per_type` | `None` | Valid-plan search allowance. None gives direct its quota and compound types the quota plus three, capped at twenty. |
| `max_claims_per_type` | `1` | Desired accepted-claim quota for each requested type. |
| `verbalizations_per_plan` | `1` | Number of wording alternatives requested per plan; some draft/local shortcuts require exactly one. |
| `planning_rounds` | `1` | Legacy repair control: values at least two allow at most one targeted repair per window. |
| `max_facts_per_plan` | `4` | Maximum selected premises in a plan; also constrains available compound opportunities. |
| `max_planner_facts_per_call` | `14` | Fact-count cap for a planning window or union of an evidence shortlist batch. |
| `planner_input_char_budget` | `18000` | Serialized-character bound for proposal packets; not a tokenizer-based context guarantee. |
| `max_planning_windows_per_type` | `2` | Maximum shortlist batches or legacy windows per search pass; shared call limits still apply. |
| `max_verifier_chars_per_source` | `4000` | Per-source original-text excerpt allocation for final evidence assessment. |
| `max_verifier_text_chars` | `16000` | Total text allocation setting, also used to bound recovery input; see the allocation caveat in Section 12. |
| `planner_max_output_tokens` | `2048` | Initial completion ceiling for legacy planning calls. |
| `verbalizer_max_output_tokens` | `768` | Initial completion ceiling for writing and wording repair. |
| `verifier_max_output_tokens` | `1024` | Initial per-call completion ceiling for full evidence assessment, further capped by the client. |
| `ablation_max_output_tokens` | `512` | Completion allowance for reduced-evidence checks; the refuter resolves None according to strategy and reasoning type. |
| `min_significance_score` | `3` | Primary-fact usefulness threshold, from 1 to 5. |
| `allow_approximate_visuals` | `False` | Permit approximate visual readings through eligibility; does not convert them to exact displayed scalars. |
| `require_second_read` | `True` | Require a matched independent reread for exact numeric visual facts. |
| `domain_rules` | `None` | Caller-supplied rules with IDs, statements, provenance, and optional applicability declarations. |
| `verify_claims` | `True` | Run original-evidence checks; False produces candidate_entailed with validation not run. |
| `run_source_ablations` | `True` | Require each substantive-source removal to be insufficient; False leaves source necessity unestablished. |
| `direct_plans_locally` | `True` | Construct direct singleton plans in Python instead of requesting them from the planner. |
| `max_planner_calls_per_type` | `2` | Cap on logical planning/shortlist calls including invalid and empty outputs; None removes that cap. |
| `max_llm_calls` | `40` | Cap on actual external requests across the invocation, including retry/fallback/review requests. Stage 6 permits None; Stage 8 requires a positive integer. |
| `verbose` | `False` | Progress output control. The detailed behavior and content exposure differ by module as explained in the main text. |
| `verifier_json_mode` | `'auto'` | auto, json_schema, json_object, or off; auto falls back only after an explicit unsupported-format error. |
| `verifier_enable_thinking` | `None` | Optional compatible-template thinking setting for evidence assessment; None leaves server behavior unchanged. |
| `local_compound_plans` | `True` | Enable concrete local arithmetic, selector, and eligible parallel plans before proposal calls. |
| `planner_enable_thinking` | `None` | Optional compatible-template thinking setting for legacy planning. |
| `verbalizer_enable_thinking` | `None` | Optional compatible-template thinking setting for writing and repair. |
| `recover_missing_numeric_values` | `True` | Hydrate missing numeric fields from verified complete raw literals without model calls. |
| `use_planner_drafts` | `True` | Try a locally checked sentence draft supplied with a proposal; calculated drafts must use the derived-value placeholder. |
| `thinking_token_budgets` | `None` | Optional mapping of supported roles/stages to server-specific thinking-token limits; does not itself establish template support. |
| `include_supporting_facts` | `True` | Retain otherwise valid lower-score premises only in plans containing a primary fact. |
| `local_wordings` | `True` | Try conservative local compound sentences before requesting the writer. |
| `max_wording_repairs_per_type` | `1` | Bounded rewrites for wording errors or unexpressed reasoning type; every rewrite is checked afresh. |
| `evidence_expansion` | `True` | Permit bounded original-source recovery when compound search remains unfilled. |
| `max_new_evidence_facts` | `6` | Total newly added evidence-fact allowance in evidence-first mode; original inventory remains unchanged. |
| `evidence_max_output_tokens` | `2048` | Completion ceiling for discovery and its independent second read. |
| `candidate_selection` | `'evidence_first'` | evidence_first (default original-evidence shortlist) or legacy (text planning windows). |
| `candidate_selection_max_output_tokens` | `1024` | Completion ceiling for one original-evidence shortlist response. |
| `max_evidence_expansions` | `2` | Maximum evidence-first recovery passes per bundle (0–3); legacy uses at most one. |

## 21. Source snapshot and documentation basis

- Source file: `entailed_claim_generator.py`.
- Module version: `2.1.0`.
- Entry point: `generate_entailed_claims`, source lines 4359–5051.
- Documentation date: 17 December 2026.
- Source size: 281899 bytes; 5076 lines.

SHA-256 of the exact documented source bytes:

```text
94d5f24974209ee13c740c8afd3a2bdb1cde417e821ed065d14d5c76aa489559
```

This document describes the saved implementation and labels its examples as illustrative. Source inspection and document validation do not establish live model acceptance rates, human annotation accuracy, or a new benchmark result. Historical notes in module docstrings are superseded by the active default paths and signatures described here.
