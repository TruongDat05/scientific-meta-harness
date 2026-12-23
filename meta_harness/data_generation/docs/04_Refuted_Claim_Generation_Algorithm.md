# SySClaim — Refuted counterparts: algorithm and implementation

Technical release documentation for `generate_refuted_claims()` in `refuted_claim_generator.py`, version **4.4.0**.

## 1. Objective and default algorithm

The function takes one validated entailed claim, its evidence bundle, and its factual inventory, and attempts to construct a contradicted counterpart that retains the parent's reasoning type. The default `compound_strategy='parent_replay'` recovers the parent's evidence plan, preserves its premises and dependency structure, changes one controlled factual field or conclusion, and independently checks the resulting assertion against original evidence.

The parent is a construction guide. Its entailed label, inventory statements, and generation plan are not evidence in the final negative verifier request. A candidate is accepted only when original observations explicitly contradict it, its actual refutation uses the intended reasoning type, and the enabled evidence-removal checks establish visual/source necessity.

The output may contain fewer counterparts than requested, including none. A validated positive claim does not imply that an equally well-grounded negative claim with the same reasoning structure can be made. In particular, a two-source positive conjunction can often be refuted by one false clause, which would reduce the negative example to direct reasoning.

## 2. Input contract and retained provenance

`bundle`, `inventory`, and `claim` must be mappings with matching nonempty bundle IDs. The claim must have a claim ID, a supported reasoning type, a nonempty sentence of at most 6000 characters, label `entailed`, and `validation.passed=True`. A `candidate_entailed` output from a disabled verification run is ineligible.

The input evidence plan must identify selected fact IDs and resolve them to original sources. If its full-evidence validation fields are present, they must contain successful expected judgments. The code checks the plan's structure, references, visual participation, and sequential dependency roles before generation.

Facts are copied from the inventory and merged with plan snapshots. Snapshot-only facts are permitted when they resolve to original bundle sources. This supports facts privately recovered by the entailed generator. Conflicting source identity, statement/entity/metric, numeric values, or units between an existing record and its snapshot cause an input error rather than silent replacement.

Selected facts with explicit reading failures, or facts involved in known inventory conflicts, are rejected. The preparation routine trusts the supplied validated-parent contract after these checks; it does not rerun every Stage-6 eligibility rule or independently revalidate every raw premise at this point. The later positive reconstruction and negative verification provide fresh evidence assessments.

## 3. Clients and original-evidence preparation

`verifier_client` is required and must support original images. `editor_client` defaults to that verifier. Unlike the inventory/entailed interfaces, the refuter accepts a transport-compatible object rather than requiring the exact bundled client class. The request dispatcher can use a `requester`, `_http`, `request`, or callable transport.

All bundle visuals are loaded through their path, an optional `image_root`, or `image_resolver`. A resolver may return a local path or `(bytes, MIME)`. PNG, JPEG, GIF, and WebP signatures are recognized, and an explicitly declared MIME type must match. This is format recognition rather than a full scientific readability assessment. No image is automatically downloaded.

Expected image hashes are collected from inventory visual structure and visual facts. Where valid hashes exist, the loaded bytes must agree with them; conflicting expected hashes also fail. A local file replacement under an old path therefore cannot silently pass as the image used for the inventory.

The refuter's full evidence packet contains **all original visual, caption, and paragraph sources in the bundle**, rather than only the selected Stage-6 sources. Each has a source ID and compact request index. The total original text must fit `max_evidence_text_chars` (default 60000); the function fails evidence preparation instead of silently truncating it. These details differ from the entailed generator's selected-source excerpt packets.

## 4. Control flow

```mermaid
flowchart TD
    A["Validated parent and original sources"] --> B["Recover plan and controlled variants"]
    B --> C["Create paired wording"]
    C --> D{"Positive claim supported?"}
    D -->|No| H["Reject and record feedback"]
    D -->|Yes| E{"Negative contradiction and proof type pass?"}
    E -->|No| H
    E -->|Yes| F{"Removal checks all insufficient?"}
    F -->|No| H
    F -->|Yes| I["Accept with provenance"]
    H --> G{"Search limits permit another try?"}
    G -->|Yes| B
    G -->|No| J["Return claims and shortfall"]
    I --> J
```

The default target is one counterpart. For a larger configured target, accepted output returns to the bounded search until the target or another limit is reached. Recovery and review are bounded branches, not an unlimited “generate until successful” loop.

## 5. Recover the parent plan without changing it

`recover_parent_plan()` exposes a model-free view of the preparation and replay procedure. The recovered object includes the parent's fact/source IDs, copied facts, steps, dependency, selector, calculation or domain rule, graph edges, synthesis, reasoning bridge, and the original Stage-6 plan.

For sequential claims, the upstream and downstream sets must form a disjoint nonempty partition of the selected facts. Existing steps can help resolve missing dependency roles, but the process cannot invent a new source or attach an arbitrary dependency simply to obtain the requested label.

A counterfactual plan stores an `original` recovered parent and a `preserved` snapshot of fact/source IDs, steps, dependency, selection, calculation, and rule. `_validate_replay_plan()` checks these structures for exact preservation. The negative sentence may be a carefully reconstructed formulation of the parent evidence plan, rather than a literal one-token edit of the parent's original sentence. The controlled edit is defined between the paired reconstructed positive and negative sentences.

## 6. Type-specific counterfactual construction

### 6.1 Direct: substitute one factual field

A direct plan targets one factual reading, such as a printed scalar, explicit category, ordering, or qualitative property. The original value/property is retained as the correct slot value, and an incompatible alternative becomes the replacement.

Local field discovery uses explicit structured values and narrow patterns in selected fact statements. It does not turn an approximate plotted reading into an exact printed number. Synthetic categorical or qualitative replacements can be proposed, but they remain generation candidates until originals establish explicit contradiction. Mere absence of a proposed category is insufficient.

### 6.2 Sequential: preserve the selector and change the downstream field

The upstream evidence must still determine which downstream observation the claim concerns. The default edit therefore targets downstream fact IDs while preserving the dependency, intermediate result, and steps. Where a sequential parent contains a declared calculation, a derived-result variant can instead retain that calculation and change only its conclusion.

The constructor tries to keep the selected referent implicit. For example, “the method with the higher test accuracy” can require an accuracy table before a latency table is consulted. “A has latency 18 ms” discloses the lookup identity and may make the accuracy table irrelevant.

The implementation distinguishes an explicit candidate population from an exposed answer. Mentioning A and B inside “Among A and B, the method with…” does not automatically name which one the selector resolves to. Definition and interpretation dependencies are also handled separately: a named case can still require an essential legend or term mapping.

### 6.3 Prefer observed peer values to arbitrary wrong numbers

For a downstream measurement, `_downstream_peers()` searches readable, non-conflicted facts from the same source with the same metric and normalized unit. Known conditions must match, except for an identity condition legitimately resolved by the selector. Peers must identify a distinct compatible case.

A value true of a different row is a useful distractor because the downstream table alone may not refute the assertion until the upstream selector identifies the intended row. In contrast, an impossible value outside every row can make the selector unnecessary. This is a construction preference, not a guarantee: each reduced-evidence request still judges the actual assertion.

Sparse inventories can recover peer cells from the same original source when a locator, field, and compatible scope bind them. Free invented peer IDs or a nearby value of a different parameter cannot authorize a substitution. Replacement provenance records whether the proposal came from an inventory peer, an original-source peer reading, a snapshot hint, or a synthetic alternative.

### 6.4 Analytical: keep operands and mechanism, change the result

For a calculation, the refuter retains the ordered operand IDs and operation. `_recalculate()` recomputes their value with `Decimal` precision 40 and compares it with the stored result using a small tolerance. Explicit approximate wording and a coherently rounded stored display can permit a display-rounding tolerance. A contradictory stored result is not silently accepted.

The arithmetic vocabulary covers difference, absolute difference, ratio, percent change, percentage-point difference, sum, mean, and range, with normalized aliases. The Stage-6 default generator produces the first five operations; the refuter's broader vocabulary supports compatible supplied parents. No arbitrary Python expression is executed.

For a rule-based parent, the supplied rule and all premises remain in the plan; only the conclusion changes. The final original-evidence packet does not separately attach the caller's custom domain-rule object. The verifier's protocol requires an explicit evidence-supplied rule, so successful replay of a custom rule cannot be assumed unless the necessary rule is available in the original evidence. Plan preservation alone does not supply it to the final verifier.

Analytical wording should require the computation. If the sentence itself gives both operands, or another original source directly reports the final result, a simpler contradiction can defeat the intended analytical classification. The actual verifier and source checks decide whether such a shortcut exists.

### 6.5 Parallel: change a joint predicate, not an individual false conjunct

For a strict parallel negative, all original independent branches remain factual inputs. The controlled edit changes a meaningful relationship between their observations. Examples include whether winner identities match, directions agree, sets overlap, or compatible cross-source values have a particular ordering.

Why this is necessary: “A has 99% accuracy and latency 12 ms” can be refuted by the accuracy table alone if it shows 92%. Mentioning a second clause does not make its source necessary. The implementation therefore does not solve parallel generation by simply changing a value in one branch.

Likewise, the default replay path rejects “either/or,” “neither,” the OR symbol, and semicolon-separated parallel assertions. Although disjunction has valid logical semantics and older protocols discuss it, it is not the default construction style in version 4.4. The negative should be a natural joint assertion rather than a contrived alternative list.

The supported recovered relationship families are:

| Family | Construction and local relation calculation |
|---|---|
| `ordering` or `direction` | Normalize explicitly oriented branch directions, then compare whether they match. Canonical pair order prevents “A above B” and “B below A” being treated as different. |
| `identity` | Compare independently established selected identities. Different metrics can identify comparable winners without comparing their numerical magnitudes. |
| `set_identity` | Compare complete nonempty member sets for equality. |
| `shared_member` | Test whether all branch sets have a common intersection. |
| `scalar_order` | Compare two compatible-unit scalars as higher, lower, or equal. |

Local construction uses narrow patterns grounded in snapshots; model-assisted slot recovery can supply located branch readings. All branches must cover the original parent facts and sources exactly, with no repeated source masquerading as independent branches. Cross-metric identity or ordinal comparisons are distinct from invalid comparisons such as accuracy versus latency magnitudes.

## 7. Enumerate, diversify, and score variants

`build_counterfactual_plans()` exposes local variant enumeration without a model call or sentence editing. An empty result means that local patterns found no usable slot, not that a refutation is logically impossible.

For direct/sequential parents, local candidates can use exact values, short categorical values, recognized qualitative pairs, reported parameter fields, or narrow definition/owner-bound cell patterns. The implementation deliberately contains a bounded set of such patterns; it is not a general semantic parser.

When no observed numeric alternative is available, `_field_alternatives()` proposes bounded synthetic perturbations. It preserves supported scale/suffix forms such as millions, percent, or scientific notation, deduplicates numerically equivalent values, and returns at most three alternatives. For the synthetic numeric fallback, the change is at least two display quanta or approximately 20% of the displayed mantissa. Nonnegative and percent-range constraints are applied where appropriate.

Plan groups are interleaved before truncation so that many substitutions of one field do not immediately exclude other fields. Plans are then ordered by a priority score favoring observed alternatives and concrete joint/calculation constructions, with a penalty for less grounded synthetic sequential choices. The score is a proposal priority only, never a truth probability.

Each counterfactual records its target step, target fact IDs, operator, correct and replacement values, replacement source, synthetic flag, and optional field reading. Its plan ID is content-derived from the parent plan and controlled construction.

## 8. Targeted recovery of missing plan slots

With no usable pending variant, `parent_replay` can spend up to `max_editor_rounds` recovery rounds (default 2). These requests inspect already selected parent sources and their captions, compatible peer hints, atomic-field hints, and bounded generation feedback. They do not perform global discovery across unrelated inventory facts or new papers.

The recovery schema depends on reasoning type. Direct/sequential recovery supplies located fields and alternatives; sequential schemas restrict target fields to the downstream set. Analytical recovery supplies operand readings or rule conclusions. Parallel recovery supplies at most two joint relationship proposals with located independent branches and sentence fragments.

Recovered values cannot change known operands, units, parent IDs, or topology. Approximate premises cannot be upgraded to exact operands. A located original-source rereading can propose a correction to a sparse or misleading snapshot field, but it still needs the fresh positive reconstruction check; it does not overwrite the original input.

Recovered items are compiled separately so that one malformed slot does not automatically discard valid siblings. Operand readings are kept together because they form one ordered computation. Output shape, array limits, field types, locators, and family-specific constraints are checked before plans enter the queue.

Setting `max_editor_rounds=0` disables this recovery, but local replay plans can still be verbalized or rendered. Legacy editor/scaffold options do not activate global discovery in the default replay path.

## 9. Paired wording with one controlled conclusion slot

Up to three pending plans share a verbalization request. The packet provides the recovered parent premises once and compact counterfactual alternatives. The writer receives structured plans without images or unused inventory facts, so it cannot legitimately select new evidence or another dependency.

The compact response supplies a `prefix`, `suffix`, plan ID, and used fact IDs. Python inserts the correct value to create the positive reconstruction and inserts the replacement into the same frame to create the negative. A located valid frame can be rendered directly without a writer call. Small spacing repairs prevent independently generated fragments from merging words.

Older controlled templates or explicit paired-text responses are accepted only through compatibility checks. The default fragment procedure makes the intended factual difference mechanical; it does not make the frame's scientific content automatically correct.

The mutation gate verifies that both sentences are nonempty and at most 1200 characters, differ at the planned conclusion, use exactly the parent fact set, and do not leak internal IDs. Replacing the correct/replacement slots with a marker must yield at least one matching normalized frame. A simultaneous unit, condition, or extra factual edit therefore fails.

Further checks protect parent conditions that are explicitly present in the sentence, author attribution, uncontrolled parameter settings, sequential selector dependence, and genuine parallel joint predicates. Simple addition/removal of negation is forbidden. These are bounded syntactic/metadata safeguards; the positive and negative semantic verifiers remain essential.

## 10. Validate the positive reconstruction first

The refuter checks the supposed true paired sentence before spending negative-verification attempts. The request contains only that sentence and original bundle evidence, with no parent label, expected result, recovered reading, or generation plan.

Support requires an `entailed` verdict, a nonempty basis, valid source IDs, located supporting witnesses, and agreement between needed-source IDs and witness-source IDs. In the default replay path, witnesses must cover every parent substantive source. A writer cannot preserve a source in metadata while omitting its real contribution from the positive assertion.

If support is not established and consistency review is enabled, one fresh blind assessment is allowed. Identical positive reconstructions can reuse a cached result within the invocation. A failed reconstruction causes queued replacements sharing that same reconstruction to be removed, because a false or unlocated positive frame cannot be repaired merely by trying more negative numbers.

The positive sentence may reformulate a broad parent into an atomic, source-dependent assertion from the same plan. Its independent support is therefore a substantive gate, not a redundant recheck of the parent's stored label.

## 11. Independently establish contradiction and actual proof type

The negative verifier receives only the candidate and all original bundle sources. It is not given the intended type, parent sentence, inventory, expected label, generated plan, or previous verdict. Its prompt defines possible proof structures uniformly.

The compact protocol first requests located observations and a short evidence basis, then an evidence relation and proof form:

| Evidence relation | Public verdict |
|---|---|
| `contradicts_claim` | `refuted`. |
| `supports_claim` | `entailed`. |
| `missing_evidence` | `insufficient`. |
| `ambiguous_evidence` | `uncertain`. |

Proof forms map to direct observation, independent premises, dependent lookup, or calculation/rule. A non-refuted result should have a not-applicable proof classification. The decoder translates the constrained protocol to the public schema; it does not independently decide scientific truth.

`_full_gate()` requires explicit refutation, the same actual reasoning type under strict policy, nonempty valid needed-source IDs, located witnesses matching those IDs, a nonempty reasoning basis, and at least one visual contradiction source. Parallel requires at least two needed sources. Compound types must preserve every parent substantive source in the needed-source set.

Witness validation checks IDs and nonempty locator/observation strings. It is not a pixel-level proof checker that independently authenticates the model's prose witness. The original-evidence model assessment remains the semantic component of the gate.

If verdict/proof fields are inconsistent, or the actual refutation type differs and the configured reasoning review applies, the code can request one fresh blind review. The request still contains the claim and original evidence, not a desired verdict. The reviewed output must satisfy the same gate. Python does not simply relabel a direct contradiction as parallel or sequential.

## 12. Verify visual and source necessity

### 12.1 Text-only evidence

All images are removed while captions and paragraphs remain. The whole negative claim must become `insufficient`. A remaining contradiction means the negative does not require visual evidence. A supported or uncertain reduced assertion also fails the required insufficiency condition.

### 12.2 Each source removal

Under strict policy, the function removes every independently identified necessary source plus every parent substantive source, deduplicated. Each reduced packet must yield `insufficient`. It does not remove only the sources the negative verifier happened to list and allow a parent branch to disappear unnoticed.

Captions remain separate sources, so removing an image leaves its caption unless that caption itself is the source being removed. The test can expose a caption-only or alternative-source contradiction. Source removal stops on the first failed/uncertain result; later checks are not recorded as passed.

### 12.3 Bounded audit of doubtful reduced verdicts

For replayed parallel/sequential claims, compact ablations request a short basis and located witnesses. With `review_ablations=True`, a non-insufficient reduced verdict with a basis can receive one blind audit using exactly the same reduced evidence packet. The audit receives no full-evidence verdict, parent, target type, removed-source identity, or previous basis.

A reviewed judgment is used only if its schema and witness/basis relationships are valid. It must independently assess the remaining evidence; there is no instruction to return insufficiency. Initial and reviewed outcomes remain in validation metadata.

### 12.4 Cache scope

Reduced-packet cache keys include the claim, remaining original text, source indexing, and image-byte hashes. Only identical packets reuse a result. The cache is local to one invocation, and it does not recover removed observations from a full-evidence result. Counters distinguish reused checks from new model requests.

## 13. Feedback-driven bounded search

Rejected candidates generate structured feedback for construction: unsupported reconstruction, wrong type, visual shortcut, redundant parent source, invalid scope, malformed output, and other observed failures. That feedback is not sent as evidence to the independent negative verifier.

A structural shortcut can invalidate multiple variants of one construction. The code tracks a construction key that omits the substituted value and can discard queued variants that merely change the same failed field again. However, for sequential claims an observed peer value or finite categorical alternative can behave differently from an impossible synthetic number. Such viable siblings may be retained for their own independent checks.

The negative-candidate counter increments only when a candidate reaches negative verification. Proposals rejected locally or at positive reconstruction do not count as verified candidates, although their model requests still consume the global request budget. This explains why the number of request records can exceed `candidates_verified` by a substantial margin.

## 14. Request budgets, output protocols, and exceptions

The defaults target one claim, permit six candidates in a pool of six, and cap **all actual model requests at twenty**. The ordering constraint is `max_claims <= max_candidates <= candidate_pool_size <= 8`. If `max_candidates` is omitted it resolves to at most six, limited by pool size.

Default output limits are 768 tokens for negative/positive verification, 1536 for paired-plan verbalization, and 2048 for parent-slot recovery. The older mutation-editor limit is 768 and scaffold limit 1024. `ablation_max_output_tokens=None` resolves to 512 for replayed parallel/sequential checks and 128 for other verdict-only checks. All remain bounded by client limits.

`_Requests` dispatches through the transport directly rather than calling a client's retrying `json_call()`. There are no output retries by default. With `max_output_retries=1`, one controlled output retry is allowed; truncation can increase the allowance up to the client cap. A server explicitly rejecting the structured-output format can receive one counted prompt-only fallback when enabled. Local schema checking remains mandatory.

Thinking is disabled by default through configured template controls. Compatible stage-specific thinking budgets must leave reserved completion space for final JSON. The tracker records reasoning-token reports that appear despite a disabled setting; suppressing or hiding a reasoning transcript is not the same as preventing its generation.

Invalid public inputs/configuration raise `TypeError` or `ValueError`. Evidence loading and text-budget failures become explicit evidence-preparation rejection records. Request, output, and incomplete verification failures generally reject the affected construction/candidate and return a shortfall when no accepted result remains. Fatal client failures stop repeated use of that client. A partially checked negative is never accepted on budget exhaustion.

## 15. Results, status values, and diagnostics

| Field | Meaning |
|---|---|
| `claims` | Accepted refuted counterparts with stable content-derived IDs. |
| `parent_claim_id`, `reasoning_type` | The parent association and requested task type. |
| `shortfall`, `candidates_verified` | Missing output count and negative candidates actually checked. |
| `rejected` | Construction, positive-control, negative-verification, removal, request, or evidence failures. |
| `call_summary` | Actual requests, stages, retries, timing, reported token totals, cache hits, and budget status. |
| `generator_version` | Version of the documented implementation. |
| `generation_diagnostics` | Recovery counts, candidate construction counts, policy, stop reason, review activity, and rejection counts. |

Each accepted record retains its mutation, contradiction witnesses, independently needed-source IDs, complete validation, generation metadata, and—in replay mode—the controlled `counterfactual_plan` also exposed as `evidence_plan`. This is enough to inspect which parent structures were preserved and which conclusion changed.

`status='accepted'` means at least one claim was accepted; a nonzero shortfall can still remain when the requested target is larger. `status='shortfall'` means no counterpart was accepted without the special parallel-ineligibility diagnosis. `status='not_refutable_with_same_reasoning_type'` records the bounded parallel search's failure to obtain a meaningful joint predicate under that path. It is an operational diagnosis, not a mathematical impossibility proof.

Verbose level 1 reports stages and failures. Level 2 can include candidate sentences, reconstructed claims, final generation JSON snippets, and evidence bases; `trace_candidates=False` suppresses that text tracing. Image bytes and model reasoning transcripts are not intentionally logged. This is different from Stage 6's more content-sparing verbose behavior.

## 16. Optional older strategies and policy differences

`evidence_first`, `evidence_guided`, and `legacy` remain explicit alternatives. They use combinations of local edits, evidence-reading scaffolds, observed contrasts, selector bindings, parallel profiles, and constrained editing. Relevant editor/scaffold switches belong to those paths; the default replay path recovers slots in the existing parent plan.

An older parallel policy, `parallel_validation='parent_contradiction'`, can be selected only outside `parent_replay`. It separately checks contradiction with the parent, permits a different actual refutation type, and skips strict per-source necessity. The result records that relaxed policy and actual proof type. It must not be described or evaluated as equivalent to default same-type replay.

`allow_statement_negation=True` is rejected even though the compatibility parameter still exists. Default replay also requires `parallel_validation='strict'`. These constraints should appear in a release-facing parameter reference so users do not assume every accepted keyword is an enabled feature.

## 17. Pseudocode

```text
validate configuration and validated-parent contract
copy/resolve inventory and snapshot facts against original sources
load and hash-check all original images; enforce whole-text budget
recover the parent plan and enumerate local controlled variants
while accepted count < target and negative candidates < allowance:
    stop if actual request budget or verifier availability is exhausted
    if no pending sentence exists:
        recover missing slots within parent sources if permitted
        compile and validate variant plans
        render a known frame or verbalize up to three plans together
        require paired wording to differ only at the controlled conclusion
    verify the reconstructed positive sentence against original evidence
    if unsupported: reject its construction and related queued replacements
    otherwise independently verify the negative assertion
    require explicit contradiction, located witnesses, and strict matching type
    optionally run one neutral consistency/type review
    require insufficiency with all images removed
    require insufficiency after removing each necessary/parent source
    optionally audit doubtful reduced verdicts using only reduced evidence
    accept only after every required gate passes
    otherwise update construction feedback and prune genuine shortcut families
return accepted counterparts, shortfall, status, and complete diagnostics
```

## 18. Worked examples and failure analysis

These examples are illustrative. Assume T1 shows A accuracy 92% and B accuracy 88%, while T2 shows A latency 12 ms and B latency 18 ms under explicit compatible conditions. Captions do not state these numerical results.

| Type | Positive reconstruction | Controlled negative |
|---|---|---|
| Direct | “A achieves 92% accuracy on D1 under P.” | Substitute a distinct reported-accuracy value. T1 must explicitly establish the mismatch. |
| Sequential | “Among A and B on D1, the method with higher test accuracy has latency 12 ms under P.” | Replace 12 with peer value 18. T1 identifies A; T2 supplies A's 12 ms and B's 18 ms. Without T1, T2 can leave the selector unresolved. |
| Analytical | “Under P on D1, A's accuracy exceeds B's by 4 percentage points.” | Replace the derived 4 with 6 while retaining ordered operands 92 and 88 and the same difference operation. |
| Parallel | From two independent rankings: “The highest-accuracy method and the lowest-latency method have matching identities.” | Replace `matching` with `different` if the two independently identified methods are both A. Neither ranking alone resolves the joint identity claim. |

Changing the sequential value to 999 ms can fail: if the remaining latency table contradicts 999 for every possible selected row, the upstream selector is unnecessary. Naming A directly can fail for the same reason. An observed 18 ms distractor gives the dependency a better opportunity to remain necessary, without guaranteeing success.

For parallel generation, two unrelated central measurements may lack any defensible shared relation. The constructor should return a shortfall rather than invent a winner comparison, combine incompatible units, add a dangling “different” after a conjunction, or force a proof label. Differences in units do not automatically preclude comparing identities or explicitly oriented ordinal patterns, but raw magnitudes remain incompatible.

For analytical generation, if a surviving paragraph already reports the 4-point gap, the model may refute the changed result directly or from text alone. That candidate correctly fails the requested proof/visual requirements despite being false.

## 19. Cost, limitations, and implementation map

Local field and peer enumeration can scan selected facts against the broader inventory. Pools and per-response arrays are small and bounded, but verification dominates external cost. A single successful two-source replay candidate can require positive reconstruction, full negative verification, text-only checking, and two source checks, plus any wording/recovery/review calls. Identical-check caches can save calls; failures and audits can add them. The global actual-request cap is the reliable budget constraint.

The implementation establishes model-assessed consistency with supplied originals, not guaranteed scientific truth, calibrated proof correctness, or live acceptance yield. Pattern coverage, inventory granularity, source readability, and model semantics affect results. Record versions, fingerprints, parent plans, evidence hashes, configuration, and request traces when reproducing a release experiment.

| Procedure | Source symbols and lines |
|---|---|
| Resolve and validate inputs | `prepare_refutation_context`, lines 421–508. |
| Arithmetic and peer alternatives | `_arithmetic`, `_recalculate`, `_downstream_peers`, `_field_alternatives`, lines 545–607, 749–783, 1967–2008. |
| Evidence relation protocols | `_full_protocol`, `_explained_ablation_protocol`, `_readback_supported`, lines 2353–2453. |
| Request control and original packets | `_Requests`, `_load_images`, `_packet`, lines 3186–3444. |
| Strict negative acceptance | `_full_gate`, lines 3750–3776. |
| Recover and enumerate replay plans | `_replay_parent` through `build_counterfactual_plans`, lines 3914–4657. |
| Slot recovery and paired wording | `_replay_recovery_schema` through `_apply_replay_mutation`, lines 4660–5053. |
| Main search, controls, removals, and outputs | `generate_refuted_claims`, lines 5065–6133. |

The parameter reference and fingerprint below identify the documented source snapshot. `get_refutation_prompts()` is also public for inspecting the current per-phase instructions.

## 20. Complete API reference

The signature and declared defaults below were extracted from the documented Python source. A `None` default may resolve to a different effective value as described in the algorithm and parameter table. Keyword-only parameters follow `*`.

```python
def generate_refuted_claims(
    bundle: Mapping[str, Any],
    inventory: Mapping[str, Any],
    claim: Mapping[str, Any],
    *,
    verifier_client: Any,
    editor_client: Any | None = None,
    max_claims: int = 1,
    max_candidates: int | None = None,
    candidate_pool_size: int = 6,
    max_llm_calls: int = 20,
    allow_statement_negation: bool = False,
    editor_max_output_tokens: int = 768,
    verifier_max_output_tokens: int = 768,
    ablation_max_output_tokens: int | None = None,
    editor_enable_thinking: bool | None = False,
    verifier_enable_thinking: bool | None = False,
    editor_thinking_control: str = 'auto',
    verifier_thinking_control: str = 'auto',
    editor_max_mutations: int = 2,
    max_editor_rounds: int = 2,
    editor_fallback_to_verifier: bool = True,
    compact_outputs: bool = True,
    compound_strategy: str = 'parent_replay',
    compound_editor_use_images: bool = True,
    parallel_validation: str = 'strict',
    use_evidence_scaffolds: bool = True,
    scaffold_max_output_tokens: int = 1024,
    reading_max_output_tokens: int = 2048,
    replay_verbalizer_max_output_tokens: int = 1536,
    use_observation_contrasts: bool = True,
    use_parallel_profiles: bool = True,
    review_reasoning_type: bool = True,
    review_verdict_consistency: bool = True,
    review_ablations: bool = True,
    thinking_token_budgets: Mapping[str, int] | None = None,
    json_mode: str = 'json_schema',
    allow_json_mode_fallback: bool = True,
    max_output_retries: int = 0,
    image_root: str | os.PathLike | None = None,
    image_resolver: Callable | None = None,
    max_evidence_text_chars: int = 60000,
    verbose: bool | int = False,
    trace_candidates: bool | None = None,
) -> dict:
    ...
```

Types and constants in the signature belong to the source module. The body is omitted here because the preceding sections explain its procedure.

| Parameter | Declared default | Algorithmic effect |
|---|---|---|
| `bundle` | `required` | Original evidence bundle with identified visuals, captions, and paragraphs. |
| `inventory` | `required` | Source-located factual inventory for the same bundle; copied for private processing. |
| `claim` | `required` | One validated entailed parent record, including its evidence plan and validation. |
| `verifier_client` | `required` | Original-evidence verification client; image capability is required by the documented default workflow. |
| `editor_client` | `None` | Text wording client for replay plans; defaults to the verifier client. |
| `max_claims` | `1` | Desired counterparts from this one parent; can remain partially or wholly unfilled. |
| `max_candidates` | `None` | Maximum candidates reaching negative verification; None resolves to min(6, candidate_pool_size). |
| `candidate_pool_size` | `6` | Bounded pending-proposal/plan pool (at most eight), subject to candidate/claim ordering constraints. |
| `max_llm_calls` | `20` | Cap on actual external requests across the invocation, including retry/fallback/review requests. Stage 6 permits None; Stage 8 requires a positive integer. |
| `allow_statement_negation` | `False` | Compatibility keyword that must remain False; True is explicitly rejected. |
| `editor_max_output_tokens` | `768` | Completion ceiling for older mutation-editor calls; replay has its own verbalizer allowance. |
| `verifier_max_output_tokens` | `768` | Initial per-call completion ceiling for full evidence assessment, further capped by the client. |
| `ablation_max_output_tokens` | `None` | Completion allowance for reduced-evidence checks; the refuter resolves None according to strategy and reasoning type. |
| `editor_enable_thinking` | `False` | Compatible-template thinking setting for editing/paired wording; None omits the explicit switch. |
| `verifier_enable_thinking` | `False` | Optional compatible-template thinking setting for evidence assessment; None leaves server behavior unchanged. |
| `editor_thinking_control` | `'auto'` | Template control profile: auto, enable_thinking, thinking, or both. |
| `verifier_thinking_control` | `'auto'` | Template control profile for original-evidence and recovery requests. |
| `editor_max_mutations` | `2` | Maximum requested older-editor mutation alternatives; not the replay plan-verbalizer batch size. |
| `max_editor_rounds` | `2` | Bound on targeted replay-slot recovery (0–4), or editor/scaffold rounds in older modes. |
| `editor_fallback_to_verifier` | `True` | Allow a bounded fresh wording/editing attempt through the verifier client after editor failure. |
| `compact_outputs` | `True` | Use compact source-index/evidence-relation wire formats while retaining a descriptive public result. |
| `compound_strategy` | `'parent_replay'` | parent_replay by default; evidence_first, evidence_guided, and legacy are explicit older paths. |
| `compound_editor_use_images` | `True` | Enable original images in older compound editing/scaffold paths; replay paired wording remains text-only. |
| `parallel_validation` | `'strict'` | strict by default. Historical parent_contradiction is incompatible with parent_replay. |
| `use_evidence_scaffolds` | `True` | Enable eligible older-mode scaffolds; does not trigger global discovery in parent replay. |
| `scaffold_max_output_tokens` | `1024` | Completion ceiling for eligible older structured-scaffold calls. |
| `reading_max_output_tokens` | `2048` | Completion ceiling for targeted parent-plan slot recovery and designated evidence-reading calls. |
| `replay_verbalizer_max_output_tokens` | `1536` | Completion ceiling for compact paired-sentence fragments over up to three replay plans. |
| `use_observation_contrasts` | `True` | Enable observed-contrast construction in eligible older scaffold modes. |
| `use_parallel_profiles` | `True` | Enable ordinal/pattern profile construction in eligible older parallel modes. |
| `review_reasoning_type` | `True` | Allow one fresh blind proof review when the independently assessed refutation type differs. |
| `review_verdict_consistency` | `True` | Allow bounded blind assessment of inconsistent verdict/proof output or unsupported positive reconstruction. |
| `review_ablations` | `True` | In replay, allow one blind audit of a non-insufficient reduced verdict with a short evidence basis. |
| `thinking_token_budgets` | `None` | Optional mapping of supported roles/stages to server-specific thinking-token limits; does not itself establish template support. |
| `json_mode` | `'json_schema'` | json_schema, json_object, or none; local schema checks remain mandatory. |
| `allow_json_mode_fallback` | `True` | Allow one counted prompt-only fallback after an explicitly unsupported structured-output request. |
| `max_output_retries` | `0` | Zero by default; at most one controlled output retry is allowed when set to one. |
| `image_root` | `None` | Optional local root for relative original image paths. |
| `image_resolver` | `None` | Optional callable mapping a copied visual record to a local path or (bytes, MIME). |
| `max_evidence_text_chars` | `60000` | Hard whole-bundle original-text character cap; excess text is rejected, not truncated. |
| `verbose` | `False` | Progress output control. The detailed behavior and content exposure differ by module as explained in the main text. |
| `trace_candidates` | `None` | None follows verbose level 2; False suppresses candidate/reconstruction/generation text tracing. |

## 21. Source snapshot and documentation basis

- Source file: `refuted_claim_generator.py`.
- Module version: `4.4.0`.
- Entry point: `generate_refuted_claims`, source lines 5065–6133.
- Documentation date: 17 December 2026.
- Source size: 403964 bytes; 6133 lines.

SHA-256 of the exact documented source bytes:

```text
9816b54138cebcd2bb0b56488d4cafa729a3e50b11e627d916f5a610be72ff7f
```

This document describes the saved implementation and labels its examples as illustrative. Source inspection and document validation do not establish live model acceptance rates, human annotation accuracy, or a new benchmark result. Historical notes in module docstrings are superseded by the active default paths and signatures described here.
