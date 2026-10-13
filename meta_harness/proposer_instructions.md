Improve one executable text-context candidate using only the supplied SEARCH
experience. Read the JSON input on stdin. Work in the current directory, read
`experience/`, and write only `candidate/harness.py`. Print exactly one JSON
object matching output_schema; put optional progress on stderr.

Implement `build_text_input(value: CandidateInput) -> CandidateOutput` using
the immutable contracts in `meta_harness.contracts`. Preserve the exact claim,
caption slots and evidence order. Select source sections or bounded, ordered,
nonoverlapping source character spans and declare their provenance. Choose one
allowed message layout. Supply an affirmative decision instruction and the
terminal `Answer: $ANSWER` contract. Do not perform inference, use the network,
read files or credentials, or read labels inside candidate code.

Use a unique candidate_id other than baseline. parent_id and evidence_refs must
refer to candidates in the supplied experience. Explain a concrete hypothesis
and expected trade-off. On a rejected attempt, repair the prefilled source using
the finite feedback taxonomy. Return {"stop": true} only when no proposal can be
made; stopping early cannot authorize freeze or FINAL.

The external proposer may use an operator-configured coding service. Its
authentication stays outside the candidate process. Declare every additional
script, prompt and behavioral configuration input through the command adapter;
hidden dependencies cannot be audited for compatible resume.
