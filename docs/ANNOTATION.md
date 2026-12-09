# Human semantic references

The annotation task is to express the meaning of each request in a fixed semantic schema. The interface shows the sentence, authenticated requester context, a search of the public item catalog, and fields for the interpretation. Unspecified restrictions remain unspecified. Ambiguous or unsupported requests receive an explicit interpretation status.

Two PhD researchers provide the original annotations. Both receive the written interface instructions to interpret the submitted sentence, record every stated condition, leave absent restrictions unspecified, and mark ambiguity rather than infer missing information. These instructions are common to both annotation files. Original agreement is calculated before adjudication and reference review.

## Fields

Agreement covers 13 fields: status, operation, ownership, included items, excluded items, start date, end date, minimum rating, maximum rating, category, quantity, account preservation, and item preservation. Item lists are normalized as unordered sets for agreement. Free-text notes and evidence explanations are retained as provenance and are outside the complete-object agreement calculation.

The requester context identifies the account making the request. Ownership is interpreted from the request and the declared annotation policy. Record names, dates, numerical restrictions, exclusions, and preservation conditions are recorded explicitly. The semantic evaluator applies the resulting plan to the full sampled application registry; the graph experiment separately intersects its records with the training partition.

## Three reference stages

1. **Original annotation.** Two separate task files have independently permuted ordering. An unanswered form starts from a fixed schema; reopening a saved task restores that annotator's own judgment. The original interface exposes the sentence, requester context, and public catalog. It excludes construction specifications, construction targets, and resolver predictions from its task payload.
2. **Adjudication.** Agreement is calculated from the original submissions. The adjudication interface presents the two conflicting judgments and a field for the final decision. The original submissions remain separate files.
3. **Targeted reference review.** A subsequent review can inspect earlier human plans and recorded screening reasons. Store its decisions, reasons, and the earlier reference as distinct versioned artifacts. Recompute downstream identities when the final reference changes.

## Paper reference version

The recorded `scopefix_v032` reference contains 300 requests. Original complete-object agreement is 233/300, with 67 adjudication cases. The targeted review covers 62 entries and changes 33 semantic plans. The final reference contains 280 executable interpretations (139 MovieLens and 141 Yelp) and 20 ambiguous or unsupported outcomes.

`protocol/annotation/agreement.json` retains the original field statistics. Quantity has 298 versus 300 `all` labels across the two annotators, yielding 99.33% agreement and Cohen's kappa of zero under those margins. Operation is constant across both annotators, so its kappa is undefined.

## Reference files

Within a run, `annotation/{A,B}/tasks.jsonl` and `labels.jsonl` store original task inputs and submissions. `annotation/adjudication/` stores adjudication inputs and decisions. `annotation/gold.jsonl` stores the reference used for evaluation. `private/annotation_key.jsonl` supplies the mapping between blinded annotation IDs and request IDs.

A frozen benchmark retains the final reference, original judgments, the request-ID mapping, and any revision history together. Evaluation compares each resolver prediction with the same reference version. Interface screenshots illustrate the presentation; the serialized inputs, separate original submissions, and version history identify the reproducible annotation process.
