# Agent v5 task spec

Goal: build a deterministic physical-cell evidence state + document alignment + active visual confirmation loop for FS_12_159_2, and measure recognition/repair-ledger quality with <=200 VLM calls.

Acceptance / milestones:
1. Stable physical grid (`cell_id`, bbox immutable; OCR/retrieval never mutate bbox).
2. Column-wise full-page initial reading using fixed row indices (29 x 17 grid).
3. Corpus retrieval + semi-global DP alignment with gaps for extra/missing cells; hypotheses stored separately from observations.
4. Blind local crop confirmation (no candidate answer in prompt) for disputed cells; repeat retrieval/alignment loop 2 rounds.
5. Deterministic submit gate: only disposition=submit may enter downstream AR; hold/blank carry no drawable char.
6. Metrics: calls, wall, grid binding, visual accuracy vs aligned source text, final text alignment, HSR-proxy submit precision/coverage, raw observation preserved.
7. Guard against token loops: log every iteration, no OCR-sequence bbox swapping.
