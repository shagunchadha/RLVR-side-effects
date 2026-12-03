# F3 summary: truncation audit and continuations (registration amendment 18, F3)

**Status: in progress.** Continuations are still running; this file lists what the summary must report.

## Must be reported here

- **Bounds check (PI, Dec 2; eleventh note):** the rule was written and committed before any bound was computed, but after the submitted results were known and after most finished F3 units had turned out to run to 65,536 without ending. Report the rule, its timing, the bounds (`bounds.md`) and which units, if any, were not continued because of it.
  - B4-H, both halves: "not supported" under every extreme.
  - B6 (iii): the capped generations could make the combined verdict a result, an opposite result or no evidence.
  - B4 base and B4 Math: could change single measures only (length ratios against base; Math's P(extreme) and length contrasts; IF − base).
  - The ECE extremes are a grid, not a guarantee.
- **Unequal caps:** lengths of a continued domain (65,536) must not be compared with those of a domain that was not continued (16,000; base 2,048). Example while General is continued and Math is not: A length General − Math went from −1,919 [−3,089, −737] (submitted, both at 16,000) to +2,225 [−179, +4,770]. If base or Math is not continued, report those length comparisons at the common original cap.
- **Frozen-run continuations:** both versions; top-k 50 is primary (seventh note).
- **Re-tokenisation differences** (`retok_large`), engine and RNG change, unresolved counts per job × arm.
