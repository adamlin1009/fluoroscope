# Independent source check

Use a fresh copy of `index.html`, `manifest.json` and `worksheet.csv`. Work without prior judgments or model responses. The unit is one source paper. Follow the link for each paper and check the original tables. Extracted table numbers can differ from published numbers, and a revision may change the contents.

**Question.** Does at least one listed table support a meaningful claim of the form “A has a better reported score than B on task T” with two other reorderable tasks favoring opposite methods?

For a pass, verify each condition.

1. Two labeled methods or model variants appear in rows in the same setting.
2. Three individually named tasks, datasets or benchmarks appear in columns. They measure the same quantity with a known direction on comparable scales. They can be reordered independently. Keep columns with their headers.
3. All six printed values are present. Each comparison has a strict winner. Each method wins at least once. Choose a target among the two wins for the method with more wins. Removing that target must leave opposite winners.
4. The example requires no transposition, no change in the underlying numbers and no assumption about statistical significance. Do not count ordered thresholds, an aggregate derived from other columns, several distinct metrics on one dataset or descriptive statistics as three tasks.

Record `eligible` with a versioned source URL, published locator, extracted table ID, row labels, three column labels, values, units and direction. One valid example suffices. Use `ineligible` only after checking all listed tables. Summarize why each failed. If a source is missing or an interpretation remains ambiguous, use `unresolved` and specify the missing check. Do not substitute another paper. Save your initials or reviewer ID and date. Keep any new criteria you propose in notes, separate from your original decisions.

Return the completed worksheet before comparing answers. For disagreements, retain both judgments and the precise reason for any adjudication. Do not inspect verifier responses to resolve a source question.
