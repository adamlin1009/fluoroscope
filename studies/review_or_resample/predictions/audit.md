Proceed with the full unchanged roster.

## Technical release decision · 27 December 2026, 06:39 UTC

This record precedes any evaluation reference join. It concerns the [sealed predictions](joint.json) and [availability counts](technical.json) only. Both original endpoints remain in force. The 1% threshold calls for an inspection of failure modes under [execution `6](../protocol/execution.md). It does not authorize replacements, dropping starts or switching readers.

| Receipt | SHA-256 of file bytes |
|---|---|
| joint.json | `86d8d88441d38d7657c5cd53c8405fb81a7924036828e18145a63f05d1c432a5` |
| technical.json | `94af89180110af9ed89e9c26ad575ea41413db5209da09c94e3889dd32ba725d` |

### Inspection of all flagged cells

A grid has six writer slots with three natural readers per slot. Each row partitions incomplete grids into those missing at least one draft and those with all drafts present and at least one missing natural review. Both events may occur in the first group. Constrained reader recovery leaves precisely the first group incomplete in each cell. The final column counts forecast-eligible first triples, all of which have confidence features.

| Task / writer | Inputs | Incomplete | Rate | Draft missing | Reader only | Eligible |
|---|---:|---:|---:|---:|---:|---:|
| BoolQ / OLMo | 2000 | 393 | 19.65% | 168 | 225 | 1907 |
| BoolQ / Qwen | 2000 | 114 | 5.70% | 0 | 114 | 2000 |
| RuleTaker / OLMo | 2000 | 610 | 30.50% | 443 | 167 | 1736 |
| RuleTaker / Qwen | 2000 | 151 | 7.55% | 4 | 147 | 1997 |
| SciTail / OLMo | 1227 | 226 | 18.42% | 87 | 139 | 1177 |
| SciTail / Qwen | 1227 | 90 | 7.33% | 0 | 90 | 1227 |
| SemTab / OLMo | 420 | 58 | 13.81% | 34 | 24 | 401 |
| SemTab / Qwen | 420 | 15 | 3.57% | 0 | 15 | 420 |
| Stints / OLMo | 2400 | 652 | 27.17% | 374 | 278 | 2194 |
| Stints / Qwen | 2400 | 446 | 18.58% | 271 | 175 | 2206 |
| TabFact / OLMo | 2000 | 311 | 15.55% | 157 | 154 | 1914 |
| TabFact / Qwen | 2000 | 79 | 3.95% | 5 | 74 | 1998 |

```text
boolq/olmo
boolq/qwen
ruletaker/olmo
ruletaker/qwen
scitail/olmo
scitail/qwen
semtab/olmo
semtab/qwen
stints/olmo
stints/qwen
tabfact/olmo
tabfact/qwen
```

Among 15,294 published-task banks, 898 lack a writer slot and 1,149 others lack a natural review. Grid availability alone does not tell us whether an assignment requiring those slots would run. Among 3,647 OLMo inputs on new published tasks, 333 have invalid starting triples and 201 additional three-slot grids have incomplete natural reads. The largest attrition is on RuleTaker. Conditioning on complete cases could select unusually easy examples. The main comparisons will keep the original populations, skips, deferred mass and recovery sensitivities.

### Completion and repeat audit

All eight jobs contain 80 blocks each on 10,047 inputs. Prejoin revalidated raw blocks, prompt and token checks, assignment and seed linkage, both forecasts, preserved advice, and downstream shapes with constant dummy references. No out-of-vocabulary generation occurred. Of 579,882 scheduled chains, missing drafts explain every one of the 7,258 skips. These comprise 2,141 failed writer slots × three panel members, 529 suppressed Phi reads and 34 missing anchor drafts × nine. The remaining 572,624 chains, 16,057 retries and 3,731 + 3,489 constrained steps reconcile to 595,901 attempts. Among the 113,772 repeated greedy attempts compared within job, none differed in output token IDs. The panel verified the fixed draft on 766 synthetic groups, with a separate technical repeat per reader and available anchor. The 34 missing groups remain in the roster.

The public [opportunity check](../publication/technical.py) reconciles counts and work. An independent agent recomputed the reconciliation, availability, within-scope file hashes, roster, environment and trace counts from public material alone and recommended proceeding. It could not authenticate the private blocks, reference access, hosting charges or publication history. Release still requires a pushed receipt and a fresh local integrity check.

### Interpretation limits to carry forward

- Of 102,943 first answers without a direct parse, 86,886 were handled by the fixed layout rule. This includes 52,120 of OLMo's 60,282 main requests. Writer failures after retry total 1,542 for OLMo and 599 for Qwen. In the separate prompt-order check 237 and 103 remain invalid, respectively.
- After retry, Gemma had zero natural failures, Llama 19, Phi 4 and Mistral 3,708. Every reader failure produced a constrained verdict. As the independent audit points out, 3,489 of those 3,708 Mistral branches required a second token. Only YES has that [encoding](../reviews/systems.md). This 94.1% share includes controls and repeats. An asymmetric, selected repair cannot establish the natural answer distribution.
- Only 531 of 9,767 valid Qwen banks have six distinct drafts, and 1,555 have one distinct draft. OLMo has 7,077 and four respectively out of 8,784. These are text counts. We retain all draw slots with their original mass. Distinct text need not imply a different verdict.
- Failures follow the planned dependency graph. No evidence of dropped blocks, inconsistent repeats, missing forecasts on eligible cases or a broken environment was found. Missingness and low diversity may limit the useful contrast substantially. Report those restrictions alongside yield, errors and deferrals regardless of direction.
