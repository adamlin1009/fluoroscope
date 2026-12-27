"""Design, identification, data, estimation and primary literature."""

from printkit import LEFT, INK, SEA, INDIGO, HEAD, show
from graphics import assignment

HOME = "https://github.com/adamlin1009/fluoroscope/tree/main/studies/draft_eval"
MARK = "https://github.com/adamlin1009/fluoroscope/commit/"


def design(p, d):
    p.title("Changing which reviews count together")
    y = show(p, 106, 210, assignment, d)
    y = p.section(y + 28, "The item is the unit of analysis")
    y = p.main(
        y,
        "Let X(i,j) be reader i’s binary verdict after seeing the source and draft j. In a complete grid, let C count the columns with a YES majority, and P the one-to-one assignments with a YES majority. For a reference y equal to 1 for YES and 0 for NO, the difference in correct probability is",
    )
    p.text(306, y + 8, "D = (2y - 1)(P - 2C) / 6.", 16, SEA, HEAD, "center")
    y = p.main(
        y + 33,
        "Each draft occurs twice in each reader’s six distributed assignments. The shared policy uses each draft once in its three assignments. Each reader therefore has the same expected accuracy on that very item under either policy, even if drafts repeat. An individual reader’s realized answer can still change. A single group contributes one value of D, never nine independent tests.",
    )
    y = p.section(y + 15, "Why the sign can reverse")
    y = p.main(
        y,
        "If only one reader changes with the draft, the other two agree or their tie leaves the changing reader decisive. Either way D is zero. If exactly two change, let c be the population covariance of their YES votes over the three slots. Drawing without replacement changes that covariance from c to -c/2. A correct stable reader needs at least one ally. A wrong stable reader requires both other readers to be right.",
    )
    y = p.main(
        y + 5,
        "It follows that D equals 1.5c with a correct stable reader, and -1.5c with a wrong one. With three changing readers, enumerate all six assignments. Across all 512 binary grids, D can only be 0, plus or minus 1/6, or plus or minus 1/3. The observed mean absolute value is an upper bound on the gain on those grids.",
    )
    return p.note(
        y + 5,
        "What the comparison identifies",
        "The intervention changes the grouping of isolated reviews within a fixed bank. It holds the underlying source constant. It cannot tell us the value of gathering new evidence or what a panel would say in a conversation.",
    )


def sampling(p, d):
    p.title("Two tasks, four models, one fixed roster per task")
    y = p.main(
        111,
        "We sampled one binary question per source group from the public training splits of TabFact and BoolQ [1, 2]. TabFact asks whether a claim follows from a Wikipedia table. BoolQ asks a naturally occurring question about a passage. Every input includes the full retained source. We call agreement with the released answer “correct” throughout.",
    )
    y = p.table(
        LEFT,
        y + 6,
        ["Source accounting", "TabFact", "BoolQ"],
        [286, 116, 118],
        [
            ["Original training items", "92,283", "9,427"],
            ["Items eligible after source and prompt checks", "86,761", "9,375"],
            ["Eligible source groups", "8,152", "6,572"],
            ["Retained 8-bit pilot groups", "192", "192"],
            ["Fresh BF16 evaluation groups", "1,700", "1,200"],
        ],
        highlight=[4],
        step=17,
    )
    y = p.caption(
        y + 15,
        "Intake and source hashes are in studies/drafts/intake.json. Claims lacking a real table caption were excluded before grouping. No source was truncated. Pilot rows have no weight in the evaluation.",
    )
    y = p.section(y + 14, "Sampling without outcome access")
    y = p.main(
        y,
        "We grouped sources transitively by normalized titles or captions, TabFact page keys, equal bodies or at least 0.80 Jaccard similarity of word five-gram sets. We excluded mixed-corpus components, duplicated items and inputs with control tokens or excessive length. We hash-ranked groups and questions separately using seed 20261226. The first pilot cohort remained quarantined and two contingency cohorts unused. We took the locked prefixes of the next 4,000 eligible groups per task.",
    )
    y = p.main(
        y + 4,
        "The 384-group pilot determined evaluation sizes through a conservative bound on the second moment of D. It also selected Gemma for the pooled call using only unaided pilot accuracy, averaged equally across tasks with invalid votes counted wrong. The natural-draft and bare-advice pilot outcomes stayed blinded. The writer used separate seeded draws under identical prompts. Exact duplicates remain in place.",
    )
    y = p.section(y + 13, "The fixed acquisition schedule")
    y = p.table(
        LEFT,
        y - 6,
        ["Role", "Snapshot", "Requests per input", "Decoding"],
        [89, 162, 125, 144],
        [
            ["Writer", "Qwen3-8B", "3", "Sampled"],
            ["Reader", "Llama 3.1 8B Instruct", "6", "Greedy"],
            ["Reader", "Gemma 2 9B IT", "6 + 1 pooled", "Greedy"],
            ["Reader", "Mistral 7B Instruct v0.3", "6", "Greedy"],
        ],
        first=2,
        step=17,
    )
    y = p.main(
        y + 20,
        "Each reader receives three individual drafts, no advice, bare VERDICT NO and bare VERDICT YES in separate calls. Gemma also receives all drafts together in seeded order. Every reader can inspect the source. Qwen uses temperature 0.8 after a 0.95 nucleus filter on unscaled logits, with thinking disabled. All calls have an 80-token limit. The original models.json pins upstream revisions, including the two Unsloth snapshots.",
    )
    return y


def estimation(p, d):
    p.title("What the uncertainty covers")
    y = p.section(115, "A confirmatory comparison and a prospective secondary policy")
    y = p.main(
        y,
        "The primary prediction was a distributed advantage of at least one percentage point on TabFact and a positive direction on BoolQ. Require a lower endpoint above one point for a claim of that size, and both lower endpoints above zero to claim a replicated direction. An interval inside plus or minus one point limits the size of the effect under the sampling assumptions. A zero-crossing interval alone cannot establish equivalence.",
    )
    y = p.main(
        y + 4,
        "We report paired, two-sided 95% percentile intervals over 5,000 source-group resamples, seed 271901. The original scalar scorer resamples frequencies of the possible effects. Joint operational contrasts reuse group multiplicities across strategies and refit the random-review rate. Matched analyses draw on the intersection required for the comparison. The linked sensitivity resamples entire connected components while retaining their source counts.",
    )
    y = p.section(y + 14, "What counts as an answer")
    y = p.main(
        y,
        "The final nonempty line must match the fixed binary grammar. A writer also needs an alphabetic reason and must fit the 384 weighted-byte delivery limit. An unambiguous layout repair can restore the required line while preserving the words. Otherwise, allow one greedy attempt to reformat that response alone. No further edits. A missing writer removes its entire column and pooling. A missing required vote defers an assignment, even if the other two votes agree.",
    )
    y = p.main(
        y + 4,
        "Define correct, incorrect and deferred masses per original input. Each includes all assignment probabilities, with no redistribution after a failure. Conditional accuracy divides total correct by total answered. On the primary’s full denominator, enumerate all binary completions of missing cells, respecting repetition across assignments. Operational adaptive bounds allow any correctness on unanswered assignment mass but hold common branches and triggers fixed.",
    )
    y = p.section(y + 14, "Limits of resampling")
    y = p.main(
        y,
        "The intervals capture variation across sources with their observed writer banks. They cannot quantify variation from changing the models, a second full draw of drafts on these same sources, reference error or residual dependencies. Rare or zero changes can give implausibly narrow intervals. With fewer than 20 changing groups we also give one third of a one-sided 95% exact binomial upper bound for the event probability. That bound requires exchangeable independent groups.",
    )
    y = p.main(
        y + 4,
        "For adaptive noninferiority, the margin is 0.5 point on all-input correct mass. The lower 95% endpoint must exceed -0.5 point. An upper endpoint below -0.5 supports a meaningful deficit. Otherwise the comparison is inconclusive. Separately bound the maximum loss by the one-sided 97.5% upper probability of any loss of correct mass. This sensitivity can be conservative when losses are partial or offset by gains.",
    )
    return p.note(
        y + 5,
        "Interpretation rule",
        "We dated the protocol in Git before evaluation, without external registration. Unsigned pilot data motivated the secondary policy. Secondary intervals are pointwise. Mechanism groups, repair subsets and task comparisons are descriptive.",
        INDIGO,
    )


def literature(p, d):
    p.title("Which question is still open?")
    y = p.main(
        111,
        "A panel can benefit from receiving different drafts even when every reader is equally accurate under either assignment. That observation has several intellectual predecessors. The narrow test here is whether such a change also beats voting on the drafts themselves, and whether disagreement directs purchased review to useful cases.",
    )
    items = [
        (
            "Dependence and information sources",
            "Kuncheva and colleagues [3] bound majority performance under different dependence structures. Cheng and Börgers [4] study the value of signals with fixed conditional marginals. Zheng and colleagues [5] vary evidence overlap across external checks. In their closely matched control, individual false approvals still differ, at 50.2% and 52.0%. We fix each reader’s empirical marginal distribution within every complete question. We vary draft exposure while leaving the underlying evidence shared.",
        ),
        (
            "Permutations and collective decisions",
            "Kohli [6] shuffles judgment errors within human-entropy strata. Hu and Qu [7] use a permutation check on panels under social pressure. Those designs preserve aggregate error rates. Our assignment preserves who judged which question and uses only reviews that can co-occur under the stated policy. Ji [8] studies panels debating shared evidence. Our readers have no conversational interaction. The intervention is which draft they read.",
        ),
        (
            "What warrants another call?",
            "Self-consistency [9] and adaptive sampling [10] use agreement among generated answers. Agrawal and colleagues [11] send competing answers to a verifier. Hu, Shen and Lakshmipathi [12] show that debate can repair or spoil unanimous answers. COMED [13] already compares selective collaboration against always-on and same-rate random escalation, separating rescues from harms. A disagreement trigger and a random control each have direct precedents.",
        ),
        (
            "What these comparisons add",
            "JudgeFolio [14] uses supervision from earlier tasks to estimate weights for each judge. Its results motivated this work but cannot be explained by it. Here the reviewer roster, majority rule and per-question pool are fixed. The same observations quantify assignment, simple copying, the opportunity cost of bypassing unanimous drafts and the weighted error patterns of controlled advice. The strongest test compares decisions that could be made with the same three drafts.",
        ),
    ]
    for label, body in items:
        y = p.section(y + 12, label)
        y = p.main(y, body)
    return p.note(
        y + 4,
        "Scope of the search",
        "The project’s literature notes link the closest sections, alternative accounts and additional studies. The search was targeted, and several sources are preprints. We make no priority claim about assignment, error dependence or routing.",
        INDIGO,
    )


# Short titles. Each article label is a live DOI, anthology or arXiv link.
SOURCES = [
    (
        "Chen et al.",
        "TabFact. A large-scale dataset for table-based fact verification.",
        "1909.02164",
    ),
    (
        "Clark et al.",
        "BoolQ. Exploring the surprising difficulty of natural yes/no questions.",
        "https://aclanthology.org/N19-1300/",
    ),
    (
        "Kuncheva et al.",
        "Limits on the majority vote accuracy in classifier fusion.",
        "https://www.lucykuncheva.co.uk/papers/lkpaa.pdf",
    ),
    ("Cheng and Börgers", "Diversity, disagreement, and information aggregation.", "2612.06946"),
    (
        "Zheng et al.",
        "Evidence lineage and verifier selection for commit gates in tool-using language agents.",
        "2609.10969v3",
    ),
    (
        "Kohli",
        "Nine judges, two effective votes. Correlated errors undermine LLM evaluation panels.",
        "2605.29800",
    ),
    ("Hu and Qu", "Social pressure breaks majority voting in LLM safety panels.", "2608.04415"),
    (
        "Ji",
        "More debate, same evidence. Structural limits of homogeneous multi-agent groundedness.",
        "2608.00243",
    ),
    (
        "Wang et al.",
        "Self-consistency improves chain of thought reasoning in language models.",
        "2203.11171",
    ),
    (
        "Aggarwal et al.",
        "Let’s sample step by step. Adaptive-consistency for efficient reasoning and coding with LLMs.",
        "https://aclanthology.org/2023.emnlp-main.761/",
    ),
    (
        "Agrawal et al.",
        "Verification beats voting, if the verifier is stronger. Gold-free answer selection without re-solving.",
        "2611.38395",
    ),
    (
        "Hu, Shen and Lakshmipathi",
        "Statistical scouting finds debate-safe but not debate-useful cases.",
        "2605.09618",
    ),
    (
        "Alballa et al.",
        "COMED. The missing middle between routing and collaboration in multi-LLM inference.",
        "2609.26913",
    ),
    (
        "Li et al.",
        "JudgeFolio. Weighting LLM judges like a portfolio with training priors across labeling budgets.",
        "2612.10937",
    ),
]


def references(p, d):
    from printkit import RIGHT, MID, BOLD, RULE

    p.title("References and audit trail")
    y = p.caption(
        110,
        "Short titles. Click the reference identifier for the original text. Several reports are preprints. The project’s literature notes give specific comparison sections and additional related work.",
    )
    y += 14
    for i, (author, title, id_) in enumerate(SOURCES, start=1):
        url = id_ if id_.startswith("http") else "https://arxiv.org/abs/" + id_
        label = {2: "NAACL 2019", 3: "PAA 2003", 10: "EMNLP 2023"}.get(i, "arXiv " + id_)
        p.text(LEFT, y, f"[{i}]", 8, MID, BOLD)
        p.text(RIGHT, y, label, 8, SEA, BOLD, "right", url=url)
        y = p.paragraph(LEFT + 25, y, 376, author.rstrip(".") + ". " + title, 10.65, 12.7) + 6
    y = p.section(y + 8, "Study records")
    links = [
        ("Preregistration", "Predictions, adaptive rule, controls and thresholds", "a92812a"),
        ("Backend bridge", "Input parity, stochastic draws, speed and deferrals", "c91bb92"),
        ("Evaluation lock", "Program, model, environment and roster commitments", "35123b7"),
        (
            "Joint release",
            "Both blind prediction banks committed before joining",
            d["summary"]["access"]["log"]["checkpoint"][:7],
        ),
    ]
    for name, scope, short in links:
        p.rule(LEFT, y - 10, RIGHT, y - 10, RULE, 0.5)
        p.text(LEFT + 3, y + 3, name, 8.3, INK, BOLD)
        p.text(LEFT + 123, y + 3, scope, 8.3, MID, cap=315)
        p.text(RIGHT - 3, y + 3, short, 8.25, SEA, BOLD, "right", url=MARK + short)
        y += 20
    p.rule(LEFT, y - 10, RIGHT, y - 10, RULE, 0.5)
    y = p.main(
        y + 10,
        "The investigator supplied the initial experiment and reference code, authorized the two rosters, proposed the adaptive rule and selected the spending ceiling. Lead Codex implemented and ran the study and prepared this report. Separate Codex agents checked literature, methods, costs, statistical code and interpretations. Their checks share a model family and do not constitute external peer review.",
    )
    return y
