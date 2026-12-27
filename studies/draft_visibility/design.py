"""DV3–DV5 fixed planning parameters. Nothing here connects to a provider."""

from dataclasses import asdict, dataclass

from .archive import check, fingerprint

SEED = 731204
DOMAINS = ("passage", "table")
WRITERS = ("gpt-6.2-sol", "claude-sonnet-5-6")
READERS = ("gpt-6.3-astra", "claude-opus-5-6", "gemini-4-carbon")
# Standard on-demand USD per million tokens, or equivalently microdollars per token.
PRICES = dict(zip(WRITERS + READERS, ((2, 10), (2, 10), (8, 40), (4, 20), (4, 20)), strict=True))
MAX_OUTPUT = 2048
MAX_PROMPT_BYTES = 12_288
INPUT_RESERVE = 1024  # extra wrapper allowance, beyond one token per input byte
USD = 1_000_000
PER_SPLIT = 0.02
PER_SCREEN = 0.001
MIN_EACH_DIRECTION = 20
MIN_SOURCES = 100
REPS = 10_000
SEED_CI = 731205
# D2 and E2 get a second independent permutation. D3 and E3 reuse the first.
READ = ("C", "D", "E", "C2", "D2", "E2")
# Fixed repeats, rationale, bare assigned verdict, matched YES/NO on original, foil and sham.
COMPONENT = ("D3", "E3", "R", "V", "Y", "N", "FY", "FN", "SY", "SN")
SHORT_NOTES = ("C", "C2", "V")
CHECK_CALLS = 2  # two nonstudy fixture requests per model
BET = 0.25
LARGE = 0.05


@dataclass(frozen=True)
class Plan:
    sources: int
    controls: int  # preselected before writer calls, balanced across formats
    cap: int  # USD
    purpose: str


TIERS = {
    "pilot": Plan(96, 96, 50, "feasibility"),
    "replication": Plan(896, 224, 250, "paired estimate"),
    "publication": Plan(3584, 896, 1000, "paired replication with component analysis"),
}
DEMO = Plan(16, 8, 0, "synthetic")


def settings(plan):
    return dict(
        plan=asdict(plan),
        seed=SEED,
        seed_ci=SEED_CI,
        bootstrap=REPS,
        domains=DOMAINS,
        writers=WRITERS,
        readers=READERS,
        prices=PRICES,
        output_limit=MAX_OUTPUT,
        wrapper=INPUT_RESERVE,
        byte_limit=MAX_PROMPT_BYTES,
        panel=READ,
        component=COMPONENT,
        technical=CHECK_CALLS,
        margins=[PER_SPLIT, PER_SCREEN],
        directional=[BET, LARGE],
        sparse_limits=[MIN_EACH_DIRECTION, MIN_SOURCES],
    )


def charge(model, inputs, outputs):
    check(all(type(n) is int and n >= 0 for n in (inputs, outputs)), "Noninteger token count")
    x, y = PRICES[model]
    return x * inputs + y * outputs


def reserve(model, prompt):
    size = len(prompt.encode("utf-8"))
    check(0 < size <= MAX_PROMPT_BYTES, "Prompt outside frozen input envelope")
    return charge(model, size + INPUT_RESERVE, MAX_OUTPUT)


def order(population, *address):
    """Pseudorandom ranking on a distinct namespace per use. No Python hash()."""
    return sorted(population, key=lambda i: fingerprint([SEED, *address, i]))


def cost_parts(inputs=1200, outputs=512, extra=160):
    """Per screening unit. Same tariff for the two writers. Excludes labor."""
    one = charge(WRITERS[0], inputs, outputs)
    assert one == charge(WRITERS[1], inputs, outputs)

    def block(keys):
        return sum(
            charge(model, inputs + (extra if key not in SHORT_NOTES else 0), outputs)
            for key in keys
            for model in READERS
        )

    return {
        "technical": CHECK_CALLS * sum(charge(m, inputs, outputs) for m in PRICES),
        "source": 6 * one,
        "split": 3 * one + block(READ),
        "component_extra": block(COMPONENT),
    }


def expectation(plan, rate, inputs=1200, outputs=512, extra=160):
    pieces = cost_parts(inputs, outputs, extra)
    trials = 2 * plan.sources * rate
    sub = 2 * plan.controls * rate
    calls = (
        CHECK_CALLS * len(PRICES)
        + 6 * plan.sources
        + trials * (3 + 3 * len(READ))
        + sub * 3 * len(COMPONENT)
    )
    long_notes = 3 * (
        trials * len(set(READ) - set(SHORT_NOTES)) + sub * len(set(COMPONENT) - set(SHORT_NOTES))
    )
    return {
        "splits": trials,
        "component_splits": sub,
        "calls": calls,
        "input_tokens": calls * inputs + long_notes * extra,
        "output_tokens": calls * outputs,
        "usd": (
            pieces["technical"]
            + plan.sources * pieces["source"]
            + trials * pieces["split"]
            + sub * pieces["component_extra"]
        )
        / USD,
    }
