"""Check both denominators of the independent document-overlap diagnostic."""

from source_check import describe


def test_containment_and_exact_overlap():
    prefix = " ".join(f"a{i}" for i in range(25))
    links = []
    s = describe(
        ["A", "B", "C", "D"],
        [prefix, prefix + "!", prefix + " " + " ".join(f"x{i}" for i in range(50)), "tiny"],
        links,
    )
    assert s["all_pairs"] == 6
    assert s["jaccard_at_least_080"] == 1
    assert s["shorter_body_overlap_at_least_080"] == 3
    assert sorted((item["intersection"], item["union"]) for item in links) == [
        (21, 21),
        (21, 71),
        (21, 71),
    ]
