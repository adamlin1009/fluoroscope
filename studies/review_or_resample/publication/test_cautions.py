from .cautions import copied_vote, overlap, quota_stress


def test_stresses():
    case = quota_stress()
    assert case["observed_pp"] == 0
    assert case["shortage_bound"] < 1.4e-43
    assert case["cdf_below"] < 0.025 < case["cdf_at"]
    assert case["ideal_lower_percentile_pp"] == 0.05
    assert copied_vote() == dict(stop=0.0, own=1 / 6, other=0.0, random=1 / 12)
    assert overlap() == dict(marginal=1.0, event_bound=5 / 6, attained=5 / 6)
