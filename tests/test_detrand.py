from llmrouter.detrand import unit


def test_same_parts_same_number():
    assert unit("r001", "small", 1) == unit("r001", "small", 1)


def test_different_parts_differ_and_stay_in_range():
    values = {unit("r", i) for i in range(500)}
    assert len(values) == 500
    assert all(0 <= v < 1 for v in values)
    # roughly uniform: about half below 0.5
    assert 200 < sum(v < 0.5 for v in values) < 300
