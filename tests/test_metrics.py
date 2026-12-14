from evaluation.metrics import (
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k_full_hit():
    assert recall_at_k(["a", "b", "c"], ["a", "b"], k=2) == 1.0


def test_recall_at_k_partial_hit():
    assert recall_at_k(["a", "x", "b"], ["a", "b"], k=2) == 0.5


def test_recall_at_k_no_relevant_returns_zero():
    assert recall_at_k(["x", "y"], [], k=2) == 0.0


def test_reciprocal_rank_first_position():
    assert reciprocal_rank(["a", "b"], ["a"]) == 1.0


def test_reciprocal_rank_second_position():
    assert reciprocal_rank(["x", "a"], ["a"]) == 0.5


def test_reciprocal_rank_not_found():
    assert reciprocal_rank(["x", "y"], ["a"]) == 0.0


def test_mrr_matches_worked_example():
    # Ranks 1, 2, 4 -> (1 + 0.5 + 0.25) / 3 = 0.5833...
    results = [
        {"retrieved_ids": ["a"], "relevant_ids": ["a"]},
        {"retrieved_ids": ["x", "a"], "relevant_ids": ["a"]},
        {"retrieved_ids": ["x", "y", "z", "a"], "relevant_ids": ["a"]},
    ]
    assert abs(mean_reciprocal_rank(results) - 0.5833) < 1e-3