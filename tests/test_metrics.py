from eval.metrics import evaluate_retrieval, recall_at_k, reciprocal_rank

def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], {"a", "c", "d"}, 2) == 1 / 3

def test_reciprocal_rank():
    assert reciprocal_rank(["x", "b", "a"], {"a", "b"}) == 0.5

def test_evaluate_retrieval():
    result = evaluate_retrieval([
        {"retrieved": ["a", "b"], "relevant": ["b"]},
        {"retrieved": ["x"], "relevant": ["z"]},
    ], k=2)
    assert result["recall_at_k"] == 0.5
    assert result["mrr"] == 0.25
