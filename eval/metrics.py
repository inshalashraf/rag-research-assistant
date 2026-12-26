from __future__ import annotations

def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)

def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0

def evaluate_retrieval(cases: list[dict], k: int = 3) -> dict[str, float]:
    if not cases:
        return {"recall_at_k": 0.0, "mrr": 0.0}
    recalls, ranks = [], []
    for case in cases:
        retrieved = case["retrieved"]
        relevant = set(case["relevant"])
        recalls.append(recall_at_k(retrieved, relevant, k))
        ranks.append(reciprocal_rank(retrieved, relevant))
    return {
        "recall_at_k": sum(recalls) / len(recalls),
        "mrr": sum(ranks) / len(ranks),
    }
