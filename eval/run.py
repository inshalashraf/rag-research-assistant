from eval.metrics import evaluate_retrieval

# Synthetic fixture: demonstrates the metric calculation, not model performance.
CASES = [
    {"retrieved": ["paper-a", "paper-c", "paper-b"], "relevant": ["paper-a", "paper-b"]},
    {"retrieved": ["paper-d", "paper-e", "paper-f"], "relevant": ["paper-e"]},
    {"retrieved": ["paper-x", "paper-y", "paper-z"], "relevant": ["paper-q"]},
]

if __name__ == "__main__":
    print("Sample retrieval metric demonstration (synthetic fixture):")
    print(evaluate_retrieval(CASES, k=3))
