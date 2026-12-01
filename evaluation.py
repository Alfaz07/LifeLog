def precision_at_k(retrieved_ids, relevant_ids, k=5):
    """Fraction of the first k retrieved notes that are relevant."""
    retrieved = list(retrieved_ids)[:k]
    if not retrieved:
        return 0.0
    relevant = set(relevant_ids)
    return sum(note_id in relevant for note_id in retrieved) / len(retrieved)

def recall_at_k(retrieved_ids, relevant_ids, k=5):
    """Fraction of all labelled relevant notes found in the first k."""
    relevant = set(relevant_ids)
    if not relevant:
        return None  # Cannot calculate recall without ground-truth labels.
    retrieved = list(retrieved_ids)[:k]
    return sum(note_id in relevant for note_id in retrieved) / len(relevant)

def reciprocal_rank(retrieved_ids, relevant_ids):
    """Reciprocal rank of the first relevant result for one query."""
    relevant = set(relevant_ids)
    for rank, note_id in enumerate(retrieved_ids, start=1):
        if note_id in relevant:
            return 1 / rank
    return 0.0

def mean_reciprocal_rank(query_results):
    """Average reciprocal rank across queries.
    query_results: list of (retrieved_ids, relevant_ids) tuples.
    """
    if not query_results:
        return 0.0
    scores = [
        reciprocal_rank(retrieved, relevant)
        for retrieved, relevant in query_results
    ]
    return sum(scores) / len(scores)
