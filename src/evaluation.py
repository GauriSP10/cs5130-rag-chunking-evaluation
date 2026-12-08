def contains_gold_evidence(chunk, question):
    """Check whether a chunk contains the complete gold evidence."""

    return (
        chunk["source"] == question["source"]
        and chunk["start"] <= question["gold_start"]
        and chunk["end"] >= question["gold_end"]
    )

def hit_rate_at_k(hits, question, k):
    """Return 1 if any of the top-k chunks contains
    the complete gold evidence, otherwise return 0."""

    return int(
        any(
            contains_gold_evidence(hit, question)
            for hit in hits[:k]
        )
    )

def reciprocal_rank(hits, question):
    """Return the reciprocal rank of the first
    chunk containing complete gold evidence."""

    for rank, hit in enumerate(hits, start=1):
        if contains_gold_evidence(hit, question):
            return 1 / rank

    return 0.0

def evidence_coverage(hits, question, k):
    """Calculate the fraction of gold evidence
    covered by the combined top-k chunks."""

    gold_start = question["gold_start"]
    gold_end = question["gold_end"]

    gold_length = gold_end - gold_start

    if gold_length <= 0:
        raise ValueError("Invalid gold evidence span")

    covered_positions = set()

    for hit in hits[:k]:

        if hit["source"] != question["source"]:
            continue

        overlap_start = max(hit["start"], gold_start)
        overlap_end = min(hit["end"], gold_end)

        if overlap_start < overlap_end:
            covered_positions.update(
                range(overlap_start, overlap_end)
            )

    return len(covered_positions) / gold_length