"""Tests for the bootstrap intervals and the equal-token-budget selection."""
from src.further_analysis import bootstrap_interval, fill_budget


def word_ends(text):
    """Stand-in tokenizer for tests: one token per word, returning end characters."""
    ends, position = [], 0
    for word in text.split():
        position = text.index(word, position) + len(word)
        ends.append(position)
    return ends


def chunk(text, start):
    """Build a minimal chunk record."""
    return {"text": text, "start": start, "end": start + len(text)}


def test_bootstrap_interval_contains_mean_and_is_repeatable():
    values = [0, 1, 1, 0, 1, 1, 1, 0]
    mean, low, high = bootstrap_interval(values, resamples=500)
    assert low <= mean <= high
    assert bootstrap_interval(values, resamples=500) == (mean, low, high)


def test_bootstrap_interval_of_constant_values_has_no_width():
    assert bootstrap_interval([1, 1, 1], resamples=100) == (1.0, 1.0, 1.0)


def test_fill_budget_uses_exactly_the_budget_and_cuts_the_last_chunk():
    chunks = [chunk("one two three", 0), chunk("four five six", 100)]
    chosen = fill_budget(chunks, 5, word_ends)
    assert sum(len(word_ends(c["text"])) for c in chosen) == 5
    assert chosen[1]["text"] == "four five"
    assert chosen[1]["end"] == 100 + len("four five")


def test_fill_budget_keeps_everything_when_budget_is_large():
    chunks = [chunk("one two", 0)]
    assert fill_budget(chunks, 50, word_ends) == chunks
