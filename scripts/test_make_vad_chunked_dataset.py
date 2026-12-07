"""Cut choice of make_vad_chunked_dataset.py.

Run with: python -m pytest scripts/test_make_vad_chunked_dataset.py
"""

import make_vad_chunked_dataset as mk


def test_fewest_chunks_then_longest_pauses():
    # A 50-unit recording, chunks shorter than 30: two chunks are enough. The cut at
    # 25 has the longest pause of those that make two chunks; the one at 10 would
    # need a third chunk.
    candidates = [(10, 9), (22, 1), (25, 5), (28, 2)]
    assert mk.best_cuts(candidates, 50, 30) == [(0, 0), (25, 5), (50, 0)]


def test_chunks_are_strictly_shorter_than_the_limit():
    assert mk.best_cuts([(30, 5)], 60, 30) is None
    assert mk.best_cuts([(29, 5), (30, 1)], 60, 30) is None
    assert mk.best_cuts([(29, 5), (40, 1)], 60, 30) == [(0, 0), (29, 5), (40, 1), (60, 0)]


def test_no_cut_needed():
    assert mk.best_cuts([(10, 5)], 20, 30) == [(0, 0), (20, 0)]
