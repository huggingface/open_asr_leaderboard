"""Cut choice of make_vad_chunked_dataset.py.

Run with: python -m pytest scripts/test_make_vad_chunked_dataset.py
"""

import make_vad_chunked_dataset as mk


def edge(position, pause):
    """A short pause, cut once at `position`."""
    return (position, position, pause)


def test_fewest_chunks_then_longest_pauses():
    # A 50-unit recording, chunks shorter than 30: two chunks are enough. The cut at
    # 25 has the longest pause of those that make two chunks; the one at 10 would
    # need a third chunk.
    candidates = [edge(0, 0), edge(10, 9), edge(22, 1), edge(25, 5), edge(28, 2), edge(50, 0)]
    assert mk.best_cuts(candidates, 30, 0) == [(0, 25, 5), (25, 50, 0)]


def test_chunks_are_strictly_shorter_than_the_limit():
    assert mk.best_cuts([edge(0, 0), edge(30, 5), edge(60, 0)], 30, 0) is None
    assert mk.best_cuts([edge(0, 0), edge(29, 5), edge(30, 1), edge(60, 0)], 30, 0) is None
    assert mk.best_cuts([edge(0, 0), edge(29, 5), edge(40, 1), edge(60, 0)], 30, 0) == [
        (0, 29, 5), (29, 40, 1), (40, 60, 0)
    ]


def test_no_cut_needed():
    assert mk.best_cuts([edge(0, 0), edge(10, 5), edge(20, 0)], 30, 0) == [(0, 20, 0)]


def test_long_pause_is_left_out():
    # Speech 0-20 and 60-80, a 40-unit pause: the chunk before ends at 21, the one
    # after starts at 59, and the 38 units between are in no chunk. Without leaving
    # it out the recording could not be cut (no edge would give chunks under 30).
    candidates = [edge(0, 0), (21, 59, 40), edge(80, 0)]
    assert mk.best_cuts(candidates, 30, 0) == [(0, 21, 40), (59, 80, 0)]


def test_short_chunk_avoided_at_the_same_count():
    # 55 units, chunks under 30: two chunks either way. The cut at 3 has the longer
    # pause but leaves a 3-unit chunk; the cut at 27 does not.
    candidates = [edge(0, 0), edge(3, 8), edge(27, 2), edge(55, 0)]
    assert mk.best_cuts(candidates, 30, 5) == [(0, 27, 2), (27, 55, 0)]
    # A short chunk is still better than one more chunk.
    candidates = [edge(0, 0), edge(3, 8), edge(55, 0)]
    assert mk.best_cuts(candidates, 53, 5) == [(0, 3, 8), (3, 55, 0)]


def test_every_cut_pushed_to_a_long_pause():
    # Three chunks shorter than 21 in 50 units: cuts (10, 30) with pauses 1 and 1, or
    # (18, 38) with 0.2 and 1.9 (or 18 and 30). The second sums higher, but its 0.2
    # pause is a worse cut.
    candidates = [edge(0, 0), edge(10, 1), edge(18, 0.2), edge(30, 1), edge(38, 1.9), edge(50, 0)]
    assert mk.best_cuts(candidates, 21, 0) == [(0, 10, 1), (10, 30, 1), (30, 50, 0)]
