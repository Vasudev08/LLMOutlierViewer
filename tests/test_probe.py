import numpy as np
import pytest

from llmoutlierviewer.probe import (
    assign_splits,
    looks_like_prose,
    position_counts,
    sample_windows,
)


def test_sample_windows_skips_short_docs_and_stays_in_bounds():
    rng = np.random.default_rng(0)
    docs = [list(range(n)) for n in (5, 20, 3, 50, 12, 10, 100)]
    picked = sample_windows(docs, n=4, seq_len=10, rng=rng)
    assert len(picked) == len({d for d, _ in picked}) == 4  # one window per document
    for d, start in picked:
        assert len(docs[d]) >= 10
        assert 0 <= start <= len(docs[d]) - 10


def test_sample_windows_uses_random_offsets():
    rng = np.random.default_rng(1)
    docs = [list(range(1000)) for _ in range(50)]
    starts = [s for _, s in sample_windows(docs, n=50, seq_len=10, rng=rng)]
    assert len(set(starts)) > 40  # not always the document start


def test_sample_windows_errors_when_too_few_long_docs():
    with pytest.raises(ValueError, match="only 1 documents"):
        sample_windows([[0] * 3, [0] * 20], n=2, seq_len=10, rng=np.random.default_rng(0))


def test_assign_splits_puts_display_rows_first():
    rng = np.random.default_rng(0)
    is_display = [i % 5 == 0 for i in range(40)]
    eval_rows, calib_rows = assign_splits(is_display, n_calib=10, n_display=3, rng=rng)
    assert len(calib_rows) == 10 and len(eval_rows) == 30
    assert sorted(eval_rows + calib_rows) == list(range(40))  # every row used exactly once
    assert all(is_display[r] for r in eval_rows[:3])


def test_assign_splits_errors_without_enough_prose():
    with pytest.raises(ValueError, match="look like prose"):
        assign_splits([True, False, False], n_calib=1, n_display=2, rng=np.random.default_rng(0))


def test_looks_like_prose():
    prose = (
        "The river runs through the old town, past the market and the church. "
        "In spring it often floods the lower streets, and the people who live there "
        "have learned to keep their boats ready near the front door."
    )
    assert looks_like_prose(prose)
    assert not looks_like_prose("def f(x):\n    return {'a': x}\n" * 10)
    assert not looks_like_prose("Table 3: 12.5, 13.1, 14.7, 15.2, 16.8, 17.3, 18.9 " * 6)
    assert not looks_like_prose("too short")
    german = (
        "Für diese Werte nimmt man die Formeln von Seite siebzehn und rechnet die erwartete "
        "Anzahl aus. Danach vergleicht man das Ergebnis mit den beobachteten Häufigkeiten "
        "und prüft, ob die Abweichung groß genug ist, um die Hypothese abzulehnen."
    )
    assert not looks_like_prose(german)
    listing = "Testimonials\n\nLouis B\n\nGreat service and a lovely ring\n\nAnna K\n\n" * 4
    assert not looks_like_prose(listing)


def test_position_counts():
    class Tok:
        def __call__(self, text):
            return {"input_ids": {"\n": [1], ",": [2], " the": [3], ".": [4]}[text]}

    eval_ids = np.array([[1, 2, 1, 3], [3, 1, 1, 0], [1, 0, 0, 2]])
    counts = position_counts(eval_ids, Tok())
    assert counts[repr("\n")] == {"pos0": 2, "later": 3}
    assert counts[repr(",")] == {"pos0": 0, "later": 2}
    assert counts[repr(".")] == {"pos0": 0, "later": 0}
