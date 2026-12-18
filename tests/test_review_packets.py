"""The judge sees sanitized paper fields only."""

from __future__ import annotations

import pytest

from scripts.judging.review_packets import _display_byline, render_author_pair_package, sanitize_paper_item

pytestmark = pytest.mark.tooling


def test_consortium_byline_keeps_author_neighborhood_and_marks_gaps() -> None:
    # A source with gaps in positions must still show the right coauthors.
    authors = [(2 * i, f"Name {i}") for i in range(1000)]
    shown = _display_byline(authors, 500)
    assert len(shown) < 40
    assert shown[0] == "Name 0" and shown[-1] == "Name 999"
    index = shown.index("Name 250")
    assert shown[index - 1 : index + 2] == ["Name 249", "Name 250", "Name 251"]
    assert sum("omitted" in text for text in shown) == 2
    assert _display_byline(authors[:20], 8) == [name for _, name in authors[:20]]


def test_render_scrubs_ids_emails_orcids_and_placeholder_years() -> None:
    paper = sanitize_paper_item(
        {
            "signature_id": "visibleq:s1",
            "paper_id": "visiblep:p1",
            "title": "Study visibleq:s1 contact a@b.edu",
            "abstract": "Abstract of visiblep:p1 ORCID 000000021694233X",
            "authors": [{"author_name": "Alice", "author_id": "private"}],
            "year": " 1800 ",
            "model_score": 0.9,
        }
    )
    assert paper["year"] is None
    # The dataset's marker for a withheld abstract is not shown as if it were one.
    target = sanitize_paper_item({"year": 1801, "title": "Target", "abstract": "Has Abstract"})
    body = render_author_pair_package([(paper, [target])], private_ids={"visibleq:s1", "visiblep:p1"})
    assert all(text in body for text in ("Study", "Alice", "Target", "1801", "## Item 1"))
    assert "Has Abstract" not in body
    assert all(secret not in body for secret in ("visible", "a@b.edu", "000000021694233X", "private", "1800", "0.9"))


@pytest.mark.parametrize(
    "unsafe",
    [
        {"model_score": 0.9},
        {"authors": [{"author_id": "private"}]},
        {"abstract": "Contact foo [at] bar [dot] edu"},
        {"title": "0000000218250097"},
        {"year": 1800},
    ],
)
def test_render_rejects_unsafe_fields_even_if_sanitizing_was_skipped(unsafe: dict) -> None:
    with pytest.raises(ValueError):
        render_author_pair_package([({"title": "Query"}, [unsafe])], private_ids=set())
