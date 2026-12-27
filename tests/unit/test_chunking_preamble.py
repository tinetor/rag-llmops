"""The preamble (citations and recitals) is left out of the index by default.

Uses a small synthetic regulation, so no PDF or model is needed.
"""

import pytest
from llama_index.core import Document

from rag_llmops.chunking import chunking


PAGES = [
    "Having regard to the Treaty,\n"
    "Whereas:\n"
    "(1) The purpose of this Regulation is to improve the internal market.\n"
    "(2) Social scoring may lead to discriminatory outcomes.\n",
    "(3) This recital ends on the page where the articles begin.\n"
    "HAVE ADOPTED THIS REGULATION:\n"
    "CHAPTER I\n"
    "GENERAL PROVISIONS\n"
    "Article 1\n"
    "Subject matter\n"
    "1. This Regulation lays down harmonised rules.\n",
    "Article 2\n"
    "Scope\n"
    "1. This Regulation applies to providers.\n",
]


@pytest.fixture
def docs():
    return [
        Document(text=text, metadata={"page_label": str(i + 1)})
        for i, text in enumerate(PAGES)
    ]


@pytest.mark.parametrize("strategy", ["sentence", "article"])
def test_preamble_is_excluded_by_default(docs, strategy):
    chunks = chunking(docs, chunk_size=200, strategy=strategy)
    text = " ".join(chunk.text for chunk in chunks)

    assert "Whereas" not in text
    assert "recital" not in text
    assert all(chunk.metadata["article"] is not None for chunk in chunks)
    assert {chunk.metadata["article"] for chunk in chunks} == {1, 2}


@pytest.mark.parametrize("strategy", ["sentence", "article"])
def test_preamble_can_be_included(docs, strategy):
    chunks = chunking(
        docs, chunk_size=200, strategy=strategy, include_preamble=True
    )
    preamble = [c for c in chunks if c.metadata["article"] is None]

    assert preamble
    assert any("Whereas" in c.text for c in preamble)
    assert all(c.metadata["chapter"] is None for c in preamble)


def test_page_metadata_survives_the_cut(docs):
    """Page 2 holds both the end of the preamble and Article 1."""
    chunks = chunking(docs, chunk_size=200, strategy="sentence")
    first = next(c for c in chunks if c.metadata["article"] == 1)

    assert first.metadata["page_start"] == "2"
    assert first.text.lstrip().startswith("Article 1")
