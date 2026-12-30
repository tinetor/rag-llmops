"""Each chunk keeps its article's title, and the prompt shows it.

Uses a small synthetic regulation, so no PDF or model is needed.
"""

import pytest
from llama_index.core import Document
from llama_index.core.schema import MetadataMode

from rag_llmops.chunking import chunking
from rag_llmops.prompts import build_prompt


PAGES = [
    "Whereas:\n(1) A recital.\n"
    "CHAPTER XII\nPENALTIES\n"
    "Article 99\nPenalties\n"
    "1. Member States shall lay down rules on penalties.\n"
    "2. Fines may reach EUR 35 000 000.\n",
    # The next heading ends the page: the page header of the following
    # page sits between "Article 100" and its title.
    "Article 100\n",
    "OJ L, 12.7.2024 EN\nELI: http://data.europa.eu/eli/reg/2024/1689/oj 120/144\n"
    "Administrative fines on Union institutions, bodies, offices\n"
    "and agencies\n"
    "1. The European Data Protection Supervisor may impose fines.\n"
    "2. Fines may reach EUR 1 500 000.\n",
]


@pytest.fixture
def docs():
    return [
        Document(text=text, metadata={"page_label": str(i + 1)})
        for i, text in enumerate(PAGES)
    ]


@pytest.mark.parametrize("strategy", ["sentence", "article"])
def test_every_chunk_has_its_article_title(docs, strategy):
    chunks = chunking(docs, chunk_size=200, strategy=strategy)
    titles = {c.metadata["article"]: c.metadata["article_title"] for c in chunks}

    assert titles[99] == "Penalties"
    # Wrapped title, read past the page header.
    assert titles[100] == (
        "Administrative fines on Union institutions, bodies, offices and agencies"
    )


def test_title_is_not_embedded(docs):
    for chunk in chunking(docs, chunk_size=200, strategy="article"):
        assert "article_title" in chunk.excluded_embed_metadata_keys
        embedded = chunk.get_content(metadata_mode=MetadataMode.EMBED)
        assert embedded.strip() == chunk.text.strip()


def test_prompt_shows_title_escaped():
    prompt = build_prompt("q", [
        {"text": "Fines up to EUR 1 500 000.", "article": 100,
         "article_title": 'Fines on "Union" bodies & agencies'},
        {"text": "No title here.", "article": 5},
    ])

    assert 'title="Fines on &quot;Union&quot; bodies &amp; agencies"' in prompt
    assert '<passage source="5">No title here.</passage>' in prompt
