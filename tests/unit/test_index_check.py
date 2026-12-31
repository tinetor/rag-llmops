"""index_check: does the collection match what retrieval needs?"""

from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import TextNode

from rag_llmops.index_check import index_state
from rag_llmops.indexing import build_index
from rag_llmops.retrieval import get_client


def config(location, sparse, mode="qdrant_hybrid"):
    return {
        "index": {"path": location, "collection_name": "c", "sparse": sparse},
        "retrieval": {"mode": mode},
    }


def build(location, sparse):
    node = TextNode(text="Providers shall report serious incidents.",
                    metadata={"chapter": "IX", "article": 73})
    build_index([node], MockEmbedding(embed_dim=8), qdrant_location=location,
                collection_name="c", sparse=sparse)


def test_missing(tmp_path):
    location = str(tmp_path / "q")
    assert index_state(config(location, True), get_client(location)) == "missing"


def test_outdated_when_sparse_is_needed_but_absent(tmp_path):
    location = str(tmp_path / "q")
    build(location, sparse=False)
    client = get_client(location)
    assert index_state(config(location, True), client) == "outdated"
    # A dense-only setup is fine with the same collection.
    assert index_state(config(location, False, mode="hybrid"), client) == "ok"


def test_ok_with_sparse_vectors(tmp_path):
    location = str(tmp_path / "q")
    build(location, sparse=True)
    assert index_state(config(location, True), get_client(location)) == "ok"
