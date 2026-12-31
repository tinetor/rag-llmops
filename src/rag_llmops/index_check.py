"""Does the vector index match the configuration?

    ok        the collection exists and has what retrieval needs
    missing   no collection: the ingestion job has not run
    outdated  the configuration needs BM25 sparse vectors the collection
              does not have (it was built before index.sparse was enabled)

scripts/deploy.sh runs this inside the app image and rebuilds the index when
the answer is not "ok", so a new host or a changed setting never needs a
manual ingestion step.
"""

from rag_llmops.config import load_config
from rag_llmops.retrieval import (
    create_qdrant_client,
    has_sparse_vectors,
    resolve_qdrant_location,
)


def needs_sparse(config: dict) -> bool:
    return bool(config["index"].get("sparse")) or (
        config["retrieval"].get("mode") == "qdrant_hybrid"
    )


def index_state(config: dict, client=None) -> str:
    index = config["index"]
    client = client or create_qdrant_client(resolve_qdrant_location(index))
    name = index["collection_name"]

    if not client.collection_exists(name):
        return "missing"
    if needs_sparse(config) and not has_sparse_vectors(client, name):
        return "outdated"
    return "ok"


if __name__ == "__main__":
    print(index_state(load_config()))
