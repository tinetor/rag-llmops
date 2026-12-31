import argparse
import json
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient, models


from rag_llmops.config import load_config
from rag_llmops.embeddings import load_embedding_model

from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.llms import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores.utils import metadata_dict_to_node
from llama_index.core.vector_stores import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.vector_stores.qdrant.base import (
    DEFAULT_DENSE_VECTOR_NAME,
    DEFAULT_SPARSE_VECTOR_NAME,
)

from rag_llmops import sparse as bm25


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def resolve_qdrant_location(index_config: dict) -> str:
    """Server URL when `index.url` is set (Docker), local folder otherwise."""
    return index_config.get("url") or index_config["persist_dir"] + "_qdrant"


def create_qdrant_client(qdrant_location: str) -> QdrantClient:
    """Connect to a Qdrant server (http/https URL) or open local storage."""
    if qdrant_location.startswith(("http://", "https://")):
        return QdrantClient(url=qdrant_location)
    Path(qdrant_location).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=qdrant_location)


@lru_cache(maxsize=None)
def get_client(qdrant_location: str) -> QdrantClient:
    """Return one shared client per Qdrant location."""
    return create_qdrant_client(qdrant_location)


def load_index(
    qdrant_location: str,
    collection_name: str,
    embed_model,
) -> VectorStoreIndex:
    """Load the existing Qdrant collection as a LlamaIndex index."""
    Settings.llm = MockLLM()
    client = get_client(qdrant_location)

    # The Qdrant vector store detects the collection's vector format when it is
    # created. Built before the collection exists, it guesses a format that may
    # not match what ingestion writes, and every query then fails. Fail fast
    # instead: the orchestrator restarts the app until ingestion has run.
    if not client.collection_exists(collection_name):
        raise RuntimeError(
            f"Qdrant collection '{collection_name}' not found at "
            f"{qdrant_location}. Run the ingestion job first."
        )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
    )

    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embed_model,
    )


# ---------------------------------------------------------------------------
# Stage 1: automatic chapter routing
# ---------------------------------------------------------------------------

def route_chapters(
    index: VectorStoreIndex,
    query: str,
    top_n: int = 2,
    pool: int = 30,
) -> list[tuple[str, float]]:
    """Rank chapters using the best dense-retrieval score per chapter."""
    retriever = index.as_retriever(similarity_top_k=pool)

    best: dict[str, float] = {}

    for result in retriever.retrieve(query):
        chapter = result.node.metadata.get("chapter")

        if chapter is None:
            continue

        chapter = str(chapter)
        score = result.score or 0.0
        best[chapter] = max(
            best.get(chapter, float("-inf")),
            score,
        )

    ranked = sorted(
        best.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    return ranked[:top_n]


# ---------------------------------------------------------------------------
# Stage 2: filtered retrieval
# ---------------------------------------------------------------------------

def normalize_chapters(
    chapter: str | list[str] | None,
) -> list[str] | None:
    if chapter is None:
        return None

    if isinstance(chapter, str):
        return [chapter]

    return [str(value) for value in chapter] or None


def build_filters(
    chapters: list[str] | None,
) -> MetadataFilters | None:
    if not chapters:
        return None

    return MetadataFilters(
        filters=[
            MetadataFilter(
                key="chapter",
                value=chapters,
                operator=FilterOperator.IN,
            )
        ]
    )


def load_nodes(
    client: QdrantClient,
    collection_name: str,
    chapters: list[str] | None = None,
) -> list[TextNode]:
    """Load nodes from Qdrant for BM25 retrieval."""
    scroll_filter = None

    if chapters:
        scroll_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="chapter",
                    match=models.MatchAny(any=chapters),
                )
            ]
        )

    nodes: list[TextNode] = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=scroll_filter,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            node_data = (point.payload or {}).get("_node_content")

            if not node_data:
                continue

            if isinstance(node_data, str):
                node_data = json.loads(node_data)

            nodes.append(TextNode.from_dict(node_data))

        if offset is None:
            break

    return nodes


def has_sparse_vectors(client: QdrantClient, collection_name: str) -> bool:
    config = client.get_collection(collection_name).config.params
    return DEFAULT_SPARSE_VECTOR_NAME in (config.sparse_vectors or {})


class QdrantHybridRetriever:
    """Dense + BM25 in one Qdrant query, fused by Qdrant with RRF.

    Needs a collection built with sparse vectors (index.sparse: true). Same
    interface as LlamaIndex retrievers: retrieve(query) -> [NodeWithScore].
    """

    def __init__(self, client, collection_name, embed_model, k, candidate_k,
                 chapters=None):
        self.client = client
        self.collection_name = collection_name
        self.embed_model = embed_model
        self.k = k
        self.pool = max(candidate_k, k)
        self.filter = (
            models.Filter(must=[models.FieldCondition(
                key="chapter", match=models.MatchAny(any=chapters),
            )])
            if chapters else None
        )

    def retrieve(self, query: str) -> list[NodeWithScore]:
        prefetch = [models.Prefetch(
            query=self.embed_model.get_query_embedding(query),
            using=DEFAULT_DENSE_VECTOR_NAME,
            filter=self.filter,
            limit=self.pool,
        )]

        indices, values = bm25.encode_query(query)
        if indices:  # a query made only of stopwords has no sparse terms
            prefetch.append(models.Prefetch(
                query=models.SparseVector(indices=indices, values=values),
                using=DEFAULT_SPARSE_VECTOR_NAME,
                filter=self.filter,
                limit=self.pool,
            ))

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=self.k,
            with_payload=True,
        )

        return [
            NodeWithScore(
                node=metadata_dict_to_node(point.payload, text=point.payload.get("text")),
                score=point.score,
            )
            for point in response.points
        ]


def build_retriever(
    index: VectorStoreIndex,
    qdrant_location: str,
    collection_name: str,
    k: int,
    mode: str,
    candidate_k: int,
    chapter: str | list[str] | None = None,
):
    """Build retrieval, optionally filtering by chapter.

    dense          vector search only
    hybrid         vector search + BM25 built in Python from the chapters'
                   chunks on every call, fused with RRF
    qdrant_hybrid  vector search + BM25 sparse vectors, both run and fused
                   (RRF) inside Qdrant; needs index.sparse: true at ingestion
    """
    if mode not in ("dense", "hybrid", "qdrant_hybrid"):
        raise ValueError(
            "mode must be 'dense', 'hybrid' or 'qdrant_hybrid'."
        )

    chapters = normalize_chapters(chapter)
    filters = build_filters(chapters)

    if mode == "qdrant_hybrid":
        client = get_client(qdrant_location)
        if not has_sparse_vectors(client, collection_name):
            raise ValueError(
                f"Collection '{collection_name}' has no sparse vectors. "
                "Set index.sparse: true and run the ingestion job again."
            )
        return QdrantHybridRetriever(
            client=client,
            collection_name=collection_name,
            embed_model=index._embed_model,
            k=k,
            candidate_k=candidate_k,
            chapters=chapters,
        )

    if mode == "dense":
        return index.as_retriever(
            similarity_top_k=k,
            filters=filters,
        )

    nodes = load_nodes(
        get_client(qdrant_location),
        collection_name,
        chapters,
    )

    if not nodes:
        raise ValueError(
            f"No text nodes found for chapters={chapters!r}."
        )

    pool = max(candidate_k, k)

    vector_retriever = index.as_retriever(
        similarity_top_k=pool,
        filters=filters,
    )

    bm25_retriever = BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=min(pool, len(nodes)),
    )

    return QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        similarity_top_k=k,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=False,
    )


# ---------------------------------------------------------------------------
# Backward-compatible public function
# ---------------------------------------------------------------------------

def load_retriever(
    qdrant_location: str,
    collection_name: str,
    embed_model,
    k: int,
    mode: str,
    candidate_k: int,
    chapter: str | None = None,
):
    """
    Preserve the original load_retriever interface.

    By default, retrieval is global or restricted to the manually supplied
    chapter. Automatic routing is handled separately by the CLI.
    """
    index = load_index(
        qdrant_location=qdrant_location,
        collection_name=collection_name,
        embed_model=embed_model,
    )

    return build_retriever(
        index=index,
        qdrant_location=qdrant_location,
        collection_name=collection_name,
        k=k,
        mode=mode,
        candidate_k=candidate_k,
        chapter=chapter,
    )


def whole_articles(
    client: QdrantClient,
    collection_name: str,
    passages: list[dict],
) -> list[dict]:
    """Replace retrieved chunks with the whole articles they belong to.

    One passage per article, its chunks in text order with the overlap
    between them removed. Articles keep the order of their best chunk.
    """
    articles = []
    for passage in passages:
        if passage.get("article") is not None and passage["article"] not in articles:
            articles.append(passage["article"])
    if not articles:
        return passages

    points, offset = [], None
    while True:
        batch, offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=models.Filter(must=[models.FieldCondition(
                key="article", match=models.MatchAny(any=articles),
            )]),
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(batch)
        if offset is None:
            break

    chunks = {}
    for point in points:
        node_data = (point.payload or {}).get("_node_content")
        if not node_data:
            continue
        if isinstance(node_data, str):
            node_data = json.loads(node_data)
        node = TextNode.from_dict(node_data)
        chunks.setdefault(node.metadata.get("article"), []).append(node)

    output = []
    for article in articles:
        best = next(p for p in passages if p.get("article") == article)
        text, end = "", None
        # With the "article" chunking strategy, offsets count from the start
        # of the article, so they give the text order and the overlap.
        for node in sorted(chunks.get(article, []), key=lambda n: n.start_char_idx or 0):
            piece = node.get_content()
            start = node.start_char_idx
            if end is not None and start is not None and start < end:
                piece = piece[end - start:]
            elif text:
                piece = "\n" + piece
            text += piece
            if node.end_char_idx is not None:
                end = max(end or 0, node.end_char_idx)
        output.append({**best, "text": text.strip() or best["text"]})

    return output


def retrieve( retriever,query: str) -> list[dict]:
    """Return retrieved text and metadata."""
    output = []

    for result in retriever.retrieve(query):
        node = result.node
        metadata = node.metadata or {}

        output.append(
            {
                "text": node.get_content(),
                "article": metadata.get("article"),
                "article_title": metadata.get("article_title"),
                "chapter": metadata.get("chapter"),
                "chapter_title": metadata.get("chapter_title"),
                "score": result.score,
            }
        )

    return output


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run retrieval against the Qdrant index."
    )

    parser.add_argument(
        "--query",
        type=str,
        default="What are the prohibited AI practices?",
    )
    parser.add_argument(
        "--mode",
        choices=["dense", "hybrid", "qdrant_hybrid"],
        default=None,
    )
    parser.add_argument(
        "--chapter",
        nargs="+",
        default=None,
        help="Manual chapter filter, e.g. --chapter III.",
    )
    parser.add_argument(
        "--route",
        action="store_true",
        help="Automatically select chapters before retrieval.",
    )
    parser.add_argument(
        "--top-chapters",
        type=int,
        default=2,
        help="Number of chapters to select during routing.",
    )
    parser.add_argument(
        "--route-pool",
        type=int,
        default=30,
        help="Number of global dense results used for chapter routing.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Print full chunk text.",
    )

    args = parser.parse_args()

    if args.route and args.chapter:
        parser.error("Use either --route or --chapter, not both.")

    if args.top_chapters < 1 or args.route_pool < 1:
        parser.error("--top-chapters and --route-pool must be positive.")

    config = load_config()

    mode = args.mode or config["retrieval"]["mode"]
    top_k = (
        args.top_k
        if args.top_k is not None
        else config["retrieval"]["top_k"]
    )

    qdrant_location = resolve_qdrant_location(config["index"])
    collection_name = config["index"]["collection_name"]

    routed = None
    chapters = args.chapter
    results = []

    try:
        index = load_index(
            qdrant_location=qdrant_location,
            collection_name=collection_name,
            embed_model=load_embedding_model(config["embedding"]),
        )

        if args.route:
            routed = route_chapters(
                index=index,
                query=args.query,
                top_n=args.top_chapters,
                pool=args.route_pool,
            )
            chapters = [chapter for chapter, _ in routed]

            if not chapters:
                raise ValueError(
                    "Chapter routing did not find any chapters. "
                    "Try increasing --route-pool."
                )

        retriever = build_retriever(
            index=index,
            qdrant_location=qdrant_location,
            collection_name=collection_name,
            k=top_k,
            mode=mode,
            candidate_k=config["retrieval"]["candidate_k"],
            chapter=chapters,
        )

        results = retrieve(retriever,args.query)

    finally:
        client = get_client(qdrant_location)
        client.close()
        get_client.cache_clear()

    print(f"\nQuery: {args.query}")
    print(f"Mode: {mode}")

    if routed is not None:
        print(
            "Routed chapters: "
            + ", ".join(
                f"{chapter} ({score:.3f})"
                for chapter, score in routed
            )
        )
    else:
        print(f"Chapter filter: {chapters or 'None'}")

    print(f"Results: {len(results)}")

    for i, result in enumerate(results, start=1):
        text = (
            result["text"]
            if args.full
            else result["text"][:500]
        )

        print(f"\n--- Result {i} ---")
        print(f"Chapter: {result['chapter']}")
        print(f"Article: {result['article']}")
        print(f"Chapter title: {result['chapter_title']}")
        print(f"Score: {result['score']}")
        print(text)


if __name__ == "__main__":
    main()