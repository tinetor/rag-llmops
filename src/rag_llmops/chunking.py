import re

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter


ARTICLE_RE = re.compile(
    r"(?m)^[ \t]*Article[ \t]+(\d+)[ \t]*\r?$"
)

ANNEX_RE = re.compile(
    r"(?mi)^[ \t]*ANNEX[ \t]+[IVXLCDM]+[ \t]*$"
)

# "CHAPTER II" on one line, the chapter title on the next
# (blank lines between them are tolerated).
CHAPTER_RE = re.compile(
    r"(?m)^[ \t]*CHAPTER[ \t]+([IVXLCDM]+)[ \t]*\r?\n"
    r"(?:[ \t]*\r?\n)*"
    r"[ \t]*([^\r\n]+?)[ \t]*\r?$"
)


def _build_full_text(raw_docs: list) -> tuple[str, list[dict]]:
    """Join page texts and track each page's global character offsets."""
    parts = []
    page_ranges = []
    offset = 0

    for doc in raw_docs:
        page_text = doc.text or ""

        if parts:
            parts.append("\n")
            offset += 1

        start = offset
        parts.append(page_text)
        offset += len(page_text)

        page_ranges.append({
            "start": start,
            "end": offset,
            "metadata": dict(doc.metadata),
        })

    return "".join(parts), page_ranges


def _article_matches(text: str):
    """Find article headings and identify where annexes begin."""
    annex_match = ANNEX_RE.search(text)
    article_text = text[:annex_match.start()] if annex_match else text

    return article_text, list(ARTICLE_RE.finditer(article_text)), (
        annex_match.start() if annex_match else len(text)
    )


# Page header and footer lines of the Official Journal that can sit between
# an article heading and its title when the heading ends a page.
_PAGE_NOISE_RE = re.compile(r"^(EN )?OJ L, \d|^ELI: |^\d{1,3}/\d{1,3}$")
_BODY_START_RE = re.compile(r"^(\d+\.|\([a-z]+\)|SECTION|CHAPTER)")


def _article_titles(article_text: str, article_matches: list) -> dict:
    """Map each article number to its title (the line after "Article N").

    Chunks that start mid-article lose the heading, so the title is kept as
    metadata: it states what the article covers and whom it applies to
    (e.g. Article 100 covers fines on Union institutions only).
    """
    titles = {}

    for i, match in enumerate(article_matches):
        end = (
            article_matches[i + 1].start()
            if i + 1 < len(article_matches)
            else len(article_text)
        )
        lines = [
            line.strip()
            for line in article_text[match.end():end].splitlines()
        ]
        lines = [
            line for line in lines
            if line and not _PAGE_NOISE_RE.match(line)
        ]
        if not lines:
            continue

        title = lines[0]
        # A long title can wrap onto a second line that starts in lowercase.
        for line in lines[1:3]:
            if (
                _BODY_START_RE.match(line)
                or not line[:1].islower()
                or title.endswith(".")
            ):
                break
            title += " " + line

        titles[int(match.group(1))] = title.rstrip("`'’ ")

    return titles


def _chapter_matches(text: str, article_text_end: int) -> list:
    """Find chapter headings (only before the annexes)."""
    return list(CHAPTER_RE.finditer(text[:article_text_end]))


def _metadata_for_range(
    start: int,
    end: int,
    page_ranges: list[dict],
    article_matches: list,
    chapter_matches: list,
    article_text_end: int,
) -> dict:
    """Map a chunk's global character range to pages, chapter and article."""
    overlapping = [
        page for page in page_ranges
        if page["start"] < end and page["end"] > start
    ]

    metadata = dict(overlapping[0]["metadata"]) if overlapping else {}

    if overlapping:
        first_page = overlapping[0]["metadata"].get("page_label")
        last_page = overlapping[-1]["metadata"].get("page_label")

        metadata["page_label"] = first_page
        metadata["page_start"] = first_page
        metadata["page_end"] = last_page

    # Chunks beginning in the annexes must not inherit Article 113
    # nor the last chapter.
    if start >= article_text_end:
        metadata["article"] = None
        metadata["chapter"] = None
        metadata["chapter_title"] = None
    else:
        preceding_articles = [
            match for match in article_matches
            if match.start() <= start
        ]
        metadata["article"] = (
            int(preceding_articles[-1].group(1))
            if preceding_articles else None
        )

        preceding_chapters = [
            match for match in chapter_matches
            if match.start() <= start
        ]
        if preceding_chapters:
            metadata["chapter"] = preceding_chapters[-1].group(1)
            metadata["chapter_title"] = preceding_chapters[-1].group(2)
        else:
            metadata["chapter"] = None
            metadata["chapter_title"] = None

    return metadata


def _split_by_sentence(
    raw_docs: list,
    chunk_size: int,
    overlap_ratio: float,
    include_preamble: bool = False,
) -> list:
    """Split each source page, preserving its original page boundaries."""
    full_text, page_ranges = _build_full_text(raw_docs)
    article_text, article_matches, article_text_end = _article_matches(
        full_text
    )
    chapter_matches = _chapter_matches(full_text, article_text_end)
    titles = _article_titles(article_text, article_matches)

    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=int(chunk_size * overlap_ratio),
    )

    # Text before the first article heading is the preamble (citations and
    # recitals). Unless it is requested, it is cut out before splitting, so
    # both strategies index the same body of text.
    body_start = (
        article_matches[0].start()
        if article_matches and not include_preamble
        else 0
    )

    nodes = []

    for page, page_range in zip(raw_docs, page_ranges):
        if page_range["end"] <= body_start:
            continue

        page_start = page_range["start"]

        if page_start < body_start:
            # The page where the preamble ends: keep only the body part.
            cut = body_start - page_start
            page = Document(
                text=(page.text or "")[cut:],
                metadata=dict(page.metadata),
            )
            page_start = body_start

        page_nodes = splitter.get_nodes_from_documents([page])

        for node in page_nodes:
            local_start = (
                node.start_char_idx
                if node.start_char_idx is not None
                else 0
            )
            local_end = (
                node.end_char_idx
                if node.end_char_idx is not None
                else len(node.text)
            )

            global_start = page_start + local_start
            global_end = page_start + local_end

            metadata = _metadata_for_range(
                global_start,
                global_end,
                page_ranges,
                article_matches,
                chapter_matches,
                article_text_end,
            )

            node.metadata.update(metadata)
            node.metadata["article_title"] = titles.get(
                node.metadata.get("article")
            )
            node.excluded_embed_metadata_keys = list(node.metadata.keys())
            nodes.append(node)

    return nodes


def _split_by_article(
    raw_docs: list,
    chunk_size: int,
    overlap_ratio: float,
    include_preamble: bool = False,
) -> list:
    """Split each article (and the preamble, if requested) into segments."""
    full_text, page_ranges = _build_full_text(raw_docs)
    article_text, article_matches, article_text_end = _article_matches(
        full_text
    )
    chapter_matches = _chapter_matches(full_text, article_text_end)
    titles = _article_titles(article_text, article_matches)

    if not article_matches:
        raise ValueError("No article headings detected. Check ARTICLE_RE.")

    segments = []
    first_start = article_matches[0].start()

    # The preamble (citations and recitals) is not binding and has no
    # article or chapter. It is left out unless explicitly requested.
    if include_preamble and article_text[:first_start].strip():
        segments.append({
            "start": 0,
            "end": first_start,
            "article": None,
        })

    for i, match in enumerate(article_matches):
        start = match.start()
        next_article_start = (
            article_matches[i + 1].start()
            if i + 1 < len(article_matches)
            else len(article_text)
        )

        # A chapter heading sits right before the first article of the
        # chapter; cut the segment there so the heading does not pollute
        # the previous article's chunk.
        chapter_in_between = [
            chapter.start() for chapter in chapter_matches
            if start < chapter.start() < next_article_start
        ]
        end = (
            min(chapter_in_between)
            if chapter_in_between
            else next_article_start
        )

        if article_text[start:end].strip():
            segments.append({
                "start": start,
                "end": end,
                "article": int(match.group(1)),
            })

    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=int(chunk_size * overlap_ratio),
    )

    nodes = []

    for segment in segments:
        start = segment["start"]
        end = segment["end"]
        original_segment = article_text[start:end]
        segment_text = original_segment.strip()

        leading_whitespace = (
            len(original_segment) - len(original_segment.lstrip())
        )
        document_start = start + leading_whitespace

        doc = Document(
            text=segment_text,
            metadata={"article": segment["article"]},
        )
        doc.excluded_embed_metadata_keys = ["article"]

        for node in splitter.get_nodes_from_documents([doc]):
            local_start = (
                node.start_char_idx
                if node.start_char_idx is not None
                else 0
            )
            local_end = (
                node.end_char_idx
                if node.end_char_idx is not None
                else len(node.text)
            )

            global_start = document_start + local_start
            global_end = document_start + local_end

            metadata = _metadata_for_range(
                global_start,
                global_end,
                page_ranges,
                article_matches,
                chapter_matches,
                article_text_end,
            )

            node.metadata.update(metadata)
            node.metadata["article_title"] = titles.get(
                node.metadata.get("article")
            )
            node.excluded_embed_metadata_keys = list(node.metadata.keys())
            nodes.append(node)

    return nodes


def chunking(
    raw_text: list,
    chunk_size: int = 1500,
    overlap_ratio: float = 0.1,
    strategy: str = "sentence",
    include_preamble: bool = False,
) -> list:
    """Split documents using sentence or article-aware chunking.

    The preamble (citations and recitals) is excluded unless
    include_preamble is True.
    """
    if not 0 <= overlap_ratio < 1:
        raise ValueError("overlap_ratio must be between 0 and 1.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    if strategy == "sentence":
        return _split_by_sentence(
            raw_text,
            chunk_size=chunk_size,
            overlap_ratio=overlap_ratio,
            include_preamble=include_preamble,
        )

    if strategy == "article":
        return _split_by_article(
            raw_text,
            chunk_size=chunk_size,
            overlap_ratio=overlap_ratio,
            include_preamble=include_preamble,
        )

    raise ValueError("Use 'sentence' or 'article'.")


if __name__ == "__main__":
    from rag_llmops.config import load_config
    from rag_llmops.load_pdf import load_pdf

    config = load_config()
    docs = load_pdf(config["data"]["pdf_path"])

    for strategy in ("sentence", "article"):
        chunks = chunking(
            docs,
            chunk_size=config["chunking"]["chunk_size"],
            overlap_ratio=config["chunking"]["overlap_ratio"],
            strategy=strategy,
        )

        print(f"\nStrategy: {strategy}")
        print(f"Chunks generated: {len(chunks)}")

        shown = 0
        for i, chunk in enumerate(chunks):
            if chunk.metadata.get("article") is not None:
                print(
                    f"[{i}] chapter={chunk.metadata.get('chapter')} "
                    f"({chunk.metadata.get('chapter_title')}) | "
                    f"article={chunk.metadata.get('article')} | "
                    f"page={chunk.metadata.get('page_label')} | "
                    f"text={chunk.text[:100]!r}"
                )
                shown += 1

                if shown == 5:
                    break
