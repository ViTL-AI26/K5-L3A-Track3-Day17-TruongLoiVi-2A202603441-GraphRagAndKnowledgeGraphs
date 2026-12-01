"""Part 2a — Chunking.

Two strategies so you can *measure* the difference in the benchmark:

  fixed    - sliding window of N characters (the naive baseline, provided)
  heading  - one chunk per markdown section, prefixed with a breadcrumb
             "Page title > H2 > H3" so a chunk still makes sense out of context (you write it)

Every chunk is a dict:
    {"id": "graph-nexus-features-pdf-export#3", "slug": ..., "title": ..., "section": ...,
     "breadcrumb": "PDF Export > Dependencies", "text": "PDF Export > Dependencies\n\nNone. ..."}
"""
from __future__ import annotations

import re

from .crawl import load_pages

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE = re.compile(r"^```")


def fixed_chunks(page: dict, size: int = 1200, overlap: int = 200) -> list[dict]:
    """Naive baseline: cut the page body every `size` characters with `overlap`."""
    body = page["markdown"]
    out, start, i = [], 0, 0
    while start < len(body):
        text = body[start:start + size]
        out.append(_chunk(page, i, page["title"], text))
        i += 1
        start += size - overlap
    return out


def heading_chunks(page: dict, max_chars: int = 2000) -> list[dict]:
    """One chunk per section, text prefixed with its breadcrumb.

    Rules:
      * A heading line (`## Foo`) starts a new section. Lines inside ``` code fences are
        never headings (code comments often start with '#').
      * The breadcrumb is the page title followed by the *current* H2/H3/... path, e.g.
        "Combos > Arrangements > Lens". The H1 is the page title, do not repeat it.
      * Skip sections whose body (without the breadcrumb) is empty.
      * If a section is longer than `max_chars`, split it on blank lines into pieces of at
        most ~max_chars, each piece keeping the same breadcrumb.
      * Chunk text = breadcrumb + "\\n\\n" + body. Use _chunk() to build the dict.
    """
    chunks: list[dict] = []
    path: list[tuple[int, str]] = []
    body: list[str] = []
    in_code = False

    def emit(breadcrumb: str, lines: list[str]) -> None:
        """Add non-empty body text, splitting oversized sections at blank lines."""
        text = "\n".join(lines).strip()
        if not text:
            return
        body_limit = max(1, max_chars - len(breadcrumb) - 2)

        def split_oversized(part: str) -> list[str]:
            """Prefer paragraph boundaries, but still bound a very long paragraph."""
            if len(part) <= body_limit:
                return [part]
            pieces = []
            remainder = part
            while len(remainder) > body_limit:
                cut = remainder.rfind(" ", 0, body_limit + 1)
                if cut <= 0:
                    cut = body_limit
                pieces.append(remainder[:cut].rstrip())
                remainder = remainder[cut:].lstrip()
            if remainder:
                pieces.append(remainder)
            return pieces

        parts = [piece for paragraph in re.split(r"\n\s*\n", text)
                 for piece in split_oversized(paragraph)]
        current: list[str] = []
        current_len = 0
        for part in parts:
            addition = len(part) + (2 if current else 0)
            if current and current_len + addition > body_limit:
                chunks.append(_chunk(page, len(chunks), breadcrumb,
                                     f"{breadcrumb}\n\n" + "\n\n".join(current)))
                current, current_len = [], 0
            current.append(part)
            current_len += len(part) + (2 if len(current) > 1 else 0)
        if current:
            chunks.append(_chunk(page, len(chunks), breadcrumb,
                                 f"{breadcrumb}\n\n" + "\n\n".join(current)))

    for line in page["markdown"].splitlines():
        if _FENCE.match(line):
            in_code = not in_code

        match = None if in_code else _HEADING.match(line)
        if not match:
            body.append(line)
            continue

        # A heading starts the next section, so everything before it belongs to
        # the previous breadcrumb (including document prose before the first H2).
        breadcrumb = " > ".join([page["title"]] + [text for _, text in path])
        emit(breadcrumb, body)
        body = []

        level, text = len(match.group(1)), match.group(2).strip()
        if level == 1:
            # The page title is supplied separately; do not duplicate H1 in path.
            path = []
        else:
            path = [(old_level, old_text) for old_level, old_text in path if old_level < level]
            path.append((level, text))

    breadcrumb = " > ".join([page["title"]] + [text for _, text in path])
    emit(breadcrumb, body)
    return chunks


def _chunk(page: dict, i: int, breadcrumb: str, text: str) -> dict:
    return {"id": f"{page['slug']}#{i}", "slug": page["slug"], "title": page["title"],
            "section": page.get("section", ""), "breadcrumb": breadcrumb, "text": text}


def build_chunks(strategy: str = "heading", pages: list[dict] | None = None) -> list[dict]:
    pages = pages if pages is not None else load_pages()
    fn = heading_chunks if strategy == "heading" else fixed_chunks
    return [c for p in pages for c in fn(p)]


if __name__ == "__main__":
    for strategy in ("fixed", "heading"):
        chunks = build_chunks(strategy)
        sizes = sorted(len(c["text"]) for c in chunks)
        print(f"{strategy:8s} {len(chunks):5d} chunks, median {sizes[len(sizes) // 2]} chars, max {sizes[-1]}")
    sample = [c for c in build_chunks("heading") if c["slug"].endswith("pdf-export")][:3]
    for c in sample:
        print("\n---", c["id"], "|", c["breadcrumb"], "\n", c["text"][:300])
