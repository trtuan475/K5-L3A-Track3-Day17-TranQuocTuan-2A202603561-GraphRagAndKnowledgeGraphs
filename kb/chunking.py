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
    title = (page.get("title") or "").strip()
    content = page["markdown"]
    lines = content.splitlines()

    chunks: list[dict] = []
    heading_stack: list[tuple[int, str]] = []  # (level, heading_text)
    current_lines: list[str] = []
    in_fence = False
    fence_marker = ""

    # Heading: 1–6 dấu '#' ở đầu dòng; bỏ các dấu '#' đóng ở cuối ("## Foo ##" -> "Foo")
    heading_re = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
    # Dòng mở/đóng code fence: ``` hoặc ~~~ (≥3 ký tự), cho phép thụt đầu dòng
    fence_re = re.compile(r"^\s*(`{3,}|~{3,})")

    def _split_paragraphs_fence_aware(body: str) -> list[str]:
        """Tách body thành các đoạn tại dòng trống, nhưng giữ nguyên vẹn các khối code fence."""
        paragraphs: list[str] = []
        para_lines: list[str] = []
        local_in_fence = False
        local_marker = ""

        for line in body.splitlines():
            f_match = fence_re.match(line)
            if f_match:
                marker = f_match.group(1)
                if not local_in_fence:
                    local_in_fence = True
                    local_marker = marker[0]
                elif marker[0] == local_marker:
                    local_in_fence = False
                    local_marker = ""
                para_lines.append(line)
                continue

            # Chỉ coi dòng trống là ranh giới đoạn khi đang ở ngoài code fence
            if not local_in_fence and not line.strip():
                if para_lines:
                    paragraphs.append("\n".join(para_lines))
                    para_lines = []
            else:
                para_lines.append(line)

        if para_lines:
            paragraphs.append("\n".join(para_lines))

        return paragraphs


    def _split_body(body: str, limit: int) -> list[str]:
        if len(body) <= limit:
            return [body]

        paragraphs = _split_paragraphs_fence_aware(body)
        pieces: list[str] = []
        buf: list[str] = []
        buf_len = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            added_len = len(para) if not buf else len(para) + 2  # +2 for "\n\n"
            if buf and buf_len + added_len > limit:
                pieces.append("\n\n".join(buf))
                buf = [para]
                buf_len = len(para)
            else:
                buf.append(para)
                buf_len += added_len

        if buf:
            pieces.append("\n\n".join(buf))
        return pieces

    def _flush() -> None:
        nonlocal current_lines
        body = "\n".join(current_lines).strip()
        current_lines = []
        if not body:
            return

        path_parts = [title] if title else []
        path_parts.extend(h_text for _, h_text in heading_stack)
        breadcrumb = " > ".join(path_parts)

        # Reserve space for breadcrumb + "\n\n" if breadcrumb exists
        prefix = f"{breadcrumb}\n\n" if breadcrumb else ""
        body_limit = max(200, max_chars - len(prefix))

        for piece in _split_body(body, body_limit):
            text = f"{prefix}{piece}" if prefix else piece
            chunks.append(_chunk(page, len(chunks), breadcrumb, text))

    for line in lines:
        # Track code fences (``` or ~~~)
        fence_match = fence_re.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker[0]
            elif marker[0] == fence_marker:
                in_fence = False
                fence_marker = ""
            current_lines.append(line)
            continue

        if not in_fence:
            h_match = heading_re.match(line)
            if h_match:
                level = len(h_match.group(1))
                h_text = h_match.group(2).strip()

                # Flush previous section before updating heading path
                _flush()

                if level == 1:
                    # H1 represents page title; use it if title wasn't set and reset sub-headings
                    if not title:
                        title = h_text
                    heading_stack.clear()
                else:
                    # Pop headings at the same or deeper level (e.g., H3 -> H2 pops H3)
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, h_text))
                continue

        current_lines.append(line)

    _flush()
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
