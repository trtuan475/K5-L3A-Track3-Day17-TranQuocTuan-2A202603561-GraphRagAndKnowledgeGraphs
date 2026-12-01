"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6
# Tên sản phẩm xuất hiện trong gần như mọi câu hỏi: seed theo nó chỉ kéo về các trang điều hướng chung
SEED_STOPLIST = {"nexus", "graph nexus", "graphnexus", "nexus timeline"}


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    q_norm = re.sub(r"\s+", " ", question.lower()).strip()

    # Gom node theo nhãn chuẩn hoá (một nhãn có thể ứng với cả sym: và ent:)
    by_label: dict[str, list[str]] = {}
    for n, d in g.nodes(data=True):
        if d.get("type") not in ("Symbol", "Entity") and not n.startswith(("sym:", "ent:")):
            continue
        label = canon(d.get("label", ""))
        if not label or label in SEED_STOPLIST:
            continue
        if len(label.split()) == 1 and len(label) < 4:
            continue
        by_label.setdefault(label, []).append(n)

    # Khớp nhãn dài trước; bỏ lần khớp nằm gọn trong một lần khớp dài hơn đã nhận
    # (ví dụ "mode" bên trong "map mode", "export" bên trong "pdf export")
    taken_spans: list[tuple[int, int]] = []
    out: list[str] = []
    seen: set[str] = set()
    for label in sorted(by_label, key=lambda s: (-len(s), s)):
        pattern = r"(?<![a-z0-9_.])" + re.escape(label) + r"(?![a-z0-9_.])"
        for m in re.finditer(pattern, q_norm):
            if any(a <= m.start() and m.end() <= b for a, b in taken_spans):
                continue
            taken_spans.append((m.start(), m.end()))
            for n in sorted(by_label[label]):
                if n not in seen:
                    seen.add(n)
                    out.append(n)
            break

    # Thêm top-k_pages từ BM25
    bm25_chunks = get_retriever().search(question, k=max(k_pages * 3, 6))
    added_pages = 0
    for c in bm25_chunks:
        page_id = f"page:{c['slug']}"
        if page_id in g and page_id not in seen:
            seen.add(page_id)
            out.append(page_id)
            added_pages += 1
            if added_pages >= k_pages:
                break

    return out


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    seed_set = {s for s in start if s in g}
    visited: set[str] = set(seed_set)
    seen_edges: set[tuple[str, str, str, str]] = set()
    traversed: list[tuple] = []

    queue = deque((s, 0) for s in start if s in g)

    while queue:
        curr, depth = queue.popleft()
        if depth >= hops:
            continue
        # Chỉ dừng mở rộng qua hub nếu node hiện tại KHÔNG phải là seed ban đầu
        if curr not in seed_set and g.degree(curr) > HUB_DEGREE:
            continue

        incident = list(g.out_edges(curr, data=True)) + list(g.in_edges(curr, data=True))
        for u, v, d in incident:
            rel = d.get("relation", "")
            if rel in SKIP_RELATIONS:
                continue

            edge_key = (u, v, rel, str(d.get("source", "")))
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                traversed.append((u, v, d))

            neighbor = v if u == curr else u
            if neighbor not in visited:
                visited.add(neighbor)
                if depth + 1 < hops and (neighbor in seed_set or g.degree(neighbor) <= HUB_DEGREE):
                    queue.append((neighbor, depth + 1))

    return visited, traversed


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    q_tokens = set(tokenize(question))
    allowed_structural = {"RELATED", "LINKS_TO", "MENTIONS"}

    candidate_edges: list[tuple[float, tuple]] = []
    for u, v, d in edges:
        if d.get("layer") == "llm" or d.get("relation") in allowed_structural:
            score = _edge_score(d, q_tokens, g, u, v)
            candidate_edges.append((score, (u, v, d)))

    candidate_edges.sort(key=lambda x: -x[0])
    kept_edges = [e for _, e in candidate_edges[:MAX_FACTS]]

    fact_lines: list[str] = []
    page_citations: dict[str, int] = {}

    for u, v, d in kept_edges:
        rel = d.get("relation", "")
        src = d.get("source", "")
        if d.get("layer") == "llm":
            ev = str(d.get("evidence", "")).strip()
            line = f"{_label(g, u)} -[{rel}]-> {_label(g, v)}   [{src}] \"{ev}\""
        else:
            line = f"{_label(g, u)} -[{rel}]-> {_label(g, v)}   [{src}]"
        fact_lines.append(line)

        # Đếm số lần các trang đạt tới được trích dẫn bởi kept_edges
        for endpoint in (u, v):
            if endpoint in nodes and endpoint.startswith("page:"):
                slug = endpoint.split(":", 1)[1]
                page_citations[slug] = page_citations.get(slug, 0) + 1
        if src and f"page:{src}" in nodes:
            page_citations[src] = page_citations.get(src, 0) + 1

    # Chunk BM25 tốt nhất của mỗi trang, và thứ hạng BM25 của trang (vị trí chunk tốt nhất của nó)
    retriever = get_retriever()
    all_ranked_chunks = retriever.search(question, k=len(retriever.chunks))
    best_chunk_by_slug: dict[str, str] = {}
    bm25_rank: dict[str, int] = {}
    for c in all_ranked_chunks:
        s = c["slug"]
        if s not in best_chunk_by_slug:
            best_chunk_by_slug[s] = c["text"]
            bm25_rank[s] = len(bm25_rank)

    # Xếp trang: (1) 3 trang BM25 tốt nhất (cũng là các trang seed) luôn đứng trước,
    # (2) rồi theo số fact trích dẫn, (3) bằng điểm thì theo thứ hạng BM25 thay vì thứ tự chữ cái.
    reached_slugs = [n.split(":", 1)[1] for n in nodes if n.startswith("page:")]
    no_rank = len(bm25_rank) + 1
    ranked_slugs = sorted(
        reached_slugs,
        key=lambda s: (bm25_rank.get(s, no_rank) >= 3, -page_citations.get(s, 0), bm25_rank.get(s, no_rank), s),
    )[:MAX_PAGES]

    passages: list[str] = []
    used_slugs: list[str] = []
    for slug in ranked_slugs:
        if slug in best_chunk_by_slug:
            passages.append(f"[{slug}] {best_chunk_by_slug[slug]}")
            used_slugs.append(slug)

    # Fact lớp llm mang trích dẫn nội dung thật của trang nguồn -> trang đó nằm trong ngữ cảnh, tính vào
    # pages (gold-page recall). Cạnh cấu trúc (LINKS_TO/RELATED/MENTIONS) chỉ nhắc tên trang nên không tính.
    for u, v, d in kept_edges:
        slug = d.get("source", "")
        if d.get("layer") == "llm" and slug and f"page:{slug}" in g and slug not in used_slugs:
            used_slugs.append(slug)

    sections: list[str] = []
    if fact_lines:
        sections.append("Knowledge graph facts:\n" + "\n".join(fact_lines))
    if passages:
        sections.append("Relevant passages:\n" + "\n\n".join(passages))

    return "\n\n".join(sections), used_slugs


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
