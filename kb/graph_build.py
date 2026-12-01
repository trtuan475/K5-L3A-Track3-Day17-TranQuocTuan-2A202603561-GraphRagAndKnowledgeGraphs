"""Part 5 — Build a knowledge graph in three layers.

  (a) deterministic  free, exact, from crawl metadata (no LLM):
        Page -IN_SECTION-> Section        Page -NEXT-> Page        Page -LINKS_TO-> Page
        Page -MENTIONS-> Symbol           Symbol -MEMBER_OF-> Object (Chart.load -> Chart)
  (b) llm            ontology-constrained triple extraction, one call per page (strong model):
        only ENTITY_TYPES and RELATIONS below are accepted; every triple must carry an evidence
        quote that really occurs in the page (cheap anti-hallucination check)
  (c) derived        computed from (a)+(b): Entity -MENTIONED_IN-> Page, Page -RELATED-> Page
  (stretch) similar  Entity -SIMILAR_TO-> Entity of the same type that co-occur on the same pages

    python -m kb.graph_build --no-llm      # layer (a) only, instant
    python -m kb.graph_build               # all layers (~110 strong calls, cached)

Outputs: out/graph.json (node-link), out/graph.graphml (Gephi/yEd), out/triples.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
from collections import Counter, defaultdict

import networkx as nx

from . import config, llm
from .crawl import load_pages

ENTITY_TYPES = ["Feature", "Method", "Option", "Event", "Library", "Mode", "Component", "Value"]
RELATIONS = {
    "REQUIRES": "X needs Y to work (dependency, prerequisite, call order)",
    "CONFIGURED_BY": "X is controlled or enabled by option/method Y",
    "DEFAULT_IS": "the default value or behaviour of X is Y",
    "ALTERNATIVE_TO": "Y can be used instead of X",
    "REPLACED_BY": "X was removed or deprecated and Y replaces it",
    "INCOMPATIBLE_WITH": "X does not work together with Y, or is ignored while Y is active",
    "IGNORES": "X does not take Y into account",
    "PART_OF": "X is a sub-feature or component of Y",
}
TRIPLE_FILE = config.OUT / "triples.jsonl"
REJECT_FILE = config.OUT / "triples_rejected.jsonl"   # để tính tỉ lệ loại cho Checkpoint 5

# Triple bị loại trong lần chạy hiện tại: extract_triples ghi vào đây (chạy song song qua imap
# nên có lock), llm_layer ghi ra REJECT_FILE sau khi trích xong.
_REJECTED: list[dict] = []
_REJECT_LOCK = threading.Lock()

EXTRACT_SYSTEM = f"""You extract a knowledge graph from one page of the Graph Nexus JavaScript SDK docs.
Allowed entity types: {", ".join(ENTITY_TYPES)}.
Allowed relations (use ONLY these):
{chr(10).join(f"- {r}: {d}" for r, d in RELATIONS.items())}
Reply with a JSON array and nothing else. Each item:
{{"head": "...", "head_type": "...", "relation": "...", "tail": "...", "tail_type": "...",
  "evidence": "<verbatim quote from the page, at most 25 words>"}}
Rules: at most 12 triples, most important first. Use canonical names: API calls as written in the
docs without parentheses (chart.layout, GraphNexus.mode), options by name (selfLinks), features by
their page name (map mode, 3D view, PDF export). Skip anything not stated on the page."""


# -------------------------------------------------------------------- helpers
def canon(name: str) -> str:
    """Normalise an entity name to a node id: 'Chart.layout()' -> 'chart.layout'."""
    name = re.sub(r"[`'\"]", "", name).strip()
    name = re.sub(r"\(.*?\)$", "", name).strip()
    return re.sub(r"\s+", " ", name).lower()


def evidence_ok(evidence: str, page_text: str, min_overlap: float = 0.7) -> bool:
    """True if the quote really comes from the page: exact substring (whitespace/case-insensitive)
    or at least `min_overlap` of its words appear in the page."""
    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    ev, page = norm(evidence), norm(page_text)
    if len(ev) < 8:
        return False
    if ev in page:
        return True
    words = re.findall(r"[a-z0-9.]+", ev)
    page_words = set(re.findall(r"[a-z0-9.]+", page))
    return bool(words) and sum(w in page_words for w in words) / len(words) >= min_overlap


# ------------------------------------------------------------------ (a) layer
def deterministic_layer(g: nx.MultiDiGraph, pages: list[dict]) -> None:
    """Add Page, Section, Symbol and Object nodes and the five deterministic edge types.

    Node ids: "page:<slug>", "section:<name>", "sym:<Chart.load>", "obj:<Chart>".
    Node attributes: type (Page/Section/Symbol/Object), label; pages also get title and section.
    Edge attributes: relation, layer="deterministic", source=<page slug or "api">.
    Only add NEXT / LINKS_TO edges to pages that exist in `pages`.
    """
    valid_slugs = {p["slug"] for p in pages}

    for p in pages:
        slug = p["slug"]
        page_id = f"page:{slug}"
        section = p.get("section", "")
        g.add_node(
            page_id,
            type="Page",
            label=p.get("title") or slug,
            title=p.get("title", ""),
            section=section,
        )

        if section:
            sec_id = f"section:{section}"
            if sec_id not in g:
                g.add_node(sec_id, type="Section", label=section)
            g.add_edge(page_id, sec_id, relation="IN_SECTION", layer="deterministic", source=slug)

    for p in pages:
        slug = p["slug"]
        page_id = f"page:{slug}"

        nxt = p.get("next")
        if nxt and nxt in valid_slugs:
            g.add_edge(page_id, f"page:{nxt}", relation="NEXT", layer="deterministic", source=slug)

        seen_links: set[str] = set()
        for link in p.get("links", []):
            if link in valid_slugs and link != slug and link not in seen_links:
                seen_links.add(link)
                g.add_edge(page_id, f"page:{link}", relation="LINKS_TO", layer="deterministic", source=slug)

        seen_syms: set[str] = set()
        for sym in p.get("symbols", []):
            sym_clean = sym.strip()
            if not sym_clean or sym_clean in seen_syms:
                continue
            seen_syms.add(sym_clean)

            sym_id = f"sym:{sym_clean}"
            if sym_id not in g:
                g.add_node(sym_id, type="Symbol", label=sym_clean)
            g.add_edge(page_id, sym_id, relation="MENTIONS", layer="deterministic", source=slug)

            if "." in sym_clean:
                # Object = phần trước dấu chấm ĐẦU TIÊN: corpus có symbol nhiều tầng như
                # Chart.expand.options.layout.fix -> gom về obj:Chart thay vì obj:Chart.expand.options.layout
                obj_name = sym_clean.split(".", 1)[0]
                if obj_name:
                    obj_id = f"obj:{obj_name}"
                    if obj_id not in g:
                        g.add_node(obj_id, type="Object", label=obj_name)
                    # Chỉ thêm cạnh MEMBER_OF một lần cho mỗi cặp (Symbol, Object)
                    has_member = any(
                        d.get("relation") == "MEMBER_OF"
                        for d in (g.get_edge_data(sym_id, obj_id) or {}).values()
                    )
                    if not has_member:
                        g.add_edge(sym_id, obj_id, relation="MEMBER_OF", layer="deterministic", source="api")


# ------------------------------------------------------------------ (b) layer
def extract_triples(page: dict) -> list[dict]:
    """Call the strong model with EXTRACT_SYSTEM on one page and return only VALID triples:
    relation in RELATIONS, non-empty head/tail, evidence_ok(...) True. Unknown types become
    "Feature". Add "source": page slug to every triple."""
    slug = page["slug"]
    page_md = page.get("markdown", "")
    user_prompt = (
        f"Title: {page.get('title', '')}\n"
        f"Slug: {slug}\n"
        f"Section: {page.get('section', '')}\n\n"
        f"Markdown:\n{page_md[:8000]}"
    )

    # max_tokens 2000: 12 triple kèm trích dẫn dễ vượt 1024; bị cắt cụt thì JSON hỏng và mất cả trang
    raw = llm.chat(user_prompt, system=EXTRACT_SYSTEM, tier="strong", max_tokens=2000)

    # parse_json bỏ code fence và trả default khi lỗi: một trang hỏng không làm dừng cả imap
    items = llm.parse_json(raw, default=[])
    rejected: list[dict] = []
    if not isinstance(items, list):
        items = []
        rejected.append({"source": slug, "reason": "parse", "raw": raw[:300]})

    valid_types = set(ENTITY_TYPES)
    valid_triples: list[dict] = []

    for item in items:
        if not isinstance(item, dict):
            rejected.append({"source": slug, "reason": "parse", "raw": str(item)[:300]})
            continue
        head = str(item.get("head", "") or "").strip()
        tail = str(item.get("tail", "") or "").strip()
        rel = str(item.get("relation", "") or "").strip().upper()
        ev = str(item.get("evidence", "") or "").strip()

        if not head or not tail or rel not in RELATIONS:
            rejected.append({"source": slug, "reason": "ontology", **item})
            continue
        if not evidence_ok(ev, page_md):
            rejected.append({"source": slug, "reason": "evidence", **item})
            continue

        head_type = str(item.get("head_type", "Feature")).strip()
        tail_type = str(item.get("tail_type", "Feature")).strip()
        if head_type not in valid_types:
            head_type = "Feature"
        if tail_type not in valid_types:
            tail_type = "Feature"

        valid_triples.append(
            {
                "head": head,
                "head_type": head_type,
                "relation": rel,
                "tail": tail,
                "tail_type": tail_type,
                "evidence": ev,
                "source": slug,
            }
        )

    with _REJECT_LOCK:
        _REJECTED.extend(rejected)
    return valid_triples[:12]


def llm_layer(g: nx.MultiDiGraph, pages: list[dict]) -> list[dict]:
    cached: dict[str, list] = {}
    if TRIPLE_FILE.exists():
        for line in TRIPLE_FILE.read_text().splitlines():
            row = json.loads(line)
            cached.setdefault(row["source"], []).append(row)
        done = set(json.loads((config.OUT / "triples_done.json").read_text())) \
            if (config.OUT / "triples_done.json").exists() else set(cached)
    else:
        done = set()
    todo = [p for p in pages if p["slug"] not in done]
    if todo:
        print(f"  extracting triples from {len(todo)} pages with {config.WORKERS} workers ...")
        with TRIPLE_FILE.open("a") as f:
            for page, triples in zip(todo, llm.imap(extract_triples, todo)):
                cached[page["slug"]] = triples
                done.add(page["slug"])
                for t in triples:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
        (config.OUT / "triples_done.json").write_text(json.dumps(sorted(done)))
        with _REJECT_LOCK:
            if _REJECTED:
                with REJECT_FILE.open("a") as f:
                    for r in _REJECTED:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"  rejected triples this run: {dict(Counter(r['reason'] for r in _REJECTED))}")
            _REJECTED.clear()
    symbols = {canon(d["label"]): n for n, d in g.nodes(data=True) if d.get("type") == "Symbol"}
    triples = [t for p in pages for t in cached.get(p["slug"], [])]
    for t in triples:
        ids = []
        for name, typ in ((t["head"], t["head_type"]), (t["tail"], t["tail_type"])):
            key = canon(name)
            node = symbols.get(key) or f"ent:{key}"     # reuse the API symbol node when names match
            if node not in g:
                g.add_node(node, type=typ, label=name)
            ids.append(node)
        g.add_edge(ids[0], ids[1], relation=t["relation"], layer="llm", source=t["source"], evidence=t["evidence"])
    return triples


# ------------------------------------------------------------------ (c) layer
def derived_layer(g: nx.MultiDiGraph, min_shared: int = 2) -> None:
    """Add computed edges:
      * Entity -MENTIONED_IN-> Page for every llm-layer edge (both endpoints -> page:<source>),
        once per (entity, page) pair.
      * Page -RELATED-> Page (both directions) when two pages share >= min_shared Symbol/Entity
        neighbours; attribute weight = number shared.
    Use layer="derived".
    """
    mentioned_pairs: set[tuple[str, str]] = set()
    # list(...): duyệt trên bản sao vì vòng lặp thêm cạnh vào chính g
    for u, v, d in list(g.edges(data=True)):
        if d.get("layer") != "llm":
            continue
        src_slug = d.get("source")
        if not src_slug:
            continue
        page_id = f"page:{src_slug}"
        if page_id not in g:
            continue
        for ent in (u, v):
            if not ent.startswith("page:") and (ent, page_id) not in mentioned_pairs:
                mentioned_pairs.add((ent, page_id))
                g.add_edge(ent, page_id, relation="MENTIONED_IN", layer="derived", source=src_slug)

    # Gom tập Symbol / Entity liên kết với từng Page qua MENTIONS và MENTIONED_IN
    page_concepts: dict[str, set[str]] = defaultdict(set)
    for u, v, d in g.edges(data=True):
        rel = d.get("relation")
        if rel == "MENTIONS" and u.startswith("page:"):
            page_concepts[u].add(v)
        elif rel == "MENTIONED_IN" and v.startswith("page:"):
            page_concepts[v].add(u)

    page_ids = sorted(page_concepts.keys())
    for i in range(len(page_ids)):
        pa = page_ids[i]
        ca = page_concepts[pa]
        if len(ca) < min_shared:
            continue
        for j in range(i + 1, len(page_ids)):
            pb = page_ids[j]
            shared = len(ca & page_concepts[pb])
            if shared >= min_shared:
                g.add_edge(pa, pb, relation="RELATED", layer="derived", weight=shared, source="derived")
                g.add_edge(pb, pa, relation="RELATED", layer="derived", weight=shared, source="derived")


# --------------------------------------------------------- stretch: similar layer
def similar_layer(g: nx.MultiDiGraph, min_jaccard: float = 0.5, min_pages: int = 3) -> int:
    """Stretch goal (not graded by tests): Entity -SIMILAR_TO-> Entity, both directions.

    Two Symbol/Entity nodes of the SAME type are similar when they appear on overlapping sets of
    pages: Jaccard(pages(a), pages(b)) >= min_jaccard, and each appears on >= min_pages pages.
    pages(x) = sources of MENTIONS edges into x  ∪  targets of MENTIONED_IN edges out of x.
    Edge attributes: relation="SIMILAR_TO", layer="similar", weight=round(jaccard, 2), source="similar".
    Returns the number of similar pairs (each pair adds two edges).
    Only runs with `python -m kb.graph_build --similar`, so the default graph stays unchanged.
    """
    node_pages: dict[str, set[str]] = defaultdict(set)
    for u, v, d in g.edges(data=True):
        rel = d.get("relation")
        if rel == "MENTIONS" and u.startswith("page:"):
            node_pages[v].add(u)
        elif rel == "MENTIONED_IN" and v.startswith("page:"):
            node_pages[u].add(v)

    by_type: dict[str, list[str]] = defaultdict(list)
    for node_id, data in g.nodes(data=True):
        if node_id.startswith(("sym:", "ent:")) and len(node_pages[node_id]) >= min_pages:
            by_type[data.get("type", "")].append(node_id)

    pairs = 0
    for nodes in by_type.values():
        nodes.sort()
        for i in range(len(nodes)):
            a = nodes[i]
            pa = node_pages[a]
            for j in range(i + 1, len(nodes)):
                b = nodes[j]
                pb = node_pages[b]
                union = len(pa | pb)
                if not union:
                    continue
                jacc = len(pa & pb) / union
                if jacc >= min_jaccard:
                    w = round(jacc, 2)
                    g.add_edge(a, b, relation="SIMILAR_TO", layer="similar", weight=w, source="similar")
                    g.add_edge(b, a, relation="SIMILAR_TO", layer="similar", weight=w, source="similar")
                    pairs += 1

    return pairs


# ------------------------------------------------------------------- build
def build(use_llm: bool = True, limit: int | None = None,
          similar: bool = False) -> tuple[nx.MultiDiGraph, dict]:
    pages = load_pages()[:limit] if limit else load_pages()
    g = nx.MultiDiGraph()
    llm.reset_usage()
    deterministic_layer(g, pages)
    if use_llm:
        llm_layer(g, pages)
    derived_layer(g)
    if similar:
        similar_layer(g)
    u = llm.reset_usage()
    save(g)
    stats = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
             "node_types": dict(Counter(d.get("type") for _, d in g.nodes(data=True)).most_common()),
             "relations": dict(Counter(d["relation"] for *_, d in g.edges(data=True)).most_common()),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if use_llm and not limit:
        from .compile_wiki import _save_index_cost
        if not u.calls:                     # every triple came from out/triples.jsonl: keep the cost that
            prev = _load_index_costs().get("graph", {})          # was paid when they were extracted
            stats.update({k: prev[k] for k in ("calls", "input_tokens", "output_tokens", "llm_seconds", "cost_usd")
                          if k in prev})
        _save_index_cost("graph", stats)
    if limit:
        print(f"  WARNING: out/graph.json now holds only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.graph_build` without --limit before graph_rag or the benchmark.")
    return g, stats


def _load_index_costs() -> dict:
    path = config.OUT / "index_costs.json"
    return json.loads(path.read_text()) if path.exists() else {}


# node-link JSON names the edge endpoints "source"/"target" by default, which would overwrite the
# edge attribute source=<page slug> on save and drop it on load. Store the endpoints under other keys.
_ENDPOINTS = {"source": "from", "target": "to"}


def save(g: nx.MultiDiGraph) -> None:
    data = nx.node_link_data(g, edges="edges", **_ENDPOINTS)
    (config.OUT / "graph.json").write_text(json.dumps(data, ensure_ascii=False))
    flat = nx.MultiDiGraph()
    for n, d in g.nodes(data=True):
        flat.add_node(n, **{k: str(v) for k, v in d.items()})
    for u, v, d in g.edges(data=True):
        flat.add_edge(u, v, **{k: str(v_) for k, v_ in d.items()})
    nx.write_graphml(flat, config.OUT / "graph.graphml")


def load() -> nx.MultiDiGraph:
    path = config.OUT / "graph.json"
    if not path.exists():
        raise SystemExit("out/graph.json missing: run `python -m kb.graph_build` first")
    data = json.loads(path.read_text())
    if data["edges"] and "from" not in data["edges"][0]:
        raise SystemExit("out/graph.json uses the old format, which lost each edge's source page: rerun "
                         "`python -m kb.graph_build` (extracted triples are cached, so no new LLM calls)")
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges", **_ENDPOINTS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="deterministic + derived layers only")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--similar", action="store_true", help="stretch: add SIMILAR_TO edges")
    args = ap.parse_args()
    _, stats = build(use_llm=not args.no_llm, limit=args.limit, similar=args.similar)
    print(json.dumps(stats, indent=2))
