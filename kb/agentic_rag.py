"""Part 3 — Agentic retrieval with a *sufficient context* check.

Flat RAG retrieves once and hopes. Here a cheap controller model looks at the evidence
gathered so far and decides (Joren et al., "Sufficient Context", ICLR 2025):

    sufficient?  -> answer
    otherwise    -> one more action: search(new query) | open_page(slug) | follow_links(slug)

until the evidence is sufficient or the step budget runs out.

    python -m kb.agentic_rag "Can I use the 3D view together with map mode?"
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache

from . import llm
from .crawl import load_pages
from .flat_rag import format_chunks, generate
from .retriever import get_retriever

MAX_EVIDENCE_CHARS = 14000      # what the controller and the generator get to see
PAGE_CHARS = 5000               # open_page truncates long pages

JUDGE_SYSTEM = """You control retrieval for a question-answering agent over the Graph Nexus SDK docs.
Look at the question and the evidence collected so far. Evidence is SUFFICIENT only if a careful reader
could answer EVERY part of the question from it alone, without guessing.

Reply with one JSON object and nothing else:
{"sufficient": true|false,
 "missing": "<which part of the question is not yet supported; empty if sufficient>",
 "action": "answer" | "search" | "open_page" | "follow_links",
 "arg": "<search query, or a page slug from the evidence>"}

Actions:
- search: keyword search with a NEW query (name the API symbol or feature for the missing part).
- open_page: read the full page when a snippet is cut off or a section is clearly relevant.
- follow_links: list the pages a given page links to, when the answer is probably one hop away.
- answer: only when sufficient.
Tips: multi-part questions usually need one search per part. For "does X need / support Y" questions,
look for a second page that confirms or contradicts the first. Never repeat a previous action."""


@lru_cache(maxsize=1)
def _pages() -> dict[str, dict]:
    return {p["slug"]: p for p in load_pages()}


# --------------------------------------------------------------------------- tools
def tool_search(query: str, k: int = 4) -> list[dict]:
    return [{"id": c["id"], "slug": c["slug"], "text": c["text"]} for c in get_retriever().search(query, k)]


def tool_open_page(slug: str) -> list[dict]:
    page = _pages().get(slug.strip().strip("[]"))
    if not page:
        return []
    return [{"id": f"{page['slug']}#page", "slug": page["slug"],
             "text": f"{page['title']} (full page)\n\n{page['markdown'][:PAGE_CHARS]}"}]


def tool_follow_links(slug: str) -> list[dict]:
    page = _pages().get(slug.strip().strip("[]"))
    if not page:
        return []
    lines = [f"- {s}: {_pages()[s]['title']}" for s in page["links"] if s in _pages()]
    if page.get("next") in _pages():
        lines.append(f"- {page['next']}: {_pages()[page['next']]['title']} (next page)")
    return [{"id": f"{page['slug']}#links", "slug": page["slug"],
             "text": f"Pages linked from {page['slug']}:\n" + "\n".join(lines)}]


TOOLS = {"search": tool_search, "open_page": tool_open_page, "follow_links": tool_follow_links}


def _context(evidence: dict[str, dict]) -> str:
    text = format_chunks(list(evidence.values()))
    return text[-MAX_EVIDENCE_CHARS:] if len(text) > MAX_EVIDENCE_CHARS else text


# --------------------------------------------------------------------------- agent
def judge(question: str, evidence: dict[str, dict], history: list[dict]) -> dict:
    """Ask the fast model for a sufficiency verdict + next action. Always returns a dict with
    keys sufficient (bool), missing (str), action (str), arg (str)."""
    prev_actions = (
        "\n".join(f"- {h['action']}({h['arg']})" for h in history)
        if history
        else "(none)"
    )
    # Liệt kê các trang đang có trong evidence (slug dùng được làm arg) và số trang mỗi trang link tới,
    # để judge biết khi nào follow_links / open_page có ích thay vì chỉ search lại.
    pages = _pages()
    in_evidence = list(dict.fromkeys(item["slug"] for item in evidence.values()))
    page_lines = "\n".join(
        f"- {s}: {pages[s]['title']} (links to {len(pages[s]['links'])} pages)"
        for s in in_evidence if s in pages
    ) or "(none)"
    user_prompt = (
        f"Question: {question}\n\n"
        f"Previous actions (never repeat one):\n{prev_actions}\n\n"
        f"Pages in evidence (valid args for open_page / follow_links):\n{page_lines}\n\n"
        "Before answering, check: does every part of the question (each feature, component or claim) "
        "have its OWN supporting page in the evidence? If a page in evidence mentions a related feature "
        "whose page is missing, use follow_links on that page to find it rather than repeating a search. "
        "If a snippet is cut off, use open_page. If a second search returned the same pages, switch tool.\n\n"
        f"Evidence collected so far:\n{_context(evidence)}"
    )

    raw = llm.chat(user_prompt, system=JUDGE_SYSTEM, tier="fast")

    # parse_json bỏ code fence, lấy khối JSON đầu tiên và trả default khi lỗi -> không bao giờ ném lỗi
    data = llm.parse_json(raw, default={})
    if not isinstance(data, dict):  # model có thể trả mảng JSON
        data = {}

    suff = data.get("sufficient", False)
    sufficient = suff.strip().lower() == "true" if isinstance(suff, str) else bool(suff)
    action = str(data.get("action", "")).strip()
    arg = str(data.get("arg", "") or "").strip()

    if sufficient or action not in TOOLS:
        # Đủ bằng chứng -> luôn trả lời; action lạ/thiếu -> dừng an toàn thay vì làm sập loop
        action = "answer"
    elif not arg:
        # Tool cần tham số; thiếu arg thì không có gì để chạy -> dừng an toàn
        action = "answer"

    return {
        "sufficient": sufficient,
        "missing": str(data.get("missing", "") or ""),
        "action": action,
        "arg": arg if action != "answer" else "",
    }


def answer(question: str, max_steps: int = 4) -> dict:
    """Run the loop. Returns {answer, pages, steps, sufficient, trace, context_tokens}.

    1. Start with tool_search(question).
    2. Up to max_steps times: verdict = judge(...); append it to the trace; stop if it says answer;
       otherwise run TOOLS[action](arg) and add new items to the evidence (dedupe by id).
       If an action adds nothing new, stop (the agent is stuck).
    3. generate(question, context). Record whether the last verdict was sufficient: that is the
       signal for *selective generation* (you may abstain when it is False).
    """
    evidence: dict[str, dict] = {item["id"]: item for item in tool_search(question)}
    trace: list[dict] = []

    for _ in range(max_steps):
        verdict = judge(question, evidence, trace)
        repeated = any((t["action"], t["arg"]) == (verdict["action"], verdict["arg"]) for t in trace)
        verdict["added"] = []
        trace.append(verdict)

        # (1) đủ bằng chứng
        if verdict["sufficient"] or verdict["action"] == "answer":
            break
        # (2) kẹt: judge lặp lại đúng một hành động cũ
        if repeated:
            break

        tool_fn = TOOLS.get(verdict["action"])
        if not tool_fn:
            break

        for item in tool_fn(verdict["arg"]):
            if item["id"] not in evidence:
                evidence[item["id"]] = item
                verdict["added"].append(item["id"])

        # (2) kẹt: hành động không thêm bằng chứng mới
        if not verdict["added"]:
            break
    # (3) hết max_steps: thoát vòng lặp, vẫn generate với sufficient của verdict cuối

    context = _context(evidence)
    final_answer = generate(question, context)
    pages = list(dict.fromkeys(item["slug"] for item in evidence.values()))
    sufficient = trace[-1]["sufficient"] if trace else False

    return {
        "answer": final_answer,
        "pages": pages,
        "steps": len(trace),
        "sufficient": sufficient,
        "trace": trace,
        "context_tokens": llm.approx_tokens(context),
    }


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Can I use the 3D view together with map mode?"
    out = answer(q)
    for i, t in enumerate(out["trace"], 1):
        print(f"step {i}: sufficient={t['sufficient']} -> {t['action']}({t['arg']})  missing: {t['missing'][:80]}")
    print("\n" + out["answer"])
    print("\npages:", ", ".join(out["pages"]))
    print(json.dumps({k: out[k] for k in ("steps", "sufficient", "context_tokens")}))
