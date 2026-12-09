"""Multi-agent research desk over the existing analysis/retrieval stack.

No LangChain / ADK. One orchestrator routes a goal to a specialist; each specialist
runs a short tool loop (JSON actions) against the same functions the Streamlit pages use.

ponytail: single-process ReAct, swap for a queue/worker when concurrency matters.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from research_assistant import analysis, arxiv_client as ax, config, guardrails, llm, metrics, retrieval, store
from research_assistant.models import Paper

log = logging.getLogger(__name__)

OnWait = Callable[[float], None] | None
Progress = Callable[[str], None] | None

MAX_AGENT_STEPS = config.AGENT_MAX_STEPS
MAX_TOOL_CHARS = 6000


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, str]  # name -> short type/help
    handler: Callable[..., Any]


@dataclass
class Step:
    thought: str
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    observation: str | None = None
    specialist: str | None = None


@dataclass
class AgentResult:
    answer: str
    specialist: str
    steps: list[Step] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "specialist": self.specialist,
            "error": self.error,
            "steps": [asdict(s) for s in self.steps],
        }


def _clip(text: str, limit: int = MAX_TOOL_CHARS) -> str:
    text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


def _papers() -> list[Paper]:
    return store.load_all()


def _by_id() -> dict[str, Paper]:
    return {p.arxiv_id: p for p in _papers()}


def _require_paper(arxiv_id: str) -> Paper:
    paper = store.load(arxiv_id) or _by_id().get(arxiv_id)
    if paper is None:
        raise ValueError(f"Paper {arxiv_id!r} is not in the library. Save it from Discover first.")
    return paper


# --- tool handlers (thin wrappers; no new retrieval logic) -------------------

def tool_list_library(limit: int = 20, **_) -> dict:
    papers = _papers()[: max(1, min(int(limit), 50))]
    return {
        "count": len(store.load_all()),
        "papers": [
            {"arxiv_id": p.arxiv_id, "title": p.title, "year": p.year,
             "authors": p.short_authors, "status": p.status, "has_full_text": p.has_full_text}
            for p in papers
        ],
    }


def tool_search_arxiv(query: str, category: str | None = None, max_results: int = 5, **_) -> dict:
    papers, total = ax.search(
        query, field="all", category=category or None,
        max_results=max(1, min(int(max_results), 15)),
    )
    return {
        "total_matches": total,
        "results": [
            {"arxiv_id": p.arxiv_id, "title": p.title, "authors": p.short_authors,
             "published": p.published, "primary_category": p.primary_category,
             "abstract": p.abstract[:400]}
            for p in papers
        ],
    }


def tool_digest_paper(arxiv_id: str, depth: str = "Focused", audience: str = "Specialist",
                      on_wait: OnWait = None, **_) -> dict:
    paper = _require_paper(arxiv_id)
    depth = depth if depth in analysis.DEPTHS else "Focused"
    audience = audience if audience in analysis.AUDIENCES else "Specialist"
    digest = analysis.make_digest(paper, depth=depth, audience=audience, on_wait=on_wait)
    paper.digests[analysis.digest_key(depth, audience)] = digest
    store.save(paper)
    return {
        "arxiv_id": arxiv_id,
        "title": paper.title,
        "basis": digest.get("basis"),
        "tldr": digest.get("tldr"),
        "problem": digest.get("problem"),
        "method": digest.get("method"),
        "key_results": digest.get("key_results"),
        "limitations": digest.get("limitations"),
    }


def tool_ask_papers(question: str, arxiv_ids: list[str] | None = None, scope: str = "library",
                    on_wait: OnWait = None, **_) -> dict:
    library = _by_id()
    if scope == "paper" and arxiv_ids:
        ids = [i for i in arxiv_ids if i in library]
    elif arxiv_ids:
        ids = [i for i in arxiv_ids if i in library]
    else:
        ids = list(library)
    if not ids:
        raise ValueError("No papers available to search. Save papers to the library first.")
    top_k = config.ANSWER_PASSAGES if len(ids) == 1 else config.LIBRARY_PASSAGES
    titles = {i: library[i].title for i in ids}
    return analysis.answer_question(question, ids, titles, top_k=top_k, on_wait=on_wait)


def tool_compare_papers(arxiv_ids: list[str], on_wait: OnWait = None, **_) -> dict:
    if not arxiv_ids or len(arxiv_ids) < 2:
        raise ValueError("compare_papers needs at least two arxiv_ids from the library.")
    papers = [_require_paper(i) for i in arxiv_ids[:5]]
    return analysis.compare(papers, on_wait=on_wait)


def tool_brief_new_papers(query: str, category: str | None = None, max_results: int = 8,
                          on_wait: OnWait = None, **_) -> dict:
    interests = store.load_profile().get("interests", "")
    papers, total = ax.search(
        query, field="all", category=category or None,
        max_results=max(1, min(int(max_results), 12)),
    )
    if not papers:
        return {"total_matches": total, "overview": "No papers found.", "items": []}
    brief = analysis.brief_new_papers(papers, interests, on_wait=on_wait)
    brief["total_matches"] = total
    brief["papers"] = [{"n": i, "arxiv_id": p.arxiv_id, "title": p.title} for i, p in enumerate(papers, 1)]
    return brief


def tool_library_insights(**_) -> dict:
    papers = _papers()
    if not papers:
        return {"message": "Library is empty."}
    graph = metrics.coauthor_graph(papers)
    stats = metrics.network_stats(graph)
    cats = metrics.category_counts(papers)
    progress = metrics.reading_progress(papers)
    terms = metrics.distinctive_terms(papers, top=10)
    return {
        "papers": len(papers),
        "reading_progress": progress,
        "top_categories": cats.head(8).to_dict(orient="records") if len(cats) else [],
        "coauthor_network": stats,
        "distinctive_terms": terms.head(10).to_dict(orient="records") if len(terms) else [],
    }


def tool_retrieve_passages(query: str, arxiv_ids: list[str] | None = None, top_k: int = 6, **_) -> dict:
    library = _by_id()
    ids = [i for i in (arxiv_ids or list(library)) if i in library]
    if not ids:
        raise ValueError("No indexed papers to search.")
    found = retrieval.search(query, ids, top_k=max(1, min(int(top_k), 16)))
    return {
        "passages": [
            {"arxiv_id": p.arxiv_id, "section": p.section, "score": round(float(p.score), 4),
             "text": p.text[:500]}
            for p in found
        ]
    }


TOOLS: dict[str, ToolSpec] = {
    "list_library": ToolSpec(
        "list_library", "List papers saved in the local library.",
        {"limit": "int, optional, default 20"}, tool_list_library),
    "search_arxiv": ToolSpec(
        "search_arxiv", "Search arXiv for papers by free-text query.",
        {"query": "str, required", "category": "str arXiv category e.g. cs.LG, optional",
         "max_results": "int, optional, default 5"}, tool_search_arxiv),
    "digest_paper": ToolSpec(
        "digest_paper", "Write a grounded digest of one library paper.",
        {"arxiv_id": "str, required", "depth": "Focused|Full paper",
         "audience": "Specialist|Adjacent field|Graduate student"}, tool_digest_paper),
    "ask_papers": ToolSpec(
        "ask_papers", "Answer a question from library papers with hybrid RAG and guardrails.",
        {"question": "str, required", "arxiv_ids": "list[str], optional",
         "scope": "library|paper"}, tool_ask_papers),
    "compare_papers": ToolSpec(
        "compare_papers", "Compare 2–5 library papers and draft related-work prose.",
        {"arxiv_ids": "list[str], required"}, tool_compare_papers),
    "brief_new_papers": ToolSpec(
        "brief_new_papers", "Search arXiv and triage new papers against the reader's interests.",
        {"query": "str, required", "category": "str, optional", "max_results": "int, optional"},
        tool_brief_new_papers),
    "library_insights": ToolSpec(
        "library_insights", "Computed library stats: categories, co-authors, distinctive terms.",
        {}, tool_library_insights),
    "retrieve_passages": ToolSpec(
        "retrieve_passages", "Run hybrid retrieval and return top passages (no LLM answer).",
        {"query": "str, required", "arxiv_ids": "list[str], optional", "top_k": "int, optional"},
        tool_retrieve_passages),
}

SPECIALISTS: dict[str, dict[str, Any]] = {
    "discovery": {
        "role": "Find and triage papers on arXiv; use the reader's interests when briefing.",
        "tools": ["search_arxiv", "brief_new_papers", "list_library"],
    },
    "reader": {
        "role": "Digest a paper or answer questions from the library with cited passages.",
        "tools": ["list_library", "digest_paper", "ask_papers", "retrieve_passages"],
    },
    "synthesis": {
        "role": "Compare papers and produce related-work style synthesis.",
        "tools": ["list_library", "compare_papers", "ask_papers"],
    },
    "insights": {
        "role": "Summarise the library with computed metrics only (no invented charts).",
        "tools": ["list_library", "library_insights"],
    },
}


def tool_catalog(names: list[str]) -> str:
    lines = []
    for name in names:
        spec = TOOLS[name]
        params = ", ".join(f"{k}: {v}" for k, v in spec.parameters.items()) or "(none)"
        lines.append(f"- {spec.name}: {spec.description} Params: {params}")
    return "\n".join(lines)


def _parse_action(text: str) -> dict:
    data = llm.parse_json(text)
    if not isinstance(data, dict):
        raise llm.LLMError("Agent action was not a JSON object.")
    return data


def route_specialist(goal: str, on_wait: OnWait = None) -> str:
    """One cheap classification call; falls back to reader."""
    listing = ", ".join(SPECIALISTS)
    prompt = (
        f"Pick the single best specialist for this research goal.\n"
        f"Specialists: {listing}\n"
        f"Meanings:\n"
        + "\n".join(f"- {k}: {v['role']}" for k, v in SPECIALISTS.items())
        + f"\n\nGoal: {goal}\n\nReturn JSON: {{\"specialist\": \"one of: {listing}\"}}"
    )
    try:
        data = llm.chat_json(
            [{"role": "system", "content": "You route research tasks. Reply with JSON only."},
             {"role": "user", "content": prompt}],
            max_tokens=80, on_wait=on_wait,
        )
        name = str(data.get("specialist", "")).strip().lower()
        if name in SPECIALISTS:
            return name
    except Exception as e:  # ponytail: soft-fail routing; reader covers most goals
        log.warning("Specialist routing failed (%s); using reader.", e)
    return "reader"


def _run_tool(name: str, args: dict, on_wait: OnWait) -> str:
    if name not in TOOLS:
        return json.dumps({"error": f"Unknown tool {name!r}. Available: {sorted(TOOLS)}"})
    try:
        clean = guardrails.scrub_tool_args(
            {k: v for k, v in (args or {}).items() if k != "on_wait"}
        )
        result = TOOLS[name].handler(**clean, on_wait=on_wait)
        if isinstance(result, dict) and "passages" in result and "answer" in result:
            # answer_question returns Passage objects — make them JSON-safe
            result = {
                **result,
                "passages": [
                    {"arxiv_id": getattr(p, "arxiv_id", ""), "section": getattr(p, "section", ""),
                     "score": float(getattr(p, "score", 0.0)), "text": getattr(p, "text", "")[:400]}
                    for p in result.get("passages", [])
                ],
                "checks": [
                    {"name": getattr(c, "name", ""), "passed": getattr(c, "passed", True),
                     "blocking": getattr(c, "blocking", False), "detail": getattr(c, "detail", "")}
                    for c in result.get("checks", [])
                ],
            }
        return guardrails.redact_secrets(_clip(json.dumps(result, ensure_ascii=False, default=str)))
    except (TypeError, ValueError) as e:
        return json.dumps({"error": f"Bad arguments for {name}: {e}"})
    except Exception as e:
        log.exception("Tool %s failed", name)
        return json.dumps({"error": guardrails.redact_secrets(str(e))})


def run_specialist(goal: str, specialist: str, on_wait: OnWait = None,
                   on_progress: Progress = None, max_steps: int | None = None) -> AgentResult:
    """ReAct-style loop for one specialist. Stops on final answer or step budget."""
    if specialist not in SPECIALISTS:
        specialist = "reader"
    spec = SPECIALISTS[specialist]
    tools = spec["tools"]
    steps: list[Step] = []
    budget = max_steps or MAX_AGENT_STEPS
    history = (
        f"You are the '{specialist}' research specialist. {spec['role']}\n"
        f"Use only these tools:\n{tool_catalog(tools)}\n\n"
        "Each turn reply with ONE JSON object, either:\n"
        '  {"thought": "...", "tool": "name", "args": {...}}\n'
        "or when done:\n"
        '  {"thought": "...", "final": "markdown answer for the user"}\n'
        "Never invent paper results. Prefer tools over memory. Cite arXiv ids when relevant."
    )
    transcript = [{"role": "system", "content": history}]
    user_blob = f"Goal: {goal}\nLibrary size: {len(_papers())} papers."
    transcript.append({"role": "user", "content": user_blob})

    for i in range(budget):
        if on_progress:
            on_progress(f"{specialist}: step {i + 1}/{budget}")
        raw = llm.chat(transcript, max_tokens=900, json_mode=True, on_wait=on_wait)
        try:
            action = _parse_action(raw)
        except llm.LLMError as e:
            steps.append(Step(thought=str(e), observation="Failed to parse agent action."))
            break

        thought = str(action.get("thought") or "")
        if action.get("final"):
            final = str(action["final"])
            steps.append(Step(thought=thought, specialist=specialist))
            return AgentResult(answer=final, specialist=specialist, steps=steps)

        tool = str(action.get("tool") or "")
        args = action.get("args") or {}
        if not isinstance(args, dict):
            args = {}
        if tool not in tools:
            observation = json.dumps({"error": f"Tool {tool!r} not allowed for {specialist}. Use: {tools}"})
        else:
            if on_progress:
                on_progress(f"{specialist}: {tool}")
            observation = _run_tool(tool, args, on_wait)

        step = Step(thought=thought, tool=tool, args=args, observation=observation, specialist=specialist)
        steps.append(step)
        transcript.append({"role": "assistant", "content": raw})
        transcript.append({"role": "user", "content": f"OBSERVATION:\n{observation}"})

    # Budget exhausted: ask for a final answer from what we have
    if on_progress:
        on_progress(f"{specialist}: composing final answer")
    wrap = llm.chat(
        transcript + [{"role": "user", "content":
                       'Step budget reached. Reply JSON {"thought":"...", "final":"best answer from observations"}'}],
        max_tokens=1200, json_mode=True, on_wait=on_wait,
    )
    try:
        final = str(_parse_action(wrap).get("final") or wrap)
    except llm.LLMError:
        final = wrap
    steps.append(Step(thought="step budget reached", specialist=specialist))
    return AgentResult(answer=final, specialist=specialist, steps=steps)


def run_research_agent(goal: str, specialist: str | None = None, on_wait: OnWait = None,
                       on_progress: Progress = None, max_steps: int | None = None) -> AgentResult:
    """Security-screen the goal, route (unless fixed), then run that specialist's tool loop."""
    if not (goal or "").strip():
        return AgentResult(answer="", specialist="reader", error="Goal is empty.")
    if not llm.is_configured():
        return AgentResult(answer="", specialist="reader",
                           error="No Groq API key. Set GROQ_API_KEY in .env.")

    goal, checks = guardrails.check_input(goal)
    blocked = next((c for c in checks if c.blocking), None)
    if blocked:
        log.warning("Agent goal blocked by %s: %s", blocked.name, blocked.detail)
        return AgentResult(
            answer="",
            specialist="reader",
            error=f"Blocked by security ({blocked.name}): {blocked.detail}",
            steps=[Step(thought="input security screen",
                        observation=json.dumps([c.to_dict() for c in checks]))],
        )

    chosen = specialist if specialist in SPECIALISTS else route_specialist(goal, on_wait=on_wait)
    log.info("Agent goal routed to %s: %s", chosen, guardrails.redact_secrets(goal[:120]))
    if on_progress:
        on_progress(f"Security checks passed · routed to {chosen}")
    try:
        result = run_specialist(goal, chosen, on_wait=on_wait, on_progress=on_progress, max_steps=max_steps)
        result.answer = guardrails.redact_secrets(result.answer)
        return result
    except llm.LLMError as e:
        return AgentResult(answer="", specialist=chosen, error=guardrails.redact_secrets(str(e)))
