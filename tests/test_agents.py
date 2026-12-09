"""Agent registry and tool wrappers (no network, no model)."""

import json

from research_assistant import agents
from research_assistant.agents import AgentResult, Step


def test_specialists_cover_distinct_tools():
    assert set(agents.SPECIALISTS) == {"discovery", "reader", "synthesis", "insights"}
    for name, spec in agents.SPECIALISTS.items():
        assert spec["tools"], name
        assert all(t in agents.TOOLS for t in spec["tools"]), name


def test_tool_catalog_lists_parameters():
    text = agents.tool_catalog(["list_library", "search_arxiv"])
    assert "list_library" in text
    assert "search_arxiv" in text
    assert "query" in text


def test_list_library_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(agents.config, "LIBRARY_DIR", tmp_path / "library")
    monkeypatch.setattr(agents.config, "DATA_DIR", tmp_path)
    out = agents.tool_list_library()
    assert out["count"] == 0
    assert out["papers"] == []


def test_agent_result_serialises():
    result = AgentResult(
        answer="ok",
        specialist="reader",
        steps=[Step(thought="t", tool="list_library", args={}, observation="{}")],
    )
    payload = result.to_dict()
    assert payload["specialist"] == "reader"
    assert json.loads(json.dumps(payload))["steps"][0]["tool"] == "list_library"


def test_run_research_agent_rejects_empty_goal():
    result = agents.run_research_agent("  ")
    assert result.error
    assert result.answer == ""


def test_unknown_tool_observation():
    obs = agents._run_tool("not_a_tool", {}, on_wait=None)
    assert "Unknown tool" in obs


def test_tool_rejects_bad_arxiv_id():
    obs = agents._run_tool("digest_paper", {"arxiv_id": "../etc/passwd"}, on_wait=None)
    assert "Invalid arXiv id" in obs
