"""Research Agent desk: route a goal to a specialist and show the tool trace."""

import streamlit as st

from research_assistant import agents, ui

st.caption(
    "Describe a research goal. An orchestrator routes it to Discovery, Reader, Synthesis, or Insights; "
    "that specialist calls the same tools as the rest of the app."
)

if not ui.llm_ready():
    st.stop()

specialist_labels = {
    "auto": "Auto-route",
    "discovery": "Discovery",
    "reader": "Reader",
    "synthesis": "Synthesis",
    "insights": "Insights",
}

examples = [
    "Find recent RAG evaluation papers on arXiv and say which ones I should read first.",
    "Summarise the main method and limitations of the first paper in my library.",
    "Compare the two most recently saved papers and draft a related-work paragraph.",
    "What does my library look like by category and co-authorship?",
]

cols = st.columns([3, 1], vertical_alignment="bottom")
goal = cols[0].text_area(
    "Goal",
    placeholder="e.g. Brief me on new hybrid retrieval papers in cs.IR",
    height=100,
    key="agent_goal",
)
choice = cols[1].selectbox(
    "Specialist",
    list(specialist_labels),
    format_func=specialist_labels.get,
    key="agent_specialist",
)

with st.expander("Example goals"):
    for ex in examples:
        if st.button(ex, key=f"ex_{hash(ex)}", type="tertiary"):
            st.session_state["agent_goal"] = ex
            st.rerun()

run = st.button("Run agent", type="primary", icon=":material/smart_toy:", disabled=not (goal or "").strip())

if run:
    status = st.status("Running research agent…", expanded=True)

    def on_progress(msg: str) -> None:
        status.write(msg)

    with status:
        result = agents.run_research_agent(
            goal.strip(),
            specialist=None if choice == "auto" else choice,
            on_wait=ui.notify_wait,
            on_progress=on_progress,
        )
    status.update(
        label=f"Done · {result.specialist} agent" if not result.error else "Failed",
        state="complete" if not result.error else "error",
        expanded=False,
    )
    st.session_state["agent_result"] = result.to_dict()

result = st.session_state.get("agent_result")
if not result:
    st.stop()

if result.get("error"):
    st.error(result["error"])
    st.stop()

st.badge(f"Specialist: {result['specialist']}", icon=":material/route:", color="blue")
st.markdown(result.get("answer") or "_No final answer._")

steps = result.get("steps") or []
with st.expander(f"Agent trace ({len(steps)} steps)", icon=":material/account_tree:"):
    for i, step in enumerate(steps, 1):
        tool = step.get("tool")
        header = f"**Step {i}**" + (f" · `{tool}`" if tool else " · final")
        st.markdown(header)
        if step.get("thought"):
            st.caption(step["thought"])
        if step.get("args"):
            st.code(str(step["args"]), language="json")
        if step.get("observation"):
            obs = step["observation"]
            st.text(obs[:1200] + ("…" if len(obs) > 1200 else ""))
        st.divider()
