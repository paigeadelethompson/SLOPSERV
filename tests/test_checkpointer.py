"""Checkpointer tests against a real LangGraph graph."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy.engine import Engine

from sopel_ai.db.migrations import ensure_schema
from sopel_ai.harness.checkpointer import SopelCheckpointSaver


class CounterState(TypedDict):
    value: int


def increment(state: CounterState) -> CounterState:
    return {"value": state["value"] + 1}


def test_checkpointer_resumes_graph_state(engine: Engine) -> None:
    ensure_schema(engine)
    saver = SopelCheckpointSaver(engine)
    builder = StateGraph(CounterState)
    builder.add_node("increment", increment)
    builder.add_edge(START, "increment")
    builder.add_edge("increment", END)
    graph = builder.compile(checkpointer=saver)
    config = {"configurable": {"thread_id": "thread-1"}}

    first = graph.invoke({"value": 0}, config)
    second = graph.invoke({}, config)
    snapshot = graph.get_state(config)

    assert first["value"] == 1
    assert second["value"] == 2
    assert snapshot.values["value"] == 2

    history = list(saver.list(config))
    assert len(history) >= 2
    saver.delete_thread("thread-1")
    assert saver.get_tuple(config) is None
