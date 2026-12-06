"""Agent graph tests with fake chat models."""

from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import ToolException, tool
from sqlalchemy.engine import Engine

from sopel_ai.config import Settings
from sopel_ai.db.migrations import ensure_schema
from sopel_ai.db.repositories import SessionRepository
from sopel_ai.harness.checkpointer import SopelCheckpointSaver
from sopel_ai.harness.graph import GraphDependencies, build_graph


class FakeModelProvider:
    def __init__(self, model: FakeListChatModel) -> None:
        self.model = model

    def get(self, reference: str) -> FakeListChatModel:
        return self.model


class RecordingModel:
    def __init__(self) -> None:
        self.seen: list[list[object]] = []

    def invoke(self, messages: list[object]) -> AIMessage:
        self.seen.append(list(messages))
        return AIMessage(content="ok")


class RecordingProvider:
    def __init__(self, model: RecordingModel) -> None:
        self.model = model

    def get(self, reference: str) -> RecordingModel:
        return self.model


def _run(
    engine: Engine,
    responses: list[str],
    messages: list[HumanMessage],
    *,
    context_limit: int = 8192,
    settings: Settings | None = None,
) -> tuple[dict[str, object], SessionRepository, str]:
    ensure_schema(engine)
    sessions = SessionRepository(engine)
    session = sessions.create(network="net", owner_nick="alice", name="main")
    dependencies = GraphDependencies(
        settings=settings or Settings(),
        models=FakeModelProvider(FakeListChatModel(responses=responses)),  # type: ignore[arg-type]
        sessions=sessions,
    )
    graph = build_graph(dependencies, SopelCheckpointSaver(engine))
    result = graph.invoke(
        {
            "messages": messages,
            "session_id": session.id,
            "network": "net",
            "channel": "#chan",
            "nick": "alice",
            "model": "fake",
            "turn_id": "turn-1",
            "system_prompt": "You are helpful.",
            "context_limit": context_limit,
            "context_tokens": 0,
            "tools_enabled": False,
        },
        {"configurable": {"thread_id": session.id}},
    )
    return result, sessions, session.id


def test_graph_answers_and_updates_session(engine: Engine) -> None:
    result, sessions, session_id = _run(
        engine,
        ["Hello from the model"],
        [HumanMessage(content="hello there")],
    )

    last = result["messages"][-1]  # type: ignore[index]
    assert isinstance(last, AIMessage)
    assert last.content == "Hello from the model"
    session = sessions.get(session_id)
    assert session is not None
    assert session.title == "hello there"


def test_graph_sends_exact_user_prompt(engine: Engine) -> None:
    ensure_schema(engine)
    sessions = SessionRepository(engine)
    session = sessions.create(network="net", owner_nick="alice", name="main")
    model = RecordingModel()
    dependencies = GraphDependencies(
        settings=Settings(),
        models=RecordingProvider(model),  # type: ignore[arg-type]
        sessions=sessions,
    )
    graph = build_graph(dependencies, SopelCheckpointSaver(engine))

    graph.invoke(
        {
            "messages": [HumanMessage(content="what is IQ2_XXS")],
            "session_id": session.id,
            "network": "net",
            "channel": "#chan",
            "nick": "alice",
            "model": "fake",
            "turn_id": "turn-1",
            "system_prompt": "You are helpful.",
            "context_limit": 8192,
            "context_tokens": 0,
            "tools_enabled": False,
        },
        {"configurable": {"thread_id": session.id}},
    )

    seen = model.seen[0]
    humans = [message for message in seen if isinstance(message, HumanMessage)]
    assert humans[-1].content == "what is IQ2_XXS"
    assert all("soft delete" not in str(getattr(m, "content", "")).lower() for m in seen)


def test_graph_turns_tool_exception_into_error_message(engine: Engine) -> None:
    ensure_schema(engine)
    sessions = SessionRepository(engine)
    session = sessions.create(network="net", owner_nick="alice", name="main")

    @tool
    def broken() -> str:
        """Always fails."""
        raise ToolException("kaboom")

    class ToolCallingModel(FakeMessagesListChatModel):
        def bind_tools(self, tools: object, **kwargs: object) -> "ToolCallingModel":
            return self

    model = ToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "broken", "args": {}, "id": "call-1", "type": "tool_call"}],
            ),
            AIMessage(content="recovered"),
        ]
    )
    dependencies = GraphDependencies(
        settings=Settings(),
        models=FakeModelProvider(model),  # type: ignore[arg-type]
        sessions=sessions,
        tools=[broken],
    )
    graph = build_graph(dependencies, SopelCheckpointSaver(engine))
    result = graph.invoke(
        {
            "messages": [HumanMessage(content="try the tool")],
            "session_id": session.id,
            "network": "net",
            "channel": "#chan",
            "nick": "alice",
            "model": "fake",
            "turn_id": "turn-1",
            "system_prompt": "You are helpful.",
            "context_limit": 8192,
            "context_tokens": 0,
            "tools_enabled": True,
        },
        {"configurable": {"thread_id": session.id}},
    )

    messages = result["messages"]  # type: ignore[index]
    tool_messages = [message for message in messages if isinstance(message, ToolMessage)]
    assert tool_messages
    assert tool_messages[-1].status == "error"
    assert "kaboom" in str(tool_messages[-1].content)
    assert isinstance(messages[-1], AIMessage)
    assert messages[-1].content == "recovered"


def test_graph_compacts_before_answering(engine: Engine) -> None:
    result, sessions, session_id = _run(
        engine,
        ["short summary", "answer after summary"],
        [HumanMessage(content="x" * 400) for _ in range(5)],
        context_limit=100,
        settings=Settings(summary_keep_messages=2),
    )

    last = result["messages"][-1]  # type: ignore[index]
    assert isinstance(last, AIMessage)
    assert last.content == "answer after summary"
    session = sessions.get(session_id)
    assert session is not None
    assert session.summary == "short summary"
