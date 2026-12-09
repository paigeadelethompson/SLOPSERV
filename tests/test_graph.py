"""Agent loop tests with fake chat models."""

from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import ToolException, tool
from pydantic import Field
from sqlalchemy.engine import Engine

from sopel_ai.config import Settings
from sopel_ai.db.migrations import ensure_schema
from sopel_ai.harness.checkpointer import SopelCheckpointSaver
from sopel_ai.harness.graph import build_agent, extract_summary, summarize_history


class RecordingChatModel(FakeListChatModel):
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    def _call(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
        self.seen.append(list(messages))
        return super()._call(messages, stop=stop, run_manager=run_manager, **kwargs)


class ToolCallingModel(FakeMessagesListChatModel):
    def bind_tools(self, tools: object, **kwargs: object) -> "ToolCallingModel":
        return self


def _agent(
    engine: Engine,
    model: FakeListChatModel,
    *,
    tools=(),
    settings=None,
    context_limit=8192,
    on_complete=None,
):  # type: ignore[no-untyped-def]
    ensure_schema(engine)
    return build_agent(
        model=model,
        tools=list(tools),
        settings=settings or Settings(),
        checkpointer=SopelCheckpointSaver(engine),
        system_prompt="You are helpful.",
        context_limit=context_limit,
        on_complete=on_complete,
    )


def test_agent_answers(engine: Engine) -> None:
    agent = _agent(engine, FakeListChatModel(responses=["Hello from the model"]))

    result = agent.invoke(
        {"messages": [HumanMessage(content="hello there")]},
        {"configurable": {"thread_id": "answers"}},
    )

    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert last.content == "Hello from the model"


def test_agent_sends_exact_user_prompt(engine: Engine) -> None:
    model = RecordingChatModel(responses=["ok"])
    agent = _agent(engine, model)

    agent.invoke(
        {"messages": [HumanMessage(content="what is IQ2_XXS")]},
        {"configurable": {"thread_id": "exact-prompt"}},
    )

    seen = model.seen[0]
    humans = [message for message in seen if isinstance(message, HumanMessage)]
    assert humans[-1].content == "what is IQ2_XXS"


def test_agent_turns_tool_exception_into_error_message(engine: Engine) -> None:
    @tool
    def broken() -> str:
        """Always fails."""
        raise ToolException("kaboom")

    model = ToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "broken", "args": {}, "id": "call-1", "type": "tool_call"}],
            ),
            AIMessage(content="recovered"),
        ]
    )
    agent = _agent(engine, model, tools=[broken])

    result = agent.invoke(
        {"messages": [HumanMessage(content="try the tool")]},
        {"configurable": {"thread_id": "tool-error"}},
    )

    messages = result["messages"]
    tool_messages = [message for message in messages if isinstance(message, ToolMessage)]
    assert tool_messages
    assert tool_messages[-1].status == "error"
    assert "kaboom" in str(tool_messages[-1].content)
    assert isinstance(messages[-1], AIMessage)
    assert messages[-1].content == "recovered"


def test_agent_compacts_before_answering(engine: Engine) -> None:
    model = FakeListChatModel(responses=["short summary", "answer after summary"])
    agent = _agent(
        engine,
        model,
        settings=Settings(summary_keep_messages=2),
        context_limit=100,
    )

    result = agent.invoke(
        {"messages": [HumanMessage(content="x" * 400) for _ in range(5)]},
        {"configurable": {"thread_id": "compaction"}},
    )

    messages = result["messages"]
    assert extract_summary(messages) == "short summary"
    assert isinstance(messages[-1], AIMessage)
    assert messages[-1].content == "answer after summary"


def test_agent_reports_completion_through_middleware(engine: Engine) -> None:
    seen: list[list[BaseMessage]] = []
    agent = _agent(
        engine,
        FakeListChatModel(responses=["done"]),
        on_complete=seen.append,
    )

    agent.invoke(
        {"messages": [HumanMessage(content="hello")]},
        {"configurable": {"thread_id": "completion-hook"}},
    )

    assert seen
    assert seen[-1][-1].content == "done"


def test_summarize_history_uses_middleware() -> None:
    model = FakeListChatModel(responses=["on demand summary"])
    messages = [HumanMessage(content="x" * 100) for _ in range(4)]

    summary = summarize_history(model, messages, Settings(summary_keep_messages=1))

    assert summary == "on demand summary"
