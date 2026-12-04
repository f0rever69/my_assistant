import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from my_assistant.agents import memory
from my_assistant.agents.memory.backends.mymem import my_mem
from my_assistant.agents.middlewares import (
    dynamic_context_middleware as dynamic_context,
)
from my_assistant.config.app_config import AppConfig
from my_assistant.config.sandbox_config import SandboxConfig

USER_ID = "reader"
TODAY = "2026-12-02, Wednesday"


@pytest.fixture
def memory_context(tmp_path, monkeypatch):
    manager = my_mem.MyMem(
        backend_config={
            "storage_path": str(tmp_path),
            "retrieval_adapter": "",
            "token_counting": "char",
        }
    )
    monkeypatch.setattr(memory, "get_memory_manager", lambda: manager)
    monkeypatch.setattr(dynamic_context, "_format_current_date", lambda: TODAY)
    config = AppConfig(sandbox=SandboxConfig(use="my_assistant.sandbox.local:LocalSandboxProvider"))
    middleware = dynamic_context.DynamicContextMiddleware(app_config=config)
    return manager, middleware, config


def _snapshots(messages):
    return [
        message
        for message in messages
        if isinstance(message, HumanMessage)
        and dynamic_context.is_dynamic_context_reminder(message)
    ]


def test_existing_thread_reads_new_corrected_and_forgotten_memory(memory_context):
    manager, middleware, _ = memory_context
    model_requests = []

    class RecordingModel(FakeListChatModel):
        def _call(self, messages, *args, **kwargs):
            model_requests.append(list(messages))
            return super()._call(messages, *args, **kwargs)

    agent = create_agent(
        RecordingModel(responses=["Understood"]),
        middleware=[middleware],
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "same-thread"}}

    def turn(number):
        result = agent.invoke(
            {"messages": [HumanMessage(id=f"user-{number}", content=f"Question {number}")]},
            config=config,
            context={"user_id": USER_ID},
        )
        assert result["messages"][-1].content == "Understood"
        assert [
            message.content
            for message in model_requests[-1]
            if isinstance(message, HumanMessage)
            and not dynamic_context.is_dynamic_context_reminder(message)
        ] == [f"Question {i}" for i in range(1, number + 1)]
        assert len([message for message in result["messages"] if isinstance(message, SystemMessage)]) == 1
        assert _snapshots(model_requests[-1]) == _snapshots(result["messages"])
        return _snapshots(model_requests[-1])

    assert turn(1) == []

    original = "The user writes automation in Python"
    corrected = "The user now writes automation in Rust"
    _, fact_id = manager.create_fact(original, confidence=1.0, user_id=USER_ID)
    assert fact_id is not None
    (snapshot,) = turn(2)
    assert original in snapshot.content
    assert model_requests[-1].index(snapshot) < len(model_requests[-1]) - 1
    assert turn(3) == [snapshot]

    manager.update_fact(fact_id, content=corrected, user_id=USER_ID)
    (updated,) = turn(4)
    assert updated.id == snapshot.id
    assert corrected in updated.content
    assert original not in updated.content

    manager.delete_fact(fact_id, user_id=USER_ID)
    assert turn(5) == []


def test_expiry_removes_memory_without_a_document_write(memory_context, monkeypatch):
    manager, middleware, _ = memory_context
    manager.create_fact("The user is testing an editor", confidence=1.0, user_id=USER_ID)
    runtime = Runtime(context={"user_id": USER_ID})
    messages = [HumanMessage(content="First question", id="first")]
    first = middleware.before_agent({"messages": messages}, runtime)
    messages = add_messages(messages, first["messages"])
    assert len(_snapshots(messages)) == 1
    assert middleware.before_agent({"messages": messages}, runtime) is None

    monkeypatch.setattr(my_mem, "fact_expired", lambda fact: True)
    second = middleware.before_agent({"messages": messages}, runtime)

    assert _snapshots(add_messages(messages, second["messages"])) == []


@pytest.mark.asyncio
async def test_checkpoint_memory_survives_recoverable_read_failure_and_clears_on_opt_out(
    memory_context, monkeypatch
):
    manager, middleware, config = memory_context
    manager.create_fact("The user prefers plain text", confidence=1.0, user_id=USER_ID)
    runtime = Runtime(context={"user_id": USER_ID})
    messages = [HumanMessage(content="First question", id="first")]
    first = await middleware.abefore_agent({"messages": messages}, runtime)
    messages = add_messages(messages, first["messages"])
    (snapshot,) = _snapshots(messages)
    messages.extend(
        [
            AIMessage(content="Understood", id="answer"),
            HumanMessage(content="Second question", id="second"),
        ]
    )

    def unavailable():
        raise OSError("Temporary memory read failure")

    monkeypatch.setattr(memory, "get_memory_manager", unavailable)
    next_day = "2026-12-03, Thursday"
    monkeypatch.setattr(dynamic_context, "_format_current_date", lambda: next_day)
    failed_read = await middleware.abefore_agent({"messages": messages}, runtime)
    messages = add_messages(messages, failed_read["messages"])
    assert _snapshots(messages) == [snapshot]
    assert next_day in messages[-2].content
    assert messages[-1].content == "Second question"

    config.memory.injection_enabled = False
    opted_out = await middleware.abefore_agent({"messages": messages}, runtime)
    remaining = add_messages(messages, opted_out["messages"])
    assert remaining == [message for message in messages if message.id != snapshot.id]
