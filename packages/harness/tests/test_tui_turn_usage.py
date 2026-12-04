from types import SimpleNamespace

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from my_assistant.agents.thread_state import get_thread_state_schema
from my_assistant.client import MyAssistantClient, _run_async_from_sync
from my_assistant.config.run_events_config import RunEventsConfig
from my_assistant.tui.render import render_status
from my_assistant.tui.runtime import stream_actions
from my_assistant.tui.view_state import RunEnded, RunStarted, initial_state, reduce


@pytest.mark.parametrize("checkpoint_mode", ["full", "delta"])
def test_status_shows_only_the_current_turns_model_usage(checkpoint_mode, tmp_path, monkeypatch):
    class ScriptedModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    @tool
    def sample_info() -> str:
        """Return a sample tool result."""
        return "sample"

    monkeypatch.setenv("MY_ASSISTANT_HOME", str(tmp_path))
    monkeypatch.setattr("my_assistant.client.build_tracing_callbacks", list)
    checkpointer = InMemorySaver()
    client = MyAssistantClient.__new__(MyAssistantClient)
    client._checkpointer = checkpointer
    client._checkpoint_channel_mode = checkpoint_mode
    client._checkpoint_snapshot_frequency = 3
    client._app_config = SimpleNamespace(run_events=RunEventsConfig())
    client._agent_name = client._model_name = client._environment = None
    client._async_runner = _run_async_from_sync
    monkeypatch.setattr(client, "_ensure_agent", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        client,
        "_get_runnable_config",
        lambda thread_id, **kwargs: {"configurable": {"thread_id": thread_id}},
    )
    model = ScriptedModel(
        responses=[
            AIMessage(
                id="first-answer",
                content="First answer",
                usage_metadata={"input_tokens": 95, "output_tokens": 5, "total_tokens": 100},
            ),
            AIMessage(
                id="tool-request",
                content="",
                tool_calls=[{"name": "sample_info", "args": {}, "id": "lookup"}],
                usage_metadata={"input_tokens": 45, "output_tokens": 5, "total_tokens": 50},
            ),
            AIMessage(
                id="second-answer",
                content="Second answer",
                usage_metadata={"input_tokens": 65, "output_tokens": 5, "total_tokens": 70},
            ),
        ]
    )
    client._agent = create_agent(
        model,
        tools=[sample_info],
        state_schema=get_thread_state_schema(checkpoint_mode, 3),
        checkpointer=checkpointer,
    )
    state = initial_state()
    for action in stream_actions(client, "First question", thread_id="turn-usage"):
        state = reduce(state, action)
    assert state.usage == {"input_tokens": 95, "output_tokens": 5, "total_tokens": 100}
    assert "100 tok" in render_status(state).plain

    for action in stream_actions(client, "Second question", thread_id="turn-usage"):
        state = reduce(state, action)
    assert state.usage == {"input_tokens": 110, "output_tokens": 10, "total_tokens": 120}
    assert "120 tok" in render_status(state).plain


def test_status_clears_previous_usage_when_a_new_turn_starts():
    state = reduce(initial_state(), RunEnded(usage={"total_tokens": 100}))
    state = reduce(state, RunStarted())
    assert "100 tok" not in render_status(state).plain

    state = reduce(state, RunEnded())
    assert state.usage is None
