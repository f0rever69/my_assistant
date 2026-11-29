import asyncio
from types import SimpleNamespace

import pytest
from my_assistant.agents.middlewares.thread_data_middleware import ThreadDataMiddleware
from my_assistant.community.jina_ai import tools as jina
from my_assistant.config import get_app_config
from my_assistant.config import paths as paths_module
from my_assistant.config.tool_config import ToolConfig
from my_assistant.constants import WORKSPACE_WEB_READ_METADATA_KEY
from my_assistant.tools import get_available_tools
from my_assistant.workspaces import get_workspace_registry

READERS = {"web_search", "web_fetch"}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_ASSISTANT_HOME", str(tmp_path / "runtime"))
    monkeypatch.setattr(paths_module, "_paths", None)
    root = tmp_path / "workspace"
    root.mkdir()
    registry = get_workspace_registry()
    return registry, registry.register(root)


def test_isolated_workspace_registers_only_trusted_opt_in_web_readers(workspace):
    registry, offline = workspace
    online = registry.update(offline.id, network_enabled=True)
    config = get_app_config()
    assert config.sandbox.isolate_workspace
    assert not (READERS & {tool.name for tool in get_available_tools(app_config=config)})
    assert not (READERS & {tool.name for tool in get_available_tools(app_config=config, workspace=offline)})

    tools = {tool.name: tool for tool in get_available_tools(app_config=config, workspace=online)}
    assert READERS <= tools.keys()
    assert not {"browser_navigate", "web_capture", "invoke_acp_agent"} & tools.keys()
    assert all(tools[name].metadata[WORKSPACE_WEB_READ_METADATA_KEY] for name in READERS)

    spoof = ToolConfig(name="web_fetch", group="web", use="my_assistant.community.browserless.tools:web_fetch_tool")
    renamed = config.model_copy(update={"tools": [spoof]})
    assert "web_fetch" not in {tool.name for tool in get_available_tools(app_config=renamed, workspace=online)}


@pytest.mark.parametrize("async_tool", [False, True])
def test_web_reader_checks_workspace_policy_before_dispatch(workspace, async_tool):
    registry, offline = workspace
    online = registry.update(offline.id, network_enabled=True)
    middleware = ThreadDataMiddleware()
    runtime = SimpleNamespace(context={"thread_id": "web-check", "workspace": online.to_context()}, state={})
    runtime.state = middleware.before_agent({"messages": []}, runtime)
    reader = SimpleNamespace(metadata={WORKSPACE_WEB_READ_METADATA_KEY: True})
    request = SimpleNamespace(runtime=runtime, tool=reader, tool_call={"id": "fetch"})
    calls = []

    def execute():
        if async_tool:
            async def handler(_):
                calls.append("fetched")
                return "fetched"

            return asyncio.run(middleware.awrap_tool_call(request, handler))

        def handler(_):
            calls.append("fetched")
            return "fetched"

        return middleware.wrap_tool_call(request, handler)

    assert execute() == "fetched"
    registry.update(online.id, network_enabled=False)
    assert execute().status == "error"
    runtime.context.pop("workspace")
    assert execute().status == "error"
    assert calls == ["fetched"]


@pytest.mark.parametrize("url", ["file:///tmp/doc.txt", "http://127.0.0.1/", "https://user:pass@example.org/"])
def test_jina_rejects_non_public_inputs_before_crawling(monkeypatch, url):
    def unexpected_client():
        pytest.fail("An invalid URL must not reach the fetch provider")

    monkeypatch.setattr(jina, "JinaClient", unexpected_client)
    assert asyncio.run(jina.web_fetch_tool.ainvoke({"url": url})).startswith("Error:")
