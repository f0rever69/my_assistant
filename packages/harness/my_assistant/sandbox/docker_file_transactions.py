"""Bind Docker file transactions to a thread's original mounted directories."""

import uuid
from contextlib import contextmanager
from pathlib import Path

from my_assistant.authz.sandbox_authz import (
    authorize_sandbox_execution,
    safe_app_config,
)
from my_assistant.config.paths import VIRTUAL_PATH_PREFIX, get_paths
from my_assistant.config.workspace import (
    Workspace,
    _is_reparse_point,
    fingerprint_root,
    workspace_scope,
)
from my_assistant.sandbox.exceptions import SandboxError

_DURABLE_FILE_PREFIXES = (
    f"{VIRTUAL_PATH_PREFIX}/workspace/",
    f"{VIRTUAL_PATH_PREFIX}/outputs/",
)


def is_docker_transaction_path(path: str) -> bool:
    return path.startswith(_DURABLE_FILE_PREFIXES)


def docker_target_scope(
    path: str, thread_id: str, user_id: str, workspace: Workspace | None
) -> str:
    from my_assistant.sandbox.workspace_copy import _copy_root

    if not path.startswith(f"{VIRTUAL_PATH_PREFIX}/") or "\\" in path or ":" in path:
        raise PermissionError("Use a Docker workspace or outputs file path")
    area, _, relative = path.removeprefix(f"{VIRTUAL_PATH_PREFIX}/").partition("/")
    if area not in {"workspace", "outputs"} or any(
        part in {"", ".", ".."} or part.startswith(".my-assistant-write-")
        for part in relative.split("/")
    ):
        raise PermissionError(
            "Use a regular file under the Docker workspace or outputs mount"
        )

    paths = get_paths()
    if area == "workspace" and workspace is not None:
        workspace.check(relative, write=True)
        root = _copy_root(workspace, thread_id, user_id) / "files"
    elif area == "outputs" and workspace is not None:
        root = workspace.resolve(workspace.runtime_dir(thread_id) / "outputs")
    elif area == "workspace":
        root = paths.sandbox_work_dir(thread_id, user_id=user_id)
    else:
        root = paths.sandbox_outputs_dir(thread_id, user_id=user_id)
    if _is_reparse_point(root.lstat()) or root.is_symlink():
        raise PermissionError("Docker transaction mount cannot be a link")
    if (area == "outputs" or workspace is None) and Workspace.from_path(
        root
    ).is_ignored(Path(relative)):
        raise PermissionError("Docker transaction file is protected")
    return fingerprint_root(root)


@contextmanager
def acquire_transaction_sandbox(
    thread_id: str, user_id: str, workspace: Workspace | None, context: dict
):
    from my_assistant.sandbox.lease import get_sandbox_lease_manager
    from my_assistant.sandbox.sandbox_provider import get_sandbox_provider

    config = safe_app_config()
    if config is None or not config.sandbox.isolate_workspace:
        raise PermissionError(
            "Restore the Docker isolation configuration before recovering this file write"
        )
    authorize_sandbox_execution(
        context={**context, "user_id": user_id}, app_config=config
    )
    provider = get_sandbox_provider()
    manager = get_sandbox_lease_manager(provider)
    owner = f"file-recovery:{uuid.uuid4()}"
    try:
        with workspace_scope(workspace):
            sandbox_id = manager.acquire(owner, thread_id, user_id=user_id)
    except (RuntimeError, SandboxError) as exc:
        raise OSError(
            "The Docker sandbox could not be started for file recovery"
        ) from exc
    try:
        sandbox = provider.get(sandbox_id)
        if not getattr(sandbox, "supports_file_transactions", False):
            raise OSError("The Docker sandbox is unavailable for file recovery")
        yield sandbox
    finally:
        manager.release(owner)
