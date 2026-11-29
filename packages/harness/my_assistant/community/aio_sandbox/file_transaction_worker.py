"""Fixed program executed in the container for transactional file I/O."""

import base64
import hashlib
import json
import os
import stat
import sys
import tempfile
from contextlib import ExitStack, contextmanager

MAX_FILE_BYTES = 32 * 1024 * 1024
_MISSING = "__missing__"
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW if os.name == "posix" else 0


class ChangedFile(Exception):
    pass


@contextmanager
def _parent(path, *, create=False):
    parts = path.split("/")
    if (
        len(parts) < 5
        or parts[:3] != ["", "mnt", "user-data"]
        or parts[3] not in {"workspace", "outputs"}
        or any(part in {"", ".", ".."} for part in parts[4:])
    ):
        raise PermissionError("File must be in the Docker workspace or outputs mount")
    with ExitStack() as stack:
        directory = os.open("/".join(parts[:4]), _DIRECTORY)
        stack.callback(os.close, directory)
        for name in parts[4:-1]:
            if create:
                try:
                    os.mkdir(name, dir_fd=directory)
                    os.fsync(directory)
                except FileExistsError:
                    pass
            directory = os.open(name, _DIRECTORY, dir_fd=directory)
            stack.callback(os.close, directory)
        yield directory, parts[-1]


def _read(directory, name):
    try:
        fd = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise PermissionError(
                "Docker write target must be a regular file without hard links"
            )
        if before.st_size > MAX_FILE_BYTES:
            raise ValueError("Docker file exceeds the transaction size limit (32 MiB)")
        data = stream.read(MAX_FILE_BYTES + 1)
        after = os.fstat(stream.fileno())
    current = os.stat(name, dir_fd=directory, follow_symlinks=False)
    if (
        not os.path.samestat(before, current)
        or before.st_mtime_ns != after.st_mtime_ns
        or before.st_size != len(data)
        or len(data) > MAX_FILE_BYTES
    ):
        raise ChangedFile("Docker file changed while being read")
    return data


def _digest(data):
    return _MISSING if data is None else hashlib.sha256(data).hexdigest()


def _replace(directory, name, data, before_hash):
    # Use the already opened directory, even if another process renames it.
    # The staging file is private to this attempt and never follows a link.
    path = f"/proc/self/fd/{directory}"
    fd, temporary = tempfile.mkstemp(
        prefix=".my-assistant-write-", suffix=".tmp", dir=path
    )
    temporary = os.path.basename(temporary)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            try:
                current_mode = os.stat(
                    name, dir_fd=directory, follow_symlinks=False
                ).st_mode
            except FileNotFoundError:
                pass
            else:
                os.fchmod(stream.fileno(), current_mode & 0o777)
            os.fsync(stream.fileno())
        if _digest(_read(directory, name)) != before_hash:
            raise ChangedFile("Docker file changed before atomic replacement")
        os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
        os.fsync(directory)
        if _digest(_read(directory, name)) != _digest(data):
            raise ChangedFile("Docker file changed after atomic replacement")
    finally:
        try:
            os.unlink(temporary, dir_fd=directory)
        except FileNotFoundError:
            pass


def _execute(request):
    action = request["action"]
    try:
        with _parent(request["path"], create=action == "replace") as (directory, name):
            if action in {"read", "hash"}:
                data = _read(directory, name)
                if action == "hash":
                    return _digest(data)
                return None if data is None else base64.b64encode(data).decode("ascii")
            if action == "replace":
                data = base64.b64decode(request["content"], validate=True)
                if len(data) > MAX_FILE_BYTES:
                    raise ValueError(
                        "Docker write exceeds the transaction size limit (32 MiB)"
                    )
                _replace(directory, name, data, request["before_hash"])
                return None
            if action == "delete":
                data = _read(directory, name)
                if _digest(data) != request["before_hash"]:
                    raise ChangedFile("Docker file changed before rollback")
                if data is not None:
                    os.unlink(name, dir_fd=directory)
                    os.fsync(directory)
                return None
            raise ValueError("Unknown Docker file transaction operation")
    except FileNotFoundError:
        if action == "hash":
            return _MISSING
        if action == "read":
            return None
        raise


if __name__ == "__main__":
    try:
        reply = {"result": _execute(json.load(sys.stdin))}
    except ChangedFile as exc:
        reply = {"conflict": str(exc)}
    except (OSError, ValueError) as exc:
        reply = {"error": str(exc)}
    print(json.dumps(reply))
