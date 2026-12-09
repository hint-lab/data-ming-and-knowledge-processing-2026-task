"""Independent, atomic personal records alongside immutable saved plans."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile


def path_for(directory, kind, identity):
    key = json.dumps([kind, *identity], ensure_ascii=False).encode("utf-8")
    return directory / "activity" / (sha256(key).hexdigest() + ".json")


def read(path):
    if path.is_symlink():
        raise ValueError("活动记录路径无效")
    row = json.loads(path.read_text(encoding="utf-8"))
    if (type(row["version"]) is not int or row["version"] != 1
            or row["kind"] not in {"repository", "knowledge", "learning", "practice"}
            or not isinstance(row["identity"], list)
            or not isinstance(row["title"], str) or not isinstance(row["time"], str)
            or path_for(path.parent.parent, row["kind"], row["identity"]) != path):
        raise ValueError("活动记录格式无效")
    identity = row["identity"]
    if row["kind"] == "repository":
        valid = len(identity) == 1 and type(identity[0]) is int and identity[0] > 0
    else:
        valid = len(identity) == (4 if row["kind"] == "practice" else 1) and all(
            isinstance(item, str) and item for item in identity)
    if not valid:
        raise ValueError("活动记录标识无效")
    return row


def write(directory, kind, identity, title, enabled):
    target = path_for(directory, kind, identity)
    if target.exists() or target.is_symlink():
        read(target)
        if not enabled:
            target.unlink(missing_ok=True)
        return
    if not enabled:
        return
    target.parent.mkdir(exist_ok=True)
    row = dict(version=1, kind=kind, identity=identity, title=title,
               time=datetime.now(timezone.utc).isoformat())
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(row, ensure_ascii=False).encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, target)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)
