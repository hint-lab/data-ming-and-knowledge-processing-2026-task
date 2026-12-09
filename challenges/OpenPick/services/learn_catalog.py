"""Read repository-maintained lessons and resolve their practice links."""

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit

from database.db_manager import DB_PATH
from database.pick_repository import read_plan_repositories
from services import sop_guide


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "knowledge_base" / "learn"
STABLE_ID = re.compile(r"[a-z][a-z0-9-]*")
CONTENT_SECTIONS = {
    "objectives": "学习目标", "concepts": "概念与原理", "applications": "适用场景",
    "prerequisites": "前置知识", "exercise": "练习与自查", "pitfalls": "常见误区",
}


@dataclass(frozen=True)
class Practice:
    template: dict
    step: dict
    purpose: str

    def matches(self, template, step_id):
        return self.template == template and self.step["id"] == step_id


@dataclass(frozen=True)
class Lesson:
    content: dict
    projects: tuple[dict, ...]
    artifacts: tuple[tuple[str, Path], ...]
    practice: Practice | None
    gaps: tuple[str, ...]

    @property
    def id(self):
        return self.content["id"]


def _require_text(record, *fields):
    for field in fields:
        if not isinstance(record[field], str) or not record[field].strip():
            raise ValueError(f"字段 {field} 缺少有效文本")


def _require_list(record, field):
    values = record[field]
    if not isinstance(values, list) or not values:
        raise ValueError(f"字段 {field} 缺少有效列表")
    return values


def _validate_content(content):
    _require_text(content, "id", "title", "topic", "difficulty", "conditions",
                  "author_checked_on", "owner_signoff", "case_observation")
    if not STABLE_ID.fullmatch(content["id"]):
        raise ValueError("知识点 ID 无效")
    for field in ("technologies", "keywords", *CONTENT_SECTIONS):
        if any(not isinstance(item, str) or not item.strip() for item in _require_list(content, field)):
            raise ValueError(f"字段 {field} 包含无效文本")
    _require_text(content["example"], "description", "language", "code", "expected")
    for source in _require_list(content, "sources"):
        _require_text(source, "title", "url", "version", "checked_on", "purpose")
        url = urlsplit(source["url"])
        if url.scheme != "https" or not url.hostname:
            raise ValueError(f"进一步阅读链接无效 · {source['title']}")


def _artifacts(content, root, gaps):
    artifacts = []
    references = content.get("artifacts")
    if not isinstance(references, list) or not references:
        gaps.append("案例来源缺口 · 缺少有效的任务 6 证据清单。")
        return ()
    evidence_root = (root / "evidence" / "v8-task6").resolve()
    for artifact in references:
        try:
            _require_text(artifact, "title", "path")
            path = (root / artifact["path"]).resolve()
            if not path.is_relative_to(evidence_root) or not path.is_file():
                raise ValueError(f"任务 6 留档不可用 · {artifact['path']}")
        except (KeyError, TypeError, ValueError, OSError) as error:
            gaps.append(f"案例来源缺口 · {error}")
        else:
            artifacts.append((artifact["title"], path))
    return tuple(artifacts)


def _resolve_practice(content, projects, templates, gaps):
    ref = content.get("practice")
    try:
        _require_text(ref, "template_id", "template_version", "step_id", "purpose")
        template_id = ref["template_id"]
        if not STABLE_ID.fullmatch(template_id):
            raise ValueError("模板 ID 无效")
        template = sop_guide.load_template(templates / f"{template_id}.json")
        if (template["id"], template["version"]) != (template_id, ref["template_version"]):
            raise ValueError("模板 ID 或版本不匹配")
        step = next((step for step in template["steps"] if step["id"] == ref["step_id"]), None)
        if step is None:
            raise ValueError(f"模板缺少步骤 {ref['step_id']}")
        roles = {role["repository_id"]: role["full_name"] for role in template["match"]["roles"]}
        if roles != {project["repository_id"]: project["full_name"] for project in projects}:
            raise ValueError("项目主键及库内全名与模板角色不匹配")
    except (KeyError, TypeError, ValueError, OSError, AttributeError) as error:
        gaps.append(f"实践映射缺口 · {error}")
        return None
    return Practice(template, step, ref["purpose"])


def load_catalog(directory=None, *, database=DB_PATH, root=ROOT, templates=None):
    """Return usable lessons with per-file diagnostics and per-lesson mapping gaps."""
    directory = DIRECTORY if directory is None else Path(directory)
    templates = sop_guide.TEMPLATE_DIRECTORY if templates is None else Path(templates)
    root = Path(root)
    try:
        paths = sorted(directory.iterdir())
    except OSError:
        return {}, ("知识库目录暂不可读。",)
    documents = []
    diagnostics = []
    for path in paths:
        if path.suffix != ".json":
            continue
        try:
            content = json.loads(path.read_text(encoding="utf-8"))
            _validate_content(content)
        except (OSError, ValueError, KeyError, TypeError) as error:
            diagnostics.append(f"{path.name} 无法加载 · {error}")
        else:
            documents.append((path.name, content))

    counts = Counter(content["id"] for _, content in documents)
    repository_ids = set()
    for _, content in documents:
        ids = content.get("repository_ids")
        if isinstance(ids, list) and ids and all(type(pid) is int and pid > 0 for pid in ids):
            if len(set(ids)) == len(ids):
                repository_ids.update(ids)
                continue
        content["repository_ids"] = []

    projects = {}
    if repository_ids:
        try:
            uri = Path(database).resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                projects = read_plan_repositories(db, sorted(repository_ids))
        except sqlite3.Error:
            diagnostics.append("正式项目库暂不可读，无法核对仓库主键。")

    lessons = {}
    for name, content in documents:
        lesson_id = content["id"]
        if counts[lesson_id] != 1:
            diagnostics.append(f"{name} 未发布 · 知识点 ID {lesson_id} 重复")
            continue
        gaps = []
        ids = content["repository_ids"]
        related = tuple(projects[pid] for pid in ids if pid in projects)
        if not ids:
            gaps.append("项目映射缺口 · 缺少有效的项目主键列表。")
        for pid in ids:
            if pid not in projects:
                gaps.append(f"项目映射缺口 · 正式库中无法核对仓库 #{pid}。")
        artifacts = _artifacts(content, root, gaps)
        practice = _resolve_practice(content, related, templates, gaps)
        lessons[lesson_id] = Lesson(content, related, artifacts, practice if not gaps else None, tuple(gaps))
    return lessons, tuple(diagnostics)


def search(lessons, query="", topic=None, difficulty=None):
    terms = query.casefold().split()
    for lesson in lessons.values():
        row = lesson.content
        if (topic is not None and row["topic"] != topic
                or difficulty is not None and row["difficulty"] != difficulty):
            continue
        haystack = " ".join((row["title"], *row["technologies"], *row["keywords"])).casefold()
        if all(term in haystack for term in terms):
            yield lesson
