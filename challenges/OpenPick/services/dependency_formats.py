import ast
import configparser
import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import parse_qs, urlsplit

from packaging.requirements import Requirement
from packaging.version import Version
from packaging.utils import canonicalize_name, InvalidName


@dataclass(frozen=True)
class Dependency:
    name: str
    version: str
    path: str
    scope: str
    source: str
    python: str
    marker: str
    raw: str


def file_scope(path, inherited="unknown"):
    location = PurePosixPath(path.lower())
    if set(location.parts[:-1]) & {"dev", "test", "tests", "testing", "doc", "docs"}:
        return "dev"
    stem = location.stem
    parts = set(re.split(r"[-_.]", stem))
    if parts & {"dev", "test", "tests", "docs", "lint", "ci"}:
        return "dev"
    if parts & {"prod", "production", "runtime"} and inherited != "dev":
        return "runtime"
    return inherited


def is_manifest(path):
    name = PurePosixPath(path).name.lower()
    return name in {"pyproject.toml", "setup.cfg", "setup.py"} or bool(
        re.fullmatch(r"requirements(?:[-_.][\w.-]+)?\.txt", name)
    )


def requirement(raw, path, scope, source):
    line = re.split(r"\s+#", raw.strip(), maxsplit=1)[0]
    line = re.sub(r"^(?:-e|--editable)\s+", "", line)
    line = re.sub(r"\s+--hash(?:=|\s+)\S+", "", line)
    if re.match(r"^(?:git\+|https?://)", line):
        egg = parse_qs(urlsplit(line).fragment).get("egg", [])
        if not egg:
            raise ValueError("Direct URL needs an explicit package name or #egg")
        line = f"{egg[0]} @ {line}"
    parsed = Requirement(line)
    return Dependency(
        canonicalize_name(parsed.name), f"@ {parsed.url}" if parsed.url else str(parsed.specifier),
        path, scope, source, "", str(parsed.marker or ""), raw,
    )


def validate_poetry_constraint(version):
    if not version or version.strip() == "*":
        return
    for clause in re.split(r"\s*(?:\|\||,)\s*|\s+(?=[~^<>=!])", version.strip()):
        match = re.fullmatch(r"(\^|~=|~|>=|<=|==|!=|>|<|=)?\s*([^\s<>=!~^|,]+)", clause)
        if not match:
            raise ValueError(f"Invalid Poetry version clause {clause!r}")
        operator, candidate = match.groups()
        wildcard = re.fullmatch(r"(?:(?:[0-9]+\.)+)?[xX*]", candidate)
        if wildcard:
            if operator not in (None, "=", "==", "!="):
                raise ValueError(f"Invalid Poetry wildcard clause {clause!r}")
        else:
            Version(candidate)


def poetry_dependency(name, value, path, scope, source):
    if isinstance(value, str):
        value = {"version": value}
    if not isinstance(value, dict):
        raise ValueError("Expected a Poetry version string or dependency table")
    refs = [key for key in ("git", "url", "path") if key in value]
    if len(refs) > 1 or not (refs or "version" in value):
        raise ValueError("Expected a version or one direct reference")
    for key in ("version", "python", "platform", "markers", "git", "url", "path",
                "rev", "tag", "branch", "subdirectory"):
        if key in value and not isinstance(value[key], str):
            raise ValueError(f"Expected a string in {key}")
    version = value.get("version", "")
    validate_poetry_constraint(version)
    validate_poetry_constraint(value.get("python", ""))
    if refs:
        key = refs[0]
        version = f"@ {'git+' if key == 'git' else ''}{value[key]}"
        if key == "git":
            ref = next((value[k] for k in ("rev", "tag", "branch") if k in value), "")
            if ref:
                version += f"@{ref}"
        if "subdirectory" in value:
            version += f"#subdirectory={value['subdirectory']}"
    marker = value.get("markers", "")
    if value.get("platform"):
        platform = json.dumps(value["platform"], ensure_ascii=False)
        marker = f"({marker}) and sys_platform == {platform}" if marker else f"sys_platform == {platform}"
    if marker:
        from packaging.markers import Marker
        marker = str(Marker(marker))
    scope = "optional" if value.get("optional") and scope == "runtime" else scope
    return Dependency(canonicalize_name(name, validate=True), version, path, scope,
                      source, value.get("python", ""), marker, json.dumps(value, ensure_ascii=False))


def parse_metadata(content, path, emit, issue):
    def declarations(items, scope, source):
        if not isinstance(items, list):
            issue(path, "PARSE_FAILED", f"{source}: expected a list")
            return
        for raw in items:
            try:
                emit(requirement(raw, path, scope, source))
            except (ValueError, AttributeError) as exc:
                issue(path, "PARSE_FAILED", f"{raw!r}: {exc}")

    def poetry_table(table, scope, source):
        if not isinstance(table, dict):
            issue(path, "PARSE_FAILED", f"{source}: expected a table")
            return
        for name, raw in table.items():
            if canonicalize_name(name) == "python":
                continue
            for variant in raw if isinstance(raw, list) else [raw]:
                try:
                    emit(poetry_dependency(name, variant, path, scope, source))
                except (ValueError, InvalidName) as exc:
                    issue(path, "PARSE_FAILED", f"{name} = {variant!r}: {exc}")

    if path.lower().endswith("/setup.py") or path.lower() == "setup.py":
        tree = ast.parse(content, filename=path)
        setup_calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                       and ((isinstance(node.func, ast.Name) and node.func.id == "setup")
                            or (isinstance(node.func, ast.Attribute) and node.func.attr == "setup"
                                and isinstance(node.func.value, ast.Name)
                                and node.func.value.id in {"setuptools", "distutils"}))]
        if len(setup_calls) != 1:
            issue(path, "UNSUPPORTED_FORMAT", "Expected one statically identifiable setup() call")
            return
        setup_call = setup_calls[0]
        for keyword in setup_call.keywords:
            if keyword.arg not in (None, "install_requires", "extras_require"):
                continue
            try:
                if keyword.arg is None:
                    raise ValueError("Expanded setup() arguments")
                expression = keyword.value
                if keyword.arg == "install_requires" and isinstance(expression, ast.Name):
                    name = expression.id
                    # Only resolve a module-level literal with no other explicit uses.
                    references = [node for node in ast.walk(tree)
                                  if isinstance(node, ast.Name) and node.id == name]
                    for statement in tree.body:
                        if isinstance(statement, ast.Expr) and statement.value is setup_call:
                            break
                        if (len(references) == 2 and isinstance(statement, ast.Assign)
                                and len(statement.targets) == 1
                                and statement.targets[0] in references
                                and isinstance(statement.value, (ast.List, ast.Tuple))):
                            expression = statement.value
                    else:
                        expression = keyword.value
                value = ast.literal_eval(expression)
                if keyword.arg == "install_requires":
                    declarations(list(value) if isinstance(value, tuple) else value,
                                 "runtime", "setup.py.install_requires")
                elif isinstance(value, dict):
                    for group, items in value.items():
                        declarations(list(items) if isinstance(items, tuple) else items,
                                     "optional", f"setup.py.extras.{group}")
                else:
                    raise ValueError("Expected extras_require mapping")
            except (ValueError, TypeError):
                issue(path, "UNSUPPORTED_FORMAT",
                      f"setup.py {keyword.arg or '**kwargs'} requires evaluation")
        return

    if path.endswith("setup.cfg"):
        config = configparser.ConfigParser(interpolation=None)
        config.read_string(content)
        declarations(
            [line.strip() for line in config.get("options", "install_requires", fallback="").splitlines()
             if line.strip()], "runtime", "setup.cfg.install_requires")
        if config.has_section("options.extras_require"):
            for group, raw in config.items("options.extras_require"):
                declarations([line.strip() for line in raw.splitlines() if line.strip()],
                             "optional", f"setup.cfg.extras.{group}")
        return

    data = tomllib.loads(content)
    project = data.get("project", {})
    groups = data.get("dependency-groups", {})
    if not isinstance(groups, dict):
        issue(path, "PARSE_FAILED", "PEP 735 dependency-groups must be a table")
        groups = {}
    normalized = {}
    for group, items in groups.items():
        key = canonicalize_name(group)
        if key in normalized:
            issue(path, "PARSE_FAILED", f"Duplicate PEP 735 group name {group!r}")
        normalized[key] = items

    for group in normalized:
        queue = [group]
        visited = set()
        scope = file_scope(f"requirements-{group}.txt")
        if scope == "runtime":
            scope = "unknown"
        source = f"pep735.group.{group}"
        while queue:
            key = queue.pop(0)
            if key in visited:
                continue
            visited.add(key)
            items = normalized.get(key)
            if not isinstance(items, list):
                issue(path, "PARSE_FAILED", f"{source}: missing or invalid group {key!r}")
                continue
            for item in items:
                if isinstance(item, dict) and set(item) == {"include-group"} and isinstance(item["include-group"], str):
                    included = canonicalize_name(item["include-group"])
                    if included == group:
                        issue(path, "PARSE_FAILED", f"{source}: group include cycle")
                    else:
                        queue.append(included)
                else:
                    declarations([item], scope, source)
    for field in ("dependencies", "optional-dependencies"):
        if field in project.get("dynamic", []):
            issue(path, "UNSUPPORTED_FORMAT", f"Dynamic project.{field} requires build metadata")
    declarations(project.get("dependencies", []), "runtime", "pep621.dependencies")
    for group, items in project.get("optional-dependencies", {}).items():
        declarations(items, "optional", f"pep621.optional.{group}")
    poetry = data.get("tool", {}).get("poetry", {})
    poetry_table(poetry.get("dependencies", {}), "runtime", "poetry.dependencies")
    poetry_table(poetry.get("dev-dependencies", {}), "dev", "poetry.dev-dependencies")
    for name, group in poetry.get("group", {}).items():
        scope = file_scope(f"requirements-{name}.txt")
        if scope != "dev":
            scope = "optional" if group.get("optional") else "dev"
        poetry_table(group.get("dependencies", {}), scope, f"poetry.group.{name}")

