import argparse
import base64
import configparser
import hashlib
import io
import json
import os
import posixpath
import re
import sqlite3
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
from pathlib import PurePosixPath
from urllib.parse import quote

import requests

from database.migrate_dependencies import DB_PATH
from services.dependency_formats import file_scope, is_manifest, parse_metadata, requirement

MAX_DEPTH = 3
MAX_FILES = 40
EXCLUDED = {".venv", "venv", "node_modules", "tests", "docs", "build", "dist"}
INCLUDE = re.compile(r"""^(--requirement|--constraint|-r|-c)(?:\s+|=)?\s*(.+)$""")


def constraint_status(*versions):
    """Prove contradictions using bounds, or prove compatibility with a witness."""
    try:
        specs = SpecifierSet(",".join(filter(None, versions)))
    except InvalidSpecifier:
        return "unconfirmed"
    lower, upper = [], []
    candidates = {Version("0"), Version("1")}
    for spec in specs:
        if spec.operator == "===":
            continue
        point = Version(spec.version.removesuffix(".*"))
        candidates.update({point, Version(f"{point.major + 1}"), Version(f"{point}.post1")
                           if point.post is None and point.dev is None and not point.local else point})
        if spec.operator in {">", ">=", "~="}:
            lower.append((point, spec.operator == ">"))
        if spec.operator in {"<", "<="}:
            upper.append((point, spec.operator == "<"))
        if spec.operator == "~=":
            prefix = list(point.release[:-1])
            prefix[-1] += 1
            upper.append((Version(f"{point.epoch}!" + ".".join(map(str, prefix))), True))
        if spec.operator == "==" and "*" not in spec.version:
            # Public pins also admit local builds. Compare public versions for bounds.
            public = Version(point.public)
            lower.append((public, False))
            upper.append((public, False))
            if any(other.operator != "===" and
                   (point.local or not Version(other.version.removesuffix(".*")).local)
                   and not other.contains(point, prereleases=True) for other in specs):
                return "conflict"
    if lower and upper:
        start, start_open = max(lower)
        end, end_open = min(upper, key=lambda bound: (bound[0], not bound[1]))
        if start > end or (start == end and (start_open or end_open)):
            return "conflict"
    if any(specs.contains(candidate, prereleases=True) for candidate in candidates):
        return "compatible"
    return "unconfirmed"


def poetry_specifiers(version):
    if version.strip() == "*":
        return ""
    clauses = []
    for clause in re.split(r"\s*,\s*|\s+(?=[~^<>=!])", version.strip()):
        if clause.startswith("^") or (clause.startswith("~") and not clause.startswith("~=")):
            point = Version(clause[1:].strip())
            release = list(point.release)
            index = (next((i for i, value in enumerate(release) if value), len(release) - 1)
                     if clause[0] == "^" else min(1, len(release) - 1))
            upper = release[:index + 1]
            upper[-1] += 1
            clauses.extend([f">={point}", f"<{point.epoch}!" + ".".join(map(str, upper))])
        elif clause:
            if clause.startswith("=") and not clause.startswith("=="):
                clause = "=" + clause
            if clause[0] not in "<>=!~":
                clause = "==" + clause
            clauses.append(re.sub(r"[xX]$", "*", clause))
    return ",".join(clauses)


def opposite_markers(left, right):
    comparison = r'(python_version|python_full_version) (<=|>=|==|!=|<|>) ("[^"]+")'
    first, second = re.fullmatch(comparison, left), re.fullmatch(comparison, right)
    if first and second:
        variable, operator, version = first.groups()
        complement = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}
        return second.groups() == (variable, complement[operator], version)
    return False


def requirement_lines(content):
    pending = []
    start = 1
    for number, line in enumerate(content.splitlines(keepends=True), 1):
        if not pending:
            start = number
        pending.append(line)
        if not line.endswith(("\\\n", "\\\r\n")):
            yield start, "".join(pending).rstrip("\r\n")
            pending.clear()
    if pending:
        yield start, "".join(pending).rstrip("\r\n")


def extract_dependencies(tree, fetch, truncated=False, *, max_files=MAX_FILES, repository=None):
    manifests = sorted((p for p in tree if is_manifest(p)),
                       key=lambda p: (p.count("/"), p))
    selected = []
    skipped = []
    excluded_build = set()
    for path in manifests:
        parts = PurePosixPath(path).parts[:-1]
        if len(parts) > MAX_DEPTH:
            continue
        if EXCLUDED.intersection(parts):
            parent = PurePosixPath(path).parent
            if not any(str(parent / name) in tree for name in ("pyproject.toml", "setup.cfg", "setup.py")):
                if "build" in parts:
                    excluded_build.add(path)
                    skipped.append({"path": path, "reason": "EXCLUDED_BUILD_DIRECTORY"})
                continue
        selected.append(path)
    dependencies = {}
    files = set()
    issues = []
    contents = {}
    seen = set()
    parsed_cache = {}
    diagnostics = []
    roots = {}
    constraint_paths = set()
    constraint_declarations = {}
    includes = {}

    def issue(path, kind, detail):
        issues.append({"path": path, "reason": kind, "detail": detail})

    def emit(dep):
        dep = replace(dep, scope=file_scope(dep.path, dep.scope))
        key = (dep.name, dep.version, dep.path, dep.scope, dep.source, dep.python, dep.marker)
        if key not in dependencies:
            dependencies[key] = dep
        elif dep.raw not in dependencies[key].raw.splitlines():
            dependencies[key] = replace(dependencies[key], raw=dependencies[key].raw + "\n" + dep.raw)

    def read(path):
        if path not in contents:
            if len(contents) >= max_files:
                issue(path, "NESTED_MANIFEST", "Manifest file limit reached")
                return None
            try:
                contents[path] = fetch(path)
            except (ValueError, KeyError, requests.RequestException) as exc:
                contents[path] = None
                issue(path, "FETCH_FAILED", str(exc))
        return contents[path]

    def requirements(path, scope, stack=(), constraint=False):
        if path in stack or len(stack) > MAX_DEPTH:
            issue(path, "PARSE_FAILED", "Include cycle or maximum include depth reached")
            return [], []
        scope = file_scope(path, scope)
        key = (path, scope, constraint)
        cache_key = (*key, stack)
        if cache_key in parsed_cache:
            return parsed_cache[cache_key]
        seen.add(key)
        content = read(path)
        if content is None:
            return [], []
        parsed = []
        limits = []
        files.add(path)
        for number, raw in requirement_lines(content):
            folded = re.sub(r"\\\r?\n", " ", raw)
            line = re.split(r"\s+#", folded.strip(), maxsplit=1)[0]
            if not line or line.startswith("#"):
                continue
            match = INCLUDE.fullmatch(line)
            if match:
                target = posixpath.normpath(posixpath.join(posixpath.dirname(path),
                                                           match[2].strip("'\042")))
                if target not in tree:
                    issue(path, "FETCH_FAILED", f"Line {number}: unavailable include {target}")
                    continue
                is_constraint = constraint or match[1] in ("-c", "--constraint")
                includes[(path, number, scope, is_constraint)] = {
                    "path": path, "target": target, "line": number, "raw": raw,
                    "scope": file_scope(target, scope), "constraint": is_constraint,
                }
                if is_constraint:
                    constraint_paths.add(target)
                declarations, constraints = requirements(target, scope, (*stack, path), is_constraint)
                parsed.extend(declarations)
                limits.extend(constraints)
                continue
            if line.startswith(("--index-url", "--extra-index-url", "--find-links",
                                "--trusted-host", "--no-index", "--require-hashes",
                                "--only-binary", "--no-binary", "-i ", "-f ")):
                continue
            install = re.sub(r"^(?:-e|--editable)(?:\s+|=)", "", line)
            local = re.fullmatch(r"(\.{1,2}(?:/\.\.)?/?)(?:\[[^\]]+\])?", install)
            if local:
                target = posixpath.normpath(posixpath.join(posixpath.dirname(path), local[1]))
                if target != ".." and not target.startswith("../"):
                    skipped.append({"path": path, "line": number, "declaration": line,
                                    "reason": "LOCAL_PROJECT_INSTALL"})
                    continue
            github_self = re.fullmatch(
                r"git\+https://github\.com/([^/]+/[^/@#]+?)(?:\.git)?(?:@[^#\s]+)?/?",
                install, re.IGNORECASE,
            )
            if repository and github_self and github_self[1].lower() == repository.lower():
                skipped.append({"path": path, "line": number, "declaration": line,
                                "reason": "REPOSITORY_SELF_INSTALL"})
                continue
            if re.match(r"^(?:(?:sudo\s+)?(?:apt-get|apt)\s|python[\d.]*\s+-m\s+pip\s)", line):
                issue(path, "UNSUPPORTED_FORMAT", f"Line {number}: shell command in requirements: {line}")
                continue
            try:
                parsed.append(replace(requirement(folded, path, scope, "requirements"), raw=raw))
            except (ValueError, AttributeError) as exc:
                issue(path, "PARSE_FAILED", f"Line {number}: {exc}")
        result = ([], parsed + limits) if constraint else (parsed, limits)
        if constraint:
            for dep in parsed:
                constraint_declarations[(dep.path, dep.raw)] = {
                    "path": dep.path, "raw": dep.raw, "name": dep.name,
                    "version": dep.version, "marker": dep.marker,
                }
        parsed_cache[cache_key] = result
        return result

    def diagnose(name, status, declarations):
        entry = {"name": name, "status": status, "declarations": [
            {"path": d.path, "raw": d.raw, "version": d.version,
             "marker": d.marker, "python": d.python, "source": d.source}
            for d in declarations]}
        if entry not in diagnostics:
            diagnostics.append(entry)

    def apply_constraints(dep, limits):
        matches = list(dict.fromkeys(limit for limit in limits if limit.name == dep.name
                                     and not opposite_markers(dep.marker, limit.marker)))
        if not matches:
            emit(dep)
            return
        if dep.version.startswith("@") or any(limit.version.startswith("@") for limit in matches):
            diagnose(dep.name, "unconfirmed", [dep, *matches])
            emit(dep)
            return
        unconditional = [limit for limit in matches if not limit.marker or limit.marker == dep.marker]
        conditional = {limit.marker for limit in matches if limit not in unconditional}
        if len(conditional) > 1:
            diagnose(dep.name, "unconfirmed", [dep, *matches])
        for marker in ["", *sorted(conditional)]:
            applied = unconditional + [limit for limit in matches if marker and limit.marker == marker]
            version = ",".join(sorted(set(filter(None, [dep.version, *(d.version for d in applied)]))))
            condition = dep.marker
            if marker:
                condition = f"({condition}) and ({marker})" if condition else marker
            status = constraint_status(version)
            if status != "compatible":
                diagnose(dep.name, status if not (marker and dep.marker) else "unconfirmed",
                         [dep, *applied])
            if status == "conflict" and not marker:
                issue(dep.path, "PARSE_FAILED", f"{dep.name}: conflicting constraints {version}")
                return
            raw = dep.raw + "".join(f"\n-c {limit.path}: {limit.raw}" for limit in applied)
            emit(replace(dep, version=version, marker=condition, raw=raw))

    if truncated:
        issue("", "NESTED_MANIFEST", "GitHub returned a truncated tree")
    for path in sorted(selected, key=lambda p: (file_scope(p) == "unknown", p.count("/"), p)):
        if PurePosixPath(path).name.lower() in ("pyproject.toml", "setup.cfg", "setup.py"):
            content = read(path)
            if content is not None:
                try:
                    parse_metadata(content, path, emit, issue)
                    files.add(path)
                except (ValueError, AttributeError, TypeError, SyntaxError, configparser.Error) as exc:
                    issue(path, "PARSE_FAILED", str(exc))
        else:
            scope = file_scope(path)
            already_parsed = ((path, scope, False) in seen or
                              (scope == "unknown" and any(key[0] == path for key in seen)))
            if not already_parsed:
                roots[path] = requirements(path, scope)

    for path, (declarations, limits) in roots.items():
        if path not in constraint_paths:
            for dep in declarations:
                apply_constraints(dep, limits)

    groups = {}
    for dep in dependencies.values():
        key = (PurePosixPath(dep.path).parent, dep.name,
               "runtime" if dep.scope == "unknown" else dep.scope)
        groups.setdefault(key, []).append(dep)
    for group in groups.values():
        conditions = {(dep.marker, dep.python) for dep in group}
        if len(conditions) > 1:
            diagnose(group[0].name, "unconfirmed", group)
        for marker, python in sorted(conditions):
            declarations = [d for d in group if (d.marker, d.python) == (marker, python)]
            if len({d.version for d in declarations if d.version}) < 2:
                continue
            try:
                versions = [poetry_specifiers(d.version) if d.source.startswith("poetry.")
                            else d.version for d in declarations]
                status = constraint_status(*versions)
            except InvalidVersion:
                status = "unconfirmed"
            if status != "compatible":
                diagnose(group[0].name, status, declarations)
    reason = None
    if not dependencies:
        observed = {error["reason"] for error in issues}
        reason = next((kind for kind in ("FETCH_FAILED", "PARSE_FAILED", "UNSUPPORTED_FORMAT", "NESTED_MANIFEST")
                       if kind in observed), None)
        unscanned = [path for path in manifests if path not in excluded_build]
        if reason is None:
            reason = ("EMPTY_DEPENDENCIES" if files else
                      "NESTED_MANIFEST" if unscanned else "NO_MANIFEST")
        if not issues:
            detail = {
                "NO_MANIFEST": ("Only excluded build manifests found" if excluded_build
                                else "No supported manifest in GitHub tree"),
                "NESTED_MANIFEST": f"Outside search scope: {', '.join(unscanned[:MAX_FILES])}",
                "EMPTY_DEPENDENCIES": "Scanned manifests contain no supported declarations",
            }[reason]
            issue("", reason, detail)
    return list(dependencies.values()), {
        "files": sorted(files), "issues": issues, "reason": reason, "skipped": skipped,
        "constraint_diagnostics": diagnostics, "constraints": list(constraint_declarations.values()),
        "includes": list(includes.values()),
    }


class GitHubManifests:
    def __init__(self, session, archive_mib=24, archive_seconds=35, max_files=MAX_FILES):
        self.session = session
        self.archive_mib = archive_mib
        self.archive_seconds = archive_seconds
        self.max_files = max_files
        self.headers = {"User-Agent": "OpenPick"}
        token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
        if token:
            self.headers["Authorization"] = f"Bearer {token}"

    def scan_archive(self, name):
        # A ZIP provides a single consistent default-branch snapshot if the API quota is exhausted.
        archive = io.BytesIO()
        url = f"https://codeload.github.com/{name}/zip/HEAD"
        deadline = time.monotonic() + self.archive_seconds
        with self.session.get(url, stream=True, timeout=(8, 10)) as response:
            response.raise_for_status()
            for block in response.iter_content(65536):
                if archive.tell() + len(block) > self.archive_mib * 1024 * 1024 or time.monotonic() > deadline:
                    raise ValueError(f"GitHub archive exceeded {self.archive_mib} MiB or {self.archive_seconds} seconds")
                archive.write(block)
        with zipfile.ZipFile(archive) as snapshot:
            tree = {entry.filename.split("/", 1)[1]: entry for entry in snapshot.infolist()
                    if "/" in entry.filename and not entry.is_dir()
                    and entry.external_attr >> 28 != 0xA}

            def fetch(path):
                entry = tree[path]
                if entry.file_size > 1_000_000:
                    raise ValueError("Manifest exceeds 1 MB")
                return snapshot.read(entry).decode("utf-8-sig")

            return extract_dependencies(tree, fetch, max_files=self.max_files, repository=name)

    def scan(self, name, archive_only=False):
        if archive_only:
            return self.scan_archive(name)
        api = f"https://api.github.com/repos/{name}/git/trees/HEAD"
        response = self.session.get(api, params={"recursive": "1"}, headers=self.headers, timeout=12)
        if response.status_code in (403, 429) and response.headers.get("X-RateLimit-Remaining") == "0":
            return self.scan_archive(name)
        response.raise_for_status()
        data = response.json()
        tree = {entry["path"]: entry for entry in data["tree"]
                if entry["type"] == "blob" and entry["mode"] in {"100644", "100755"}}

        def fetch(path):
            if tree[path].get("size", 0) > 1_000_000:
                raise ValueError("Manifest exceeds 1 MB")
            url = f"https://raw.githubusercontent.com/{name}/HEAD/{quote(path)}"
            sha = tree[path]["sha"]
            try:
                response = self.session.get(url, timeout=12)
                response.raise_for_status()
                blob = response.content
                digest = hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
                if digest == sha:
                    return blob.decode("utf-8-sig")
            except requests.RequestException:
                pass
            response = self.session.get(f"https://api.github.com/repos/{name}/git/blobs/{sha}",
                                        headers=self.headers, timeout=12)
            response.raise_for_status()
            return base64.b64decode(response.json()["content"]).decode("utf-8-sig")

        return extract_dependencies(tree, fetch, data.get("truncated", False),
                                    max_files=self.max_files, repository=name)


def save_scan(conn, repo_id, dependencies, report):
    with conn:
        conn.execute("INSERT OR REPLACE INTO dependency_scans VALUES (?, ?)",
                     (repo_id, json.dumps(report, ensure_ascii=False)))
        fetch_failed = any(issue["reason"] in {"FETCH_FAILED", "NESTED_MANIFEST"} for issue in report["issues"])
        if not fetch_failed:
            conn.execute("DELETE FROM repo_dependencies WHERE repository_id=? AND source_type != 'legacy'",
                         (repo_id,))
        conn.executemany("""INSERT INTO repo_dependencies
            (repository_id, dependency_name, ecosystem, version_constraint, source_file,
             dependency_scope, confidence, source_type, python_condition, environment_marker,
             raw_declaration) VALUES (?, ?, 'pypi', ?, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT DO UPDATE SET raw_declaration=excluded.raw_declaration""",
                         [(repo_id, d.name, d.version, d.path, d.scope,
                           "low" if d.scope == "unknown" else
                           "medium" if d.source == "requirements" else "high",
                           d.source, d.python, d.marker, d.raw) for d in dependencies])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--repo", action="append", help="Scan only the specified owner/repo")
    parser.add_argument("--archive-only", action="store_true", help="Use bounded GitHub ZIP snapshots")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--archive-mib", type=int, default=24)
    parser.add_argument("--archive-seconds", type=int, default=35)
    parser.add_argument("--retry-fetch-failed", action="store_true")
    parser.add_argument("--max-files", type=int, default=MAX_FILES)
    args = parser.parse_args()
    if not 1 <= args.max_files <= 250:
        parser.error("--max-files must be between 1 and 250")
    if not 1 <= args.archive_mib <= 128 or not 1 <= args.archive_seconds <= 120:
        parser.error("archive limits must be 1-128 MiB and 1-120 seconds")
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be between 1 and 8")
    with closing(sqlite3.connect(args.db)) as conn, ThreadPoolExecutor(max_workers=args.workers) as pool:
        conn.execute("PRAGMA foreign_keys=ON")
        repositories = conn.execute("""SELECT id, full_name FROM repositories
            WHERE language='Python' ORDER BY stars DESC""").fetchall()
        repositories = [(repo_id, name) for repo_id, name in repositories
                        if not args.repo or name in args.repo]

        if args.retry_fetch_failed:
            failed = {row[0] for row in conn.execute("""SELECT repository_id FROM dependency_scans
                WHERE EXISTS (SELECT 1 FROM json_each(report, '$.issues')
                              WHERE json_extract(value, '$.reason') = 'FETCH_FAILED')""")}
            repositories = [item for item in repositories if item[0] in failed]

        def scan(item):
            repo_id, name = item
            try:
                with requests.Session() as session:
                    scanner = GitHubManifests(session, args.archive_mib, args.archive_seconds, args.max_files)
                    dependencies, report = scanner.scan(name, args.archive_only)
            except (requests.RequestException, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
                dependencies = []
                report = {"files": [], "reason": "FETCH_FAILED", "issues": [
                    {"path": "", "reason": "FETCH_FAILED", "detail": str(exc)}
                ]}
            return repo_id, name, dependencies, report

        for repo_id, name, dependencies, report in pool.map(scan, repositories):
            save_scan(conn, repo_id, dependencies, report)
            outcome = report["reason"] or ("PARTIAL" if report["issues"] else "RESOLVED")
            print(f"{name}: {len(dependencies)} declarations, {outcome}", flush=True)


if __name__ == "__main__":
    main()
