"""Project-to-package graph over the dependency engine's saved declarations."""

import hashlib
import json
import sqlite3
from collections.abc import Iterable
from dataclasses import asdict
from datetime import datetime, timezone

from packaging.utils import canonicalize_name

from algorithms.dependency_evidence import DependencyType, EvidenceStatus
from algorithms.dependency_engine import (
    Applicability, DeclarationStatus, Scenario, analyze_scenario,
    analyze_version_constraints, load_declarations,
)


class DependencyGraph:
    """One analysis context with parallel, individually traceable declaration edges."""

    def __init__(self, repositories, declarations, scenario, **environment):
        self._repositories = {row["repository_id"]: row for row in repositories}
        self._declarations = {row.dependency_id: row for row in declarations}
        self._decisions = analyze_scenario(declarations, scenario, **environment)
        self._versions = analyze_version_constraints(declarations, scenario, **environment)
        versions_by_id = {dep_id: result for result in self._versions for dep_id in result.declaration_ids}
        self._nodes = {
            f"repository:{repo_id}": {"id": f"repository:{repo_id}", "type": "repository",
                                     "label": row["full_name"], "attributes": row}
            for repo_id, row in self._repositories.items()
        }
        self._edges = []
        for decision in self._decisions:
            declaration = decision.declaration
            package = declaration.canonical_package_name or declaration.stored_package_name
            package_key = json.dumps([declaration.ecosystem, package], separators=(",", ":"))
            target = f"package:{package_key}"
            self._nodes.setdefault(target, {
                "id": target, "type": "package", "label": package,
                "attributes": {"ecosystem": declaration.ecosystem,
                               "normalized_package_name": declaration.canonical_package_name},
            })
            version = versions_by_id.get(declaration.dependency_id)
            self._edges.append({
                **asdict(declaration),
                "id": f"dependency:{declaration.dependency_id}",
                "source": f"repository:{declaration.repository_id}", "target": target,
                "relation_type": declaration.relation_type,
                "package_name": declaration.original_package_name or declaration.stored_package_name,
                "normalized_package_name": declaration.canonical_package_name,
                "applicability_status": decision.applicability_status.value,
                "evaluation_reason": decision.evaluation_reason,
                "optional_group": decision.declaration_optional_group,
                "version_analysis_status": version.status.value if version else "not_evaluated",
                "version_analysis_reason": version.reason if version else "scenario_excluded",
                "in_conflict_core": bool(version and declaration.dependency_id in version.conflict_declaration_ids),
            })
        raw = {"format": 1, "repositories": repositories,
               "declarations": [asdict(row) for row in declarations]}
        serialized = json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        self._metadata = {
            "repository_ids": sorted(self._repositories),
            "scenario": Scenario(scenario).value, **environment,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "dataset_version": "sha256:" + hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
        }

    def direct_dependencies(self, repository_id=None, *, scope=None, package_name=None,
                            applicable_only=False):
        """Filter edges by project, declared scope, package identity or applicability."""
        if scope is not None and scope not in {"runtime", "dev", "optional", "unknown"}:
            raise ValueError(f"unknown dependency scope: {scope}")
        package = canonicalize_name(package_name, validate=True) if package_name is not None else None
        return [edge.copy() for edge in self._edges
                if (repository_id is None or edge["repository_id"] == repository_id)
                and (scope is None or edge["dependency_scope"] == scope)
                and (package is None or edge["normalized_package_name"] == package)
                and (not applicable_only or edge["applicability_status"] == Applicability.APPLICABLE)]

    def repositories_using(self, package_name, **filters):
        """Return each matching repository once. Use direct_dependencies for individual constraints."""
        ids = {edge["repository_id"] for edge in self.direct_dependencies(package_name=package_name, **filters)}
        return [self._repositories[repo_id].copy() for repo_id in sorted(ids)]

    def conflicts(self, repository_id):
        return [result for result in self._versions
                if result.repository_id == repository_id and result.conflict_declaration_ids]

    def insufficient_evidence(self, repository_id=None):
        """Include evidence gaps and unresolved applicability or version judgments."""
        return [edge for edge in self.direct_dependencies(repository_id)
                if edge["status"] != DeclarationStatus.RESOLVED
                or edge["applicability_status"] == Applicability.UNCONFIRMED
                or edge["version_analysis_status"] == "unconfirmed"]

    def declaration(self, dependency_id):
        """Return the complete immutable source declaration, including excluded entries."""
        return self._declarations.get(dependency_id)

    def dependency_counts(self, **filters):
        counts = {repo_id: {"declarations": 0, "unique_packages": 0}
                  for repo_id in self._repositories}
        targets = {repo_id: set() for repo_id in counts}
        for edge in self.direct_dependencies(**filters):
            repo_id = edge["repository_id"]
            counts[repo_id]["declarations"] += 1
            targets[repo_id].add(edge["target"])
        for repo_id, packages in targets.items():
            counts[repo_id]["unique_packages"] = len(packages)
        return counts

    def with_transitive(self, *, metadata=(), resolutions=()):
        """Attach independent evidence layers without changing the direct graph."""
        return ExtendedDependencyGraph(self, metadata, resolutions)

    def to_dict(self, **filters):
        """Export a JSON-ready directed multigraph and its analysis context."""
        edges = self.direct_dependencies(**filters)
        repository_id = filters.get("repository_id")
        visible = {edge["target"] for edge in edges}
        visible.update(f"repository:{repo_id}" for repo_id in self._repositories
                       if repository_id is None or repo_id == repository_id)
        return {
            "nodes": [{**node, "attributes": node["attributes"].copy()}
                      for key, node in self._nodes.items() if key in visible],
            "edges": edges,
            "graph_metadata": {**self._metadata, "repository_ids": self._metadata["repository_ids"].copy(),
                               "filters": filters.copy()},
        }


def build_dependency_graph(
    conn: sqlite3.Connection, *, repository_ids: Iterable[int] | None = None,
    scenario: Scenario | str = Scenario.AUDIT, selected_optional_group: str | None = None,
    selected_optional_groups: Iterable[str] = (), target_python_version: str | None = None,
    target_platform: str | None = None, platform_machine: str | None = None,
    implementation_name: str | None = None,
) -> DependencyGraph:
    """Read saved declarations from an SQLite snapshot without writing to the database."""
    selected = None if repository_ids is None else set(repository_ids)
    conn.execute("SAVEPOINT dependency_graph_snapshot")
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(repositories)")}
        url = "html_url" if "html_url" in columns else "NULL"
        repositories = [
            {"repository_id": repo_id, "full_name": name, "github_url": github_url}
            for repo_id, name, github_url in conn.execute(f"SELECT id, full_name, {url} FROM repositories ORDER BY id")
            if selected is None or repo_id in selected
        ]
        available = {row["repository_id"] for row in repositories}
        if selected is not None and available != selected:
            raise ValueError(f"unknown repository IDs: {sorted(selected - available)}")
        declarations = [row for row in load_declarations(conn) if row.repository_id in available]
    finally:
        conn.execute("RELEASE dependency_graph_snapshot")
    if isinstance(selected_optional_groups, str):
        raise ValueError("selected_optional_groups must be a collection of group names")
    return DependencyGraph(
        repositories, declarations, scenario, selected_optional_group=selected_optional_group,
        selected_optional_groups=tuple(selected_optional_groups), target_python_version=target_python_version,
        target_platform=target_platform, platform_machine=platform_machine,
        implementation_name=implementation_name,
    )


class ExtendedDependencyGraph:
    """Query a specific metadata snapshot or resolver run, with separate edge counts."""

    def __init__(self, direct, metadata, resolutions):
        self._direct = direct
        self._metadata = {}
        self._runs = {}
        for result in metadata:
            if result.snapshot is None:
                continue
            if any(edge.dependency_type != DependencyType.METADATA or edge.snapshot != result.snapshot
                   for edge in result.edges):
                raise ValueError("metadata edges must reference their metadata snapshot")
            key = self._evidence_id(result.snapshot)
            self._metadata[key] = result
        for result in resolutions:
            request = result.request
            if request.repository_id not in direct._repositories:
                raise ValueError("resolver project is outside the graph")
            if request.dataset_version != direct._metadata["dataset_version"]:
                raise ValueError("resolver dataset version differs from the direct graph")
            for dependency_id in request.dependency_ids:
                declaration = direct.declaration(dependency_id)
                if declaration is None or declaration.repository_id != request.repository_id:
                    raise ValueError("resolver declaration is outside the project")
            if any(edge.dependency_type != DependencyType.RESOLVED or edge.snapshot != result.snapshot
                   or edge.resolution_environment != request.environment for edge in result.edges):
                raise ValueError("resolved edges must reference their run and environment")
            key = self._digest(asdict(result))
            self._runs[key] = result

    @staticmethod
    def _digest(payload):
        return "sha256:" + hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def _evidence_id(self, snapshot):
        return self._digest(asdict(snapshot))

    def resolution_ids(self, repository_id=None):
        return tuple(key for key, run in self._runs.items()
                     if repository_id is None or run.request.repository_id == repository_id)

    def metadata_ids(self):
        return tuple(self._metadata)

    def metadata_dependencies(self, snapshot_id):
        return self._metadata[snapshot_id].edges

    def _paths(self, run_id, starts, *, max_depth=100):
        if max_depth < 1:
            raise ValueError("max_depth must be positive")
        adjacency = {}
        for edge in self._runs[run_id].edges:
            adjacency.setdefault(edge.source_package, []).append(edge)
        pending = [(start, frozenset({start}), ()) for start in reversed(starts)]
        while pending:
            parent, visited, path = pending.pop()
            for edge in reversed(adjacency.get(parent, ())):
                child = edge.target_package
                if child in visited:
                    continue
                if len(path) >= max_depth:
                    raise ValueError("dependency path exceeds max_depth")
                next_path = (*path, edge)
                yield next_path
                pending.append((child, visited | {child}, next_path))

    def project_tree(self, run_id, *, max_depth=100):
        run = self._runs[run_id]
        return {"resolution": run, "paths": tuple(self._paths(run_id, run.roots, max_depth=max_depth))}

    def package_dependencies(self, run_id, package, *, transitive=False):
        if transitive:
            return tuple(self._paths(run_id, (package,)))
        return tuple(edge for edge in self._runs[run_id].edges if edge.source_package == package)

    def dependency_paths(self, run_id, package, *, max_depth=100):
        run = self._runs[run_id]
        return tuple(path for path in self._paths(run_id, run.roots, max_depth=max_depth)
                     if path[-1].target_package == package)

    def indirectly_using(self, package):
        """Return project, run and evidence paths separately even across environments."""
        return tuple((run.request.repository_id, key, paths) for key, run in self._runs.items()
                     if (paths := self.dependency_paths(key, package)))

    def cycles(self, run_id):
        adjacency = {}
        run = self._runs[run_id]
        for edge in run.edges:
            adjacency.setdefault(edge.source_package, []).append(edge)
        cycles = []
        # Start each directed cycle at its lexicographically smallest node.
        for start in adjacency:
            pending = [(start, frozenset({start}), ())]
            while pending:
                parent, visited, path = pending.pop()
                for edge in adjacency.get(parent, ()):
                    target = edge.target_package
                    if target == start:
                        cycles.append((*path, edge))
                    elif target not in visited and target.node_id > start.node_id:
                        pending.append((target, visited | {target}, (*path, edge)))
        return tuple(cycles)

    def compare_resolutions(self, left_id, right_id):
        left, right = self._runs[left_id], self._runs[right_id]
        if left.request.repository_id != right.request.repository_id:
            raise ValueError("resolution comparison requires the same project")
        left_packages, right_packages = set(left.packages), set(right.packages)

        def links(run):
            return {(edge.source_package.node_id, edge.target_package.node_id, edge.raw_requirement)
                    for edge in run.edges}

        return {"left": left, "right": right,
                "comparable_packages": left.status == right.status == "success",
                "complete_paths": left.trace_complete and right.trace_complete,
                "only_left_packages": tuple(sorted(left_packages - right_packages, key=lambda p: p.node_id)),
                "only_right_packages": tuple(sorted(right_packages - left_packages, key=lambda p: p.node_id)),
                "only_left_links": tuple(sorted(links(left) - links(right))),
                "only_right_links": tuple(sorted(links(right) - links(left)))}

    def to_dict(self):
        payload = self._direct.to_dict()
        nodes = {node["id"]: node for node in payload["nodes"]}
        sources = {}
        direct_packages = {
            node["attributes"]["normalized_package_name"]: node["id"]
            for node in payload["nodes"] if node["type"] == "package"
            and node["attributes"]["ecosystem"] == "pypi"
            and node["attributes"]["normalized_package_name"] is not None
        }
        for edge in payload["edges"]:
            edge["evidence_status"] = (
                EvidenceStatus.VERIFIED if edge["status"] == DeclarationStatus.RESOLVED
                else EvidenceStatus.UNCONFIRMED
            )

        def add_package(package):
            node_id = package.node_id
            if package.version is None:
                node_id = direct_packages.get(package.name, node_id)
            nodes.setdefault(node_id, {"id": node_id, "type": "package", "label": (
                f"{package.name}@{package.version}" if package.version is not None else package.name),
                "attributes": asdict(package) | {"ecosystem": "pypi"}})
            return node_id

        def add_edges(context_id, edges):
            for index, edge in enumerate(edges):
                parent = add_package(edge.source_package)
                child = add_package(edge.target_package)
                environment = edge.resolution_environment
                payload["edges"].append({
                    "id": f"{context_id}:{index}", "source": parent, "target": child,
                    "source_package": edge.source_package.name,
                    "source_package_version": edge.source_package.version,
                    "target_package": edge.target_package.name,
                    "target_package_version": edge.target_package.version,
                    "relation_type": edge.dependency_type.value,
                    "version_constraint": edge.version_constraint, "environment_marker": edge.environment_marker,
                    "raw_requirement": edge.raw_requirement, "evidence_status": edge.evidence_status.value,
                    "source_type": edge.snapshot.source_type, "source_url": edge.snapshot.source_url,
                    "fetched_at": edge.snapshot.fetched_at,
                    "python_version": environment.python_version if environment else None,
                    "resolution_environment": asdict(environment) if environment else None,
                    "evidence_locator": edge.evidence_locator, "evidence_id": self._evidence_id(edge.snapshot),
                    "context_id": context_id,
                })

        contexts = {}
        for key, result in self._metadata.items():
            sources[key] = asdict(result.snapshot)
            contexts[key] = {"type": DependencyType.METADATA, "status": result.status, "reason": result.reason}
            if result.package.version is not None:
                add_package(result.package)
            add_edges(key, result.edges)
        for key, run in self._runs.items():
            evidence_id = self._evidence_id(run.snapshot) if run.snapshot else None
            if evidence_id:
                sources[evidence_id] = asdict(run.snapshot)
            contexts[key] = {"type": DependencyType.RESOLVED, "request": asdict(run.request),
                             "tool": run.tool_name, "tool_version": run.tool_version, "evidence_id": evidence_id,
                             "roots": [root.node_id for root in run.roots], "status": run.status,
                             "evidence_status": run.evidence_status, "reason": run.reason,
                             "trace_complete": run.trace_complete, "parent_trace": [asdict(link) for link in run.parent_trace]}
            for package in run.packages:
                add_package(package)
            add_edges(key, run.edges)
        payload["nodes"] = list(nodes.values())
        payload["evidence_sources"] = sources
        payload["evidence_contexts"] = contexts
        payload["graph_metadata"]["edge_counts_by_type"] = {
            kind.value: sum(edge["relation_type"] == kind for edge in payload["edges"])
            for kind in DependencyType
        }
        return payload

