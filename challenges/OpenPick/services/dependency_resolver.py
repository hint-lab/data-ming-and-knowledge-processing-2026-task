"""Read recorded pip resolutions through an injected, isolated backend."""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import Protocol

from packaging.markers import UndefinedComparison, UndefinedEnvironmentName
from packaging.requirements import Requirement

from algorithms.dependency_evidence import (
    DependencyType, EvidenceStatus, Package, PackageDependency, ResolutionEnvironment, SourceSnapshot,
)


class ResolutionStatus(StrEnum):
    SUCCESS = "success"
    CONFLICT = "conflict"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ResolutionRequest:
    repository_id: int
    dataset_version: str
    environment: ResolutionEnvironment
    requirements: tuple[str, ...]
    constraints: tuple[str, ...] = ()
    dependency_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ParentLink:
    parent: Package
    child: Package
    raw_requirement: str
    evidence_locator: str


@dataclass(frozen=True, slots=True)
class BackendResult:
    status: ResolutionStatus
    tool_version: str
    source_url: str
    raw_report: str
    links: tuple[ParentLink, ...] = ()
    trace_complete: bool = False
    reason: str | None = None


class IsolatedResolverBackend(Protocol):
    """Supply captured results. Future executing implementations must isolate all work."""

    def __call__(self, request: ResolutionRequest) -> BackendResult: ...


@dataclass(frozen=True, slots=True)
class ResolutionResult:
    request: ResolutionRequest
    status: ResolutionStatus
    evidence_status: EvidenceStatus
    reason: str | None
    tool_name: str
    tool_version: str | None
    snapshot: SourceSnapshot | None = None
    packages: tuple[Package, ...] = ()
    roots: tuple[Package, ...] = ()
    edges: tuple[PackageDependency, ...] = ()
    trace_complete: bool = False
    parent_trace: tuple[ParentLink, ...] = ()


class DependencyResolver:
    def __init__(self, backend: IsolatedResolverBackend):
        self._backend = backend

    def resolve(self, request: ResolutionRequest) -> ResolutionResult:
        try:
            capture = self._backend(request)
        except OSError:
            return ResolutionResult(request, ResolutionStatus.FAILED, EvidenceStatus.FAILED,
                                    "backend_error", "pip", None)
        if (not isinstance(capture, BackendResult) or not isinstance(capture.status, ResolutionStatus)
                or not all(isinstance(value, str)
                           for value in (capture.tool_version, capture.source_url, capture.raw_report))
                or not isinstance(capture.links, tuple)
                or not all(isinstance(link, ParentLink) and isinstance(link.parent, Package)
                           and isinstance(link.child, Package) and isinstance(link.raw_requirement, str)
                           and isinstance(link.evidence_locator, str) for link in capture.links)
                or type(capture.trace_complete) is not bool
                or (capture.reason is not None and not isinstance(capture.reason, str))):
            return ResolutionResult(request, ResolutionStatus.FAILED, EvidenceStatus.FAILED,
                                    "invalid_backend_result", "pip", None)
        snapshot = SourceSnapshot("pip_report", capture.source_url,
                                  datetime.now(timezone.utc).isoformat(), capture.raw_report, "pip-report-1")
        if capture.status != ResolutionStatus.SUCCESS:
            evidence = EvidenceStatus.VERIFIED if (
                capture.status == ResolutionStatus.CONFLICT and capture.reason
                and capture.raw_report and capture.tool_version and capture.source_url
            ) else EvidenceStatus.FAILED
            return ResolutionResult(request, capture.status, evidence, capture.reason or "missing_diagnostic",
                                    "pip", capture.tool_version, snapshot)
        try:
            packages, roots, edges, complete = _parse_capture(request, capture, snapshot)
        except (ValueError, TypeError, KeyError, UndefinedComparison, UndefinedEnvironmentName) as exc:
            return ResolutionResult(request, ResolutionStatus.FAILED, EvidenceStatus.FAILED,
                                    f"invalid_report: {exc}", "pip", capture.tool_version, snapshot,
                                    parent_trace=capture.links)
        return ResolutionResult(
            request, ResolutionStatus.SUCCESS, EvidenceStatus.VERIFIED if complete else EvidenceStatus.UNCONFIRMED,
            None if complete else "incomplete_parent_trace", "pip", capture.tool_version, snapshot,
            packages, roots, edges, complete, capture.links,
        )


def _parse_capture(request, capture, snapshot):
    report = json.loads(snapshot.raw_response)
    if not isinstance(report, dict) or report.get("version") != "1":
        raise ValueError("unsupported pip report format")
    if not capture.source_url or not capture.tool_version or report.get("pip_version") != capture.tool_version:
        raise ValueError("missing tool provenance or inconsistent pip version")
    environment = report.get("environment")
    expected = {"python_full_version": request.environment.python_version,
                "sys_platform": request.environment.sys_platform,
                "platform_machine": request.environment.platform_machine,
                "implementation_name": request.environment.implementation_name}
    if (not isinstance(environment, dict) or any(not isinstance(value, str) for value in environment.values())
            or any(environment.get(key) != val for key, val in expected.items())):
        raise ValueError("report environment differs from the target")
    install = report.get("install")
    if not isinstance(install, list):
        raise ValueError("install must be an array")
    packages = {}
    roots = []
    requirements_by_package = {}
    for item in install:
        if not isinstance(item, dict) or type(item.get("requested")) is not bool:
            raise ValueError("invalid install entry")
        metadata = item["metadata"]
        if not isinstance(metadata, dict) or not all(isinstance(metadata.get(key), str) for key in ("name", "version")):
            raise ValueError("invalid package metadata")
        package = Package(metadata["name"], metadata["version"])
        if package.name in packages:
            raise ValueError("duplicate distribution in one resolution")
        packages[package.name] = package
        requirements_by_package[package] = metadata.get("requires_dist")
        if item["requested"]:
            roots.append(package)
    expected_roots = set()
    for raw in request.requirements:
        requirement = Requirement(raw)
        name = Package(requirement.name).name
        expected_roots.add(name)
        package = packages.get(name)
        if package is None or not requirement.specifier.contains(package.version, prereleases=True):
            raise ValueError("report does not satisfy a requested requirement")
    if {package.name for package in roots} != expected_roots:
        raise ValueError("report requested packages differ from the input requirements")
    for raw in request.constraints:
        constraint = Requirement(raw)
        package = packages.get(Package(constraint.name).name)
        if (package is not None and (constraint.marker is None or constraint.marker.evaluate_prepared(environment))
                and not constraint.specifier.contains(package.version, prereleases=True)):
            raise ValueError("report does not satisfy an input constraint")
    edges = []
    children = {}
    unresolved_marker = False
    for link in capture.links:
        if (link.parent != packages.get(link.parent.name) or link.child != packages.get(link.child.name)
                or not link.evidence_locator):
            raise ValueError("parent trace must reference reported versions and a source locator")
        requirement = Requirement(link.raw_requirement)
        source_requirements = requirements_by_package[link.parent]
        if isinstance(source_requirements, list) and link.raw_requirement not in source_requirements:
            raise ValueError("parent trace requirement is absent from reported parent metadata")
        if (Package(requirement.name).name != link.child.name
                or not requirement.specifier.contains(link.child.version, prereleases=True)):
            raise ValueError("parent trace requirement disagrees with the selected version")
        if requirement.marker is not None:
            try:
                marker_matches = requirement.marker.evaluate_prepared(environment)
            except (UndefinedComparison, UndefinedEnvironmentName):
                # Keep the supplied trace for audit, but omit an unproven edge.
                unresolved_marker = True
                continue
            if not marker_matches:
                raise ValueError("parent trace marker does not apply in the reported environment")
        edges.append(PackageDependency(
            link.parent, link.child,
            f"@ {requirement.url}" if requirement.url else str(requirement.specifier),
            DependencyType.RESOLVED, snapshot, EvidenceStatus.VERIFIED, link.raw_requirement,
            str(requirement.marker or ""), request.environment, link.evidence_locator,
        ))
        children.setdefault(link.parent, set()).add(link.child)
    visited = set()
    pending = list(roots)
    while pending:
        package = pending.pop()
        if package not in visited:
            visited.add(package)
            pending.extend(children.get(package, ()))
    complete = capture.trace_complete and not unresolved_marker and visited == set(packages.values())
    return tuple(packages.values()), tuple(roots), tuple(edges), complete
