"""PyPI JSON metadata adapter with caller-supplied transport and cache."""

import json
from collections.abc import MutableMapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol
from urllib.parse import quote

from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import Version

from algorithms.dependency_evidence import DependencyType, EvidenceStatus, Package, PackageDependency, SourceSnapshot


class JsonTransport(Protocol):
    def __call__(self, url: str) -> tuple[int, str]: ...


@dataclass(frozen=True, slots=True)
class ReleaseFile:
    filename: str
    url: str | None
    uploaded_at: str | None
    yanked: bool | None
    requires_python: str | None
    sha256: str | None


@dataclass(frozen=True, slots=True)
class MetadataResult:
    status: EvidenceStatus
    reason: str | None
    package: Package
    snapshot: SourceSnapshot | None = None
    requires_dist: tuple[str, ...] | None = None
    requires_python: str | None = None
    releases: tuple[str, ...] = ()
    edges: tuple[PackageDependency, ...] = ()
    release_files: tuple[ReleaseFile, ...] = ()


class PyPIMetadataClient:
    def __init__(self, transport: JsonTransport, cache: MutableMapping[str, MetadataResult] | None = None):
        self._transport = transport
        self._cache = {} if cache is None else cache

    def get(self, name: str, version: str | None = None) -> MetadataResult:
        requested = Package(name, version)
        release = f"/{quote(version, safe='')}" if version is not None else ""
        url = f"https://pypi.org/pypi/{quote(requested.name, safe='')}{release}/json"
        if url in self._cache:
            return self._cache[url]
        try:
            response = self._transport(url)
        except OSError:
            return MetadataResult(EvidenceStatus.FAILED, "network_error", requested)
        if (not isinstance(response, tuple) or len(response) != 2
                or type(response[0]) is not int or not isinstance(response[1], str)):
            return MetadataResult(EvidenceStatus.FAILED, "invalid_transport_response", requested)
        code, body = response
        snapshot = SourceSnapshot("pypi_json", url, datetime.now(timezone.utc).isoformat(), body, "pypi-json")
        if code != 200:
            reason = "package_or_release_not_found" if code == 404 else f"http_{code}"
            return MetadataResult(EvidenceStatus.FAILED, reason, requested, snapshot)
        result = parse_metadata(requested, snapshot)
        if result.status != EvidenceStatus.FAILED:
            self._cache[url] = result
        return result


def parse_metadata(requested: Package, snapshot: SourceSnapshot) -> MetadataResult:
    try:
        payload = json.loads(snapshot.raw_response)
    except ValueError:
        return MetadataResult(EvidenceStatus.FAILED, "invalid_json", requested, snapshot)
    info = payload.get("info") if isinstance(payload, dict) else None
    if not isinstance(info, dict) or not all(isinstance(info.get(key), str) for key in ("name", "version")):
        return MetadataResult(EvidenceStatus.UNCONFIRMED, "release_identity_missing", requested, snapshot)
    try:
        actual = Package(info["name"], info["version"])
    except ValueError:
        return MetadataResult(EvidenceStatus.FAILED, "invalid_release_identity", requested, snapshot)
    if actual.name != requested.name or (requested.version is not None and Version(actual.version) != Version(requested.version)):
        return MetadataResult(EvidenceStatus.FAILED, "unexpected_release_identity", requested, snapshot)
    requires_python = info.get("requires_python")
    if not isinstance(requires_python, str):
        requires_python = None
    releases = payload.get("releases")
    releases = tuple(sorted(releases)) if isinstance(releases, dict) else (info["version"],)
    files = []
    urls = payload.get("urls")
    if isinstance(urls, list):
        for file in urls:
            if not isinstance(file, dict) or not isinstance(file.get("filename"), str):
                continue
            digests = file.get("digests")
            files.append(ReleaseFile(
                file["filename"], file.get("url"), file.get("upload_time_iso_8601"),
                file.get("yanked"), file.get("requires_python"),
                digests.get("sha256") if isinstance(digests, dict) else None,
            ))
    raw = info.get("requires_dist")
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        return MetadataResult(EvidenceStatus.UNCONFIRMED, "requires_dist_missing_or_invalid", actual,
                              snapshot, requires_python=requires_python, releases=releases, release_files=tuple(files))
    edges = []
    invalid = False
    for index, declaration in enumerate(raw):
        try:
            requirement = Requirement(declaration)
        except InvalidRequirement:
            invalid = True
            continue
        edges.append(PackageDependency(
            actual, Package(requirement.name),
            f"@ {requirement.url}" if requirement.url else str(requirement.specifier),
            DependencyType.METADATA, snapshot, EvidenceStatus.VERIFIED, declaration,
            str(requirement.marker or ""), evidence_locator=f"/info/requires_dist/{index}",
        ))
    return MetadataResult(
        EvidenceStatus.UNCONFIRMED if invalid else EvidenceStatus.VERIFIED,
        "invalid_requires_dist_entry" if invalid else None, actual, snapshot,
        tuple(raw), requires_python, releases, tuple(edges), tuple(files),
    )
