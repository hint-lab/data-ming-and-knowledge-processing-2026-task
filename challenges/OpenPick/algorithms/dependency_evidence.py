"""Source-specific evidence types for prospective package dependency analysis."""

import hashlib
from dataclasses import dataclass
from enum import StrEnum

from packaging.utils import canonicalize_name
from packaging.version import Version


class DependencyType(StrEnum):
    PROJECT = "project_declared_dependency"
    METADATA = "package_metadata_dependency"
    RESOLVED = "resolved_transitive_dependency"


class EvidenceStatus(StrEnum):
    VERIFIED = "verified"
    UNCONFIRMED = "unconfirmed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class Package:
    name: str
    version: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "name", canonicalize_name(self.name, validate=True))
        if self.version is not None:
            object.__setattr__(self, "version", str(Version(self.version)))

    @property
    def node_id(self):
        return f"package:pypi:{self.name}" + (f"@{self.version}" if self.version is not None else "")


@dataclass(frozen=True, slots=True)
class ResolutionEnvironment:
    python_version: str
    sys_platform: str
    platform_machine: str
    implementation_name: str

    def __post_init__(self):
        version = Version(self.python_version)
        if len(version.release) != 3 or version.epoch or version.local:
            raise ValueError("resolution requires a full target Python version")
        if not all(field.strip() for field in (self.sys_platform, self.platform_machine, self.implementation_name)):
            raise ValueError("resolution requires explicit platform, architecture and implementation")
        object.__setattr__(self, "python_version", str(version))


@dataclass(frozen=True, slots=True)
class SourceSnapshot:
    source_type: str
    source_url: str
    fetched_at: str
    raw_response: str
    format_version: str

    @property
    def content_digest(self):
        return "sha256:" + hashlib.sha256(self.raw_response.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class PackageDependency:
    source_package: Package
    target_package: Package
    version_constraint: str
    dependency_type: DependencyType
    snapshot: SourceSnapshot
    evidence_status: EvidenceStatus
    raw_requirement: str
    environment_marker: str = ""
    resolution_environment: ResolutionEnvironment | None = None
    evidence_locator: str | None = None
