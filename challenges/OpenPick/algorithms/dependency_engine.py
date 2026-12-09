"""Read project dependency declarations persisted by the V3.1 parser."""

import sqlite3
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath

from packaging.markers import InvalidMarker, Marker, UndefinedComparison, UndefinedEnvironmentName
from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import InvalidName, canonicalize_name
from packaging.version import Version

from services.dependency_formats import validate_poetry_constraint
from services.dependency_parser import constraint_status, poetry_specifiers


class DeclarationStatus(StrEnum):
    RESOLVED = "resolved"
    CONFLICT = "conflict"
    UNCONFIRMED = "unconfirmed"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class DependencyDeclaration:
    repository_id: int
    dependency_id: int
    stored_package_name: str
    original_package_name: str | None
    canonical_package_name: str | None
    ecosystem: str | None
    version_constraint: str | None
    dependency_scope: str
    source_file: str
    source_type: str
    raw_declaration: str
    python_condition: str
    environment_marker: str
    status: DeclarationStatus
    status_reason: str | None

    @property
    def relation_type(self) -> str:
        return "project_declared_dependency"


def _original_name(raw: str, canonical: str) -> str | None:
    # V3.1 stores normalized names. Only recover spelling from a literal with
    # an explicit name that agrees with the saved package identity.
    first_line = raw.splitlines()[0]
    try:
        name = Requirement(first_line).name
    except InvalidRequirement:
        return None
    return name if canonicalize_name(name) == canonical else None


def load_declarations(
    conn: sqlite3.Connection, *, repository_id: int | None = None
) -> list[DependencyDeclaration]:
    """Read one immutable object per stored row without merging declarations.

    Resolved means a static declaration was recorded. It does not indicate
    an installed package version or a compatibility result.
    """
    query = """
        SELECT repository_id, id, dependency_name, ecosystem, version_constraint,
               dependency_scope, source_file, source_type, raw_declaration,
               python_condition, environment_marker
        FROM repo_dependencies
    """
    parameters = ()
    if repository_id is not None:
        query += " WHERE repository_id=?"
        parameters = (repository_id,)

    declarations = []
    for repo_id, dep_id, name, ecosystem, constraint, scope, path, source, raw, python, marker in conn.execute(
        query + " ORDER BY repository_id, id", parameters
    ):
        canonical = original = reason = None
        if not ecosystem:
            status, reason = DeclarationStatus.UNKNOWN, "missing_ecosystem"
        elif ecosystem != "pypi":
            status, reason = DeclarationStatus.UNSUPPORTED, "unsupported_ecosystem"
        else:
            try:
                canonical = canonicalize_name(name, validate=True)
            except InvalidName:
                status, reason = DeclarationStatus.UNSUPPORTED, "invalid_package_name"
            else:
                if not raw.strip():
                    status = DeclarationStatus.UNCONFIRMED
                    reason = "legacy_missing_raw_declaration" if source == "legacy" else "missing_raw_declaration"
                else:
                    original = _original_name(raw, canonical)
                    status = DeclarationStatus.RESOLVED
        declarations.append(DependencyDeclaration(
            repo_id, dep_id, name, original, canonical, ecosystem, constraint,
            scope, path, source, raw, python, marker, status, reason,
        ))
    return declarations


class Scenario(StrEnum):
    PRODUCTION = "production"
    DEVELOPMENT = "development"
    OPTIONAL_FEATURE = "optional_feature"
    AUDIT = "audit"


class Applicability(StrEnum):
    APPLICABLE = "applicable"
    NOT_APPLICABLE = "not_applicable"
    UNCONFIRMED = "unconfirmed"


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    repository_id: int
    dependency_id: int
    scenario: Scenario
    selected_optional_group: str | None
    target_python_version: str | None
    target_platform: str | None
    applicability_status: Applicability
    evaluation_reason: str
    declaration: DependencyDeclaration
    declaration_optional_group: str | None
    selected_optional_groups: tuple[str, ...] = ()


_OPTIONAL_SOURCES = ("pep621.optional.", "setup.py.extras.", "setup.cfg.extras.", "poetry.group.")
_PLATFORM_ALIASES = {"win32": "windows", "win": "windows", "darwin": "macos", "mac": "macos"}
_PLATFORM_FACTS = {
    "windows": ("win32", "Windows", "nt"),
    "linux": ("linux", "Linux", "posix"),
    "macos": ("darwin", "Darwin", "posix"),
}


def optional_group(declaration: DependencyDeclaration) -> str | None:
    if declaration.dependency_scope == "optional":
        for prefix in _OPTIONAL_SOURCES:
            if declaration.source_type.startswith(prefix):
                group = declaration.source_type.removeprefix(prefix)
                try:
                    return canonicalize_name(group, validate=True)
                except InvalidName:
                    return None
    return None


def _scope_decision(declaration, scenario, selected_group, declared_group):
    scope = declaration.dependency_scope
    if scenario == Scenario.AUDIT or scope == "runtime":
        return None
    if scenario == Scenario.DEVELOPMENT and scope == "dev":
        return None
    if scenario == Scenario.OPTIONAL_FEATURE and scope == "optional":
        if declared_group is None:
            return Applicability.UNCONFIRMED, "optional_group_not_recorded"
        if declared_group in selected_group:
            return None
        return Applicability.NOT_APPLICABLE, "optional_group_not_selected"
    return Applicability.NOT_APPLICABLE, "scope_excluded"


def _target_environment(python_version, platform, machine, implementation):
    environment = {}
    if python_version is not None:
        version = Version(python_version)
        if len(version.release) not in (2, 3) or version.epoch or version.local:
            raise ValueError("target Python version must use major.minor or major.minor.patch")
        environment["python_version"] = f"{version.major}.{version.minor}"
        if len(version.release) == 3:
            environment["python_full_version"] = str(version)
    if platform is not None:
        platform = platform.lower()
        facts = _PLATFORM_FACTS.get(_PLATFORM_ALIASES.get(platform, platform))
        if facts is None:
            raise ValueError(f"unsupported target platform: {platform}")
        environment.update(zip(("sys_platform", "platform_system", "os_name"), facts))
    if machine:
        environment["platform_machine"] = machine
    if implementation:
        environment["implementation_name"] = implementation.lower()
    return environment


def _environment_decision(declaration, environment):
    unresolved = []
    condition = declaration.python_condition.strip()
    if condition:
        try:
            if declaration.source_type.startswith("poetry."):
                alternatives = condition.split("||")
                for clause in alternatives:
                    if not clause.strip():
                        raise ValueError("empty Poetry Python condition")
                    validate_poetry_constraint(clause)
                constraints = [SpecifierSet(poetry_specifiers(clause)) for clause in alternatives]
            else:
                constraints = [SpecifierSet(condition)]
            if all(constraints):
                full_version = environment.get("python_full_version")
                if full_version is None:
                    unresolved.append("missing_environment:python_full_version")
                elif not any(spec.contains(full_version, prereleases=True) for spec in constraints):
                    return Applicability.NOT_APPLICABLE, "python_condition_false"
        except ValueError:
            unresolved.append("unsupported_python_condition")

    if declaration.environment_marker.strip():
        try:
            if not Marker(declaration.environment_marker).evaluate_prepared(environment):
                return Applicability.NOT_APPLICABLE, "environment_marker_false"
        except UndefinedEnvironmentName as exc:
            unresolved.append(f"missing_environment:{exc}")
        except (InvalidMarker, UndefinedComparison):
            unresolved.append("unsupported_environment_marker")

    if unresolved:
        return Applicability.UNCONFIRMED, ";".join(dict.fromkeys(unresolved))
    return Applicability.APPLICABLE, "scope_and_environment_match"


def analyze_scenario(
    declarations: Iterable[DependencyDeclaration],
    scenario: Scenario | str,
    *,
    selected_optional_group: str | None = None,
    selected_optional_groups: Iterable[str] = (),
    target_python_version: str | None = None,
    target_platform: str | None = None,
    platform_machine: str | None = None,
    implementation_name: str | None = None,
) -> list[ScenarioResult]:
    """Return one decision per input declaration, in the input's order."""
    scenario = Scenario(scenario)
    if isinstance(selected_optional_groups, str):
        raise ValueError("selected_optional_groups must be a collection of group names")
    groups = tuple(selected_optional_groups)
    if selected_optional_group is not None:
        if groups:
            raise ValueError("use one optional group selection argument")
        groups = (selected_optional_group,)
    if scenario == Scenario.OPTIONAL_FEATURE:
        if not groups:
            raise ValueError("optional_feature requires a selected optional group")
        groups = tuple(sorted({canonicalize_name(group, validate=True) for group in groups}))
    elif groups:
        raise ValueError("optional groups are only accepted for optional_feature")
    selected_optional_group = groups[0] if len(groups) == 1 else None
    environment = _target_environment(
        target_python_version, target_platform, platform_machine, implementation_name)

    results = []
    for declaration in declarations:
        group = optional_group(declaration)
        decision = _scope_decision(declaration, scenario, groups, group)
        if decision is None:
            if declaration.status == DeclarationStatus.RESOLVED:
                decision = _environment_decision(declaration, environment)
            else:
                decision = (Applicability.UNCONFIRMED,
                            declaration.status_reason or f"declaration_{declaration.status}")
        status, reason = decision
        results.append(ScenarioResult(
            declaration.repository_id, declaration.dependency_id, scenario, selected_optional_group,
            target_python_version, target_platform, status, reason, declaration, group, groups,
        ))
    return results



class ConstraintStatus(StrEnum):
    COMPATIBLE = "compatible"
    CONFLICT = "conflict"
    UNCONFIRMED = "unconfirmed"


@dataclass(frozen=True, slots=True)
class VersionIntersection:
    repository_id: int
    package_name: str
    normalized_package_name: str | None
    installation_root: str | None
    scenario: Scenario
    optional_group: str | None
    optional_groups: tuple[str, ...]
    target_python_version: str | None
    target_python_full_version: str | None
    target_platform: str | None
    platform_machine: str | None
    implementation_name: str | None
    declaration_ids: tuple[int, ...]
    applicable_declaration_ids: tuple[int, ...]
    source_files: tuple[str, ...]
    original_constraints: tuple[str | None, ...]
    normalized_constraints: tuple[str | None, ...]
    intersection_result: str | tuple[str | None, ...]
    status: ConstraintStatus
    reason: str
    declarations: tuple[ScenarioResult, ...]
    conflict_declaration_ids: tuple[int, ...]
    recommendation: str | None


def _normalize_constraint(declaration):
    original = (declaration.version_constraint or "").strip()
    if not original or original == "*":
        return None, "missing_version_constraint"
    if original.startswith("@"):
        return None, "direct_reference_version_unknown"
    try:
        if declaration.source_type.startswith("poetry."):
            if "||" in original:
                return None, "unsupported_disjunctive_version_constraint"
            validate_poetry_constraint(original)
            original = poetry_specifiers(original)
        specs = SpecifierSet(original, prereleases=True)
        if any(spec.operator == "===" for spec in specs):
            return None, "unsupported_arbitrary_version_equality"
        return str(specs), None
    except ValueError:
        return None, "unsupported_version_constraint"


def _empty_intersection(constraints):
    return SpecifierSet(",".join(constraints), prereleases=True).is_unsatisfiable()


def _conflicting_ids(rows, constraints):
    # Remove redundant inputs while keeping a sufficient set of source declarations.
    core = list(zip((row.dependency_id for row in rows), constraints))
    for entry in tuple(core):
        remaining = [pair for pair in core if pair[0] != entry[0]]
        if remaining and _empty_intersection([constraint for _, constraint in remaining]):
            core = remaining
    return tuple(dep_id for dep_id, _ in core)


def _intersection_decision(rows, constraints, issues):
    original = tuple(row.declaration.version_constraint for row in rows)
    if issues:
        return ConstraintStatus.UNCONFIRMED, ";".join(dict.fromkeys(issues)), original, ()
    combined = str(SpecifierSet(",".join(constraints), prereleases=True))
    if _empty_intersection(constraints):
        if any(_empty_intersection([constraint]) for constraint in constraints):
            return ConstraintStatus.UNCONFIRMED, "self_contradictory_declaration", combined, ()
        return ConstraintStatus.CONFLICT, "empty_version_intersection", combined, _conflicting_ids(rows, constraints)
    # V3.1 can prove ordinary cases with a concrete witness. Packaging's
    # range algebra additionally covers intervals its witness search misses.
    legacy_status = constraint_status(*constraints)
    if legacy_status == "conflict":
        return ConstraintStatus.UNCONFIRMED, "constraint_checks_disagree", original, ()
    reason = "version_witness_found" if legacy_status == "compatible" else "nonempty_version_intersection"
    return ConstraintStatus.COMPATIBLE, reason, combined, ()


def analyze_version_constraints(
    declarations: Iterable[DependencyDeclaration],
    scenario: Scenario | str,
    *,
    selected_optional_group: str | None = None,
    selected_optional_groups: Iterable[str] = (),
    target_python_version: str | None = None,
    target_platform: str | None = None,
    platform_machine: str | None = None,
    implementation_name: str | None = None,
) -> list[VersionIntersection]:
    """Analyze one target environment without merging alternative audit scopes."""
    decisions = analyze_scenario(
        declarations, scenario, selected_optional_group=selected_optional_group,
        selected_optional_groups=selected_optional_groups,
        target_python_version=target_python_version, target_platform=target_platform,
        platform_machine=platform_machine, implementation_name=implementation_name,
    )
    environment = _target_environment(
        target_python_version, target_platform, platform_machine, implementation_name)
    groups = defaultdict(list)
    for row in decisions:
        if row.applicability_status == Applicability.NOT_APPLICABLE:
            continue
        declaration = row.declaration
        # Audit is observational: each scope describes a different context, and
        # unnamed optional groups lack evidence of co-installation.
        audit_scope = None
        if row.scenario == Scenario.AUDIT:
            audit_scope = (declaration.dependency_scope, row.declaration_optional_group)
        # Separate independently installed components of a monorepo.
        root = (str(PurePosixPath(declaration.source_file.replace("\\", "/")).parent)
                if declaration.source_file else None)
        key = (row.repository_id, declaration.ecosystem,
               declaration.canonical_package_name or declaration.stored_package_name, root, audit_scope)
        groups[key].append(row)

    results = []
    for (_, _, _, root, _), rows in groups.items():
        first = rows[0]
        declaration = first.declaration
        normalized, issues, applicable = [], [], []
        for row in rows:
            constraint = None
            if row.applicability_status == Applicability.UNCONFIRMED:
                issues.append(row.evaluation_reason)
            elif root is None:
                issues.append("installation_root_unknown")
            elif first.scenario == Scenario.AUDIT and row.declaration.dependency_scope == "unknown":
                issues.append("unknown_scope_coinstallation")
            elif (first.scenario == Scenario.AUDIT and row.declaration.dependency_scope == "optional"
                  and row.declaration_optional_group is None):
                issues.append("optional_group_not_recorded")
            else:
                applicable.append(row.dependency_id)
                constraint, issue = _normalize_constraint(row.declaration)
                if issue:
                    issues.append(issue)
            normalized.append(constraint)
        status, reason, intersection, conflict_ids = _intersection_decision(rows, normalized, issues)
        group = first.declaration_optional_group if first.scenario == Scenario.AUDIT else first.selected_optional_group
        results.append(VersionIntersection(
            repository_id=first.repository_id,
            package_name=declaration.original_package_name or declaration.stored_package_name,
            normalized_package_name=declaration.canonical_package_name, installation_root=root,
            scenario=first.scenario, optional_group=group, optional_groups=first.selected_optional_groups,
            target_python_version=environment.get("python_version"),
            target_python_full_version=environment.get("python_full_version"),
            target_platform=target_platform, platform_machine=platform_machine,
            implementation_name=implementation_name,
            declaration_ids=tuple(row.dependency_id for row in rows),
            applicable_declaration_ids=tuple(applicable),
            source_files=tuple(row.declaration.source_file for row in rows),
            original_constraints=tuple(row.declaration.version_constraint for row in rows),
            normalized_constraints=tuple(normalized), intersection_result=intersection,
            status=status, reason=reason, declarations=tuple(rows),
            conflict_declaration_ids=conflict_ids,
            recommendation=(
                "Review the identified source files together, including which manifests are installed "
                "and whether their constraints can use a common version."
                if conflict_ids else None
            ),
        ))
    return results
