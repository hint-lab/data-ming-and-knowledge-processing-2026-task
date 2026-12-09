"""Resolve package identities using independently verified PyPI identifiers."""

from collections import defaultdict

from packaging.utils import canonicalize_name


def resolve_pypi(conn, snapshot):
    originals = defaultdict(set)
    for project in snapshot["projects"]:
        for declaration in project["declarations"]:
            name = declaration["canonical_name"]
            originals[name].add(declaration["original_name"])
    identities = defaultdict(set)
    for key, technology_id in conn.execute("""
        SELECT canonical_key, technology_id FROM technology_identifiers
        WHERE identifier_type='pypi' AND verified=1
    """):
        if canonicalize_name(key) == key:
            identities[key].add(technology_id)
    result = {}
    for name in sorted(originals):
        ids = sorted(identities[name])
        status = "unmatched" if not ids else "matched" if len(ids) == 1 else "ambiguous"
        result[name] = {
            "canonical_name": name, "original_names": sorted(originals[name]),
            "status": status, "technology_ids": ids,
        }
    return result
