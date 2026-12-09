"""Read the technologies already linked to a Pick candidate."""

import sqlite3
from contextlib import closing
from pathlib import Path

from database.db_manager import DB_PATH


def load_repository_tags(repository_id: int, database=DB_PATH):
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        return db.execute(
            """
            SELECT t.name, t.category
            FROM repo_technologies AS rt
            JOIN technologies AS t ON t.id = rt.technology_id
            WHERE rt.repository_id = ?
            ORDER BY t.category, t.name, t.id
            """,
            (repository_id,),
        ).fetchall()


def read_plan_repositories(db, repository_ids):
    """Read repository and tag primary keys from an existing read transaction."""
    ids = tuple(dict.fromkeys(repository_ids))
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    projects = {
        row[0]: {"repository_id": row[0], "full_name": row[1], "description": row[2],
                 "html_url": row[3], "language": row[4], "tags": []}
        for row in db.execute(f"""
            SELECT id, full_name, description, html_url, language FROM repositories
            WHERE id IN ({placeholders}) ORDER BY id
        """, ids)
    }
    for repo_id, tech_id, name, category in db.execute(f"""
        SELECT rt.repository_id, t.id, t.name, t.category
        FROM repo_technologies rt JOIN technologies t ON t.id=rt.technology_id
        WHERE rt.repository_id IN ({placeholders}) ORDER BY rt.repository_id, t.id
    """, ids):
        projects[repo_id]["tags"].append({"technology_id": tech_id, "name": name, "category": category})
    return projects


def read_plan_identities(db):
    """A repository identity needs an explicit verified full name and PyPI key."""
    return db.execute("""
        SELECT lower(g.canonical_key), p.canonical_key, g.technology_id,
               g.id, g.source, p.id, p.source
        FROM technology_identifiers g
        JOIN technology_identifiers p ON p.technology_id=g.technology_id
        WHERE g.identifier_type='github_name' AND g.verified=1
          AND p.identifier_type='pypi' AND p.verified=1
        ORDER BY g.id, p.id
    """).fetchall()
