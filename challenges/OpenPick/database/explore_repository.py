"""Read the Explore catalog from an explicit SQLite snapshot."""

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from database.db_manager import BASE_DIR, DB_PATH
from database.pick_repository import read_plan_repositories


_PROJECTS = """
    SELECT id, name, full_name, description, language, stars, updated_at, license,
           html_url, collected_at,
           CASE WHEN typeof(stars) = 'integer' AND stars >= 0 THEN stars END AS known_stars,
           julianday(updated_at) AS updated_sort
    FROM repositories
"""
_ORDER = {
    "Stars": "known_stars DESC, id",
    "最近更新时间": "updated_sort DESC, id",
}
_DOMAIN_LINKS = """
    SELECT DISTINCT rt.repository_id, t.name
    FROM repositories r
    JOIN repo_technologies rt ON rt.repository_id = r.id
    JOIN technologies t ON t.id = rt.technology_id
    WHERE t.name = t.category AND trim(t.name) <> ''
"""

DASHBOARD_QUERIES = {
    "repositories": "SELECT COUNT(*) FROM repositories",
    "technologies": "SELECT COUNT(*) FROM technologies",
    "repo_dependencies": "SELECT COUNT(*) FROM repo_dependencies",
    "repo_technologies": "SELECT COUNT(*) FROM repo_technologies",
    "technology_relations": "SELECT COUNT(*) FROM technology_relations",
    "domains": f"SELECT name, COUNT(*) FROM ({_DOMAIN_LINKS}) GROUP BY name ORDER BY name",
    "scopes": """
        SELECT COALESCE(NULLIF(trim(dependency_scope), ''), '未记录'), COUNT(*)
        FROM repo_dependencies GROUP BY 1 ORDER BY 1
    """,
}


def read_dashboard(db):
    """Read independent metrics in one transaction, preserving unavailable values."""
    results = {}
    for key, query in DASHBOARD_QUERIES.items():
        try:
            results[key] = (db.execute(query).fetchall(), None)
        except sqlite3.OperationalError as error:
            status = "来源表缺失" if str(error).startswith("no such table:") else "来源读取失败"
            results[key] = (None, status)
        except sqlite3.Error:
            results[key] = (None, "来源读取失败")
    return results


@contextmanager
def open_snapshot(database=DB_PATH):
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        yield db


def read_catalog(db, order):
    projects = db.execute(f"{_PROJECTS} ORDER BY {_ORDER[order]}").fetchall()
    domains = {project["id"]: [] for project in projects}
    # The collector adds the search category itself as a tag. Shared topics
    # inherit the category of their first insert, so only these tags qualify.
    for repo_id, name in db.execute(f"{_DOMAIN_LINKS} ORDER BY t.name, rt.repository_id"):
        domains[repo_id].append(name)
    return projects, domains


def read_project(db, repository_id):
    if type(repository_id) is not int or not 0 < repository_id < 2**63:
        return None
    row = db.execute(f"{_PROJECTS} WHERE id = ?", (repository_id,)).fetchone()
    if row is None:
        return None
    return row, read_plan_repositories(db, (repository_id,))[repository_id]["tags"]


def source_label(database):
    path = Path(database).resolve()
    return path.relative_to(BASE_DIR).as_posix() if path.is_relative_to(BASE_DIR) else path.name
