import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "openpick.db"

DEPENDENCIES_SQL = """CREATE TABLE IF NOT EXISTS repo_dependencies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repository_id INTEGER NOT NULL REFERENCES repositories(id),
    dependency_name TEXT NOT NULL,
    ecosystem TEXT,
    version_constraint TEXT,
    source_file TEXT NOT NULL DEFAULT '',
    dependency_scope TEXT NOT NULL DEFAULT 'unknown'
        CHECK (dependency_scope IN ('runtime','dev','optional','unknown')),
    confidence TEXT NOT NULL DEFAULT 'low'
        CHECK (confidence IN ('high','medium','low')),
    source_type TEXT NOT NULL DEFAULT 'legacy',
    raw_declaration TEXT NOT NULL DEFAULT '',
    python_condition TEXT NOT NULL DEFAULT '',
    environment_marker TEXT NOT NULL DEFAULT '',
    UNIQUE (repository_id, dependency_name, ecosystem, version_constraint,
            source_file, dependency_scope, source_type, python_condition,
            environment_marker)
)"""

SCANS_SQL = """CREATE TABLE IF NOT EXISTS dependency_scans (
    repository_id INTEGER PRIMARY KEY REFERENCES repositories(id),
    report TEXT NOT NULL
)"""


def migrate(path=DB_PATH):
    path = Path(path).resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in conn.execute("PRAGMA table_info(repo_dependencies)")}
            if "dependency_scope" in columns:
                return None
            if not columns:
                raise RuntimeError("repo_dependencies does not exist")
            backup = path.with_name(f"{path.stem}.v2-{datetime.now():%Y%m%d-%H%M%S-%f}.db")
            with closing(sqlite3.connect(backup)) as target, closing(
                sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
            ) as source_conn:
                source_conn.backup(target)
            conn.execute("ALTER TABLE repo_dependencies RENAME TO dependencies_v2")
            conn.execute(DEPENDENCIES_SQL)
            source = "COALESCE(source_file, '')" if "source_file" in columns else "''"
            conn.execute(f"""INSERT INTO repo_dependencies
                (id, repository_id, dependency_name, ecosystem, version_constraint, source_file)
                SELECT id, repository_id, dependency_name, ecosystem, version_constraint,
                       {source} FROM dependencies_v2""")
            conn.execute("DROP TABLE dependencies_v2")
            conn.execute("CREATE INDEX idx_dependency_name ON repo_dependencies(dependency_name)")
            conn.execute(SCANS_SQL)
        return backup


if __name__ == "__main__":
    print(migrate() or "Schema already migrated")
