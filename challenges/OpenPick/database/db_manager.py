
import sqlite3
from pathlib import Path

if __package__:
    from .migrate_dependencies import DEPENDENCIES_SQL, SCANS_SQL
else:
    from migrate_dependencies import DEPENDENCIES_SQL, SCANS_SQL


# 获取 OpenPick 项目根目录
BASE_DIR = Path(__file__).resolve().parent.parent

# 数据库存放位置
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "openpick.db"


def get_connection():
    """创建数据库连接"""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def init_db():
    """初始化 OpenPick 数据库"""

    conn = get_connection()
    cursor = conn.cursor()

    # 1. 开源项目表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS repositories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            github_id INTEGER UNIQUE,
            name TEXT NOT NULL,
            full_name TEXT UNIQUE,
            description TEXT,
            language TEXT,
            stars INTEGER DEFAULT 0,
            forks INTEGER DEFAULT 0,
            license TEXT,
            updated_at TEXT,
            html_url TEXT,
            collected_at TEXT
        )
    """)

    # 2. 技术标签表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS technologies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            category TEXT,
            description TEXT
        )
    """)

    # 3. 项目与技术标签关联表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS repo_technologies (
            repository_id INTEGER,
            technology_id INTEGER,

            PRIMARY KEY (repository_id, technology_id),

            FOREIGN KEY (repository_id)
                REFERENCES repositories(id),

            FOREIGN KEY (technology_id)
                REFERENCES technologies(id)
        )
    """)

    cursor.execute(DEPENDENCIES_SQL)
    cursor.execute(SCANS_SQL)

    # 5. SOP 模板表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sop_templates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            project_type TEXT,
            description TEXT
        )
    """)

    # 6. SOP 步骤表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sop_steps (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            template_id INTEGER NOT NULL,
            step_order INTEGER NOT NULL,
            title TEXT NOT NULL,
            goal TEXT,
            instructions TEXT,
            code_example TEXT,
            acceptance_criteria TEXT,
            knowledge_id INTEGER,

            FOREIGN KEY (template_id)
                REFERENCES sop_templates(id),

            FOREIGN KEY (knowledge_id)
                REFERENCES knowledge_points(id)
        )
    """)

    # 7. 知识点表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS knowledge_points (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            concept TEXT,
            principle TEXT,
            example TEXT,
            further_reading TEXT
        )
    """)

    # 建立常用索引
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_repo_language
        ON repositories(language)
    """)

    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_repo_stars
        ON repositories(stars)
    """)

    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_dependency_name
        ON repo_dependencies(dependency_name)
    """)

    conn.commit()
    conn.close()

    print("OpenPick database initialized successfully!")
    print(f"Database location: {DB_PATH}")


if __name__ == "__main__":
    init_db()

