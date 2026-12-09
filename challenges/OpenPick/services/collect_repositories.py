
import requests
import sqlite3
import time

from pathlib import Path
from datetime import datetime, timezone


# =====================================
# 1. 基础配置
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "openpick.db"

API_URL = "https://api.github.com/search/repositories"

HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "OpenPick"
}

# 五个技术领域
SEARCH_CATEGORIES = {
    "Data Analysis": "data analysis",
    "Machine Learning": "machine learning",
    "Data Visualization": "data visualization",
    "Web Framework": "web framework",
    "Database": "database"
}

PER_PAGE = 30


# =====================================
# 2. 获取数据库连接
# =====================================

def get_connection():

    conn = sqlite3.connect(DB_PATH)

    conn.execute("PRAGMA foreign_keys = ON")

    return conn


# =====================================
# 3. 搜索 GitHub 项目
# =====================================

def search_repositories(category, keyword):

    params = {
        "q": f'"{keyword}" language:Python stars:>50',
        "sort": "stars",
        "order": "desc",
        "per_page": PER_PAGE
    }

    print(f"\n正在采集领域：{category}")

    response = requests.get(
        API_URL,
        headers=HEADERS,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    repositories = data.get("items", [])

    print("搜索结果总数：", data.get("total_count", 0))
    print("本次获取数量：", len(repositories))

    return repositories


# =====================================
# 4. 保存项目及技术标签
# =====================================

def save_repository(conn, repo, category):

    cursor = conn.cursor()

    license_info = repo.get("license") or {}

    license_name = (
        license_info.get("spdx_id")
        or license_info.get("name")
    )

    collected_at = datetime.now(
        timezone.utc
    ).isoformat()

    # 保存开源项目
    cursor.execute("""
        INSERT INTO repositories (
            github_id,
            name,
            full_name,
            description,
            language,
            stars,
            forks,
            license,
            updated_at,
            html_url,
            collected_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

        ON CONFLICT(github_id) DO UPDATE SET
            name = excluded.name,
            full_name = excluded.full_name,
            description = excluded.description,
            language = excluded.language,
            stars = excluded.stars,
            forks = excluded.forks,
            license = excluded.license,
            updated_at = excluded.updated_at,
            html_url = excluded.html_url,
            collected_at = excluded.collected_at
    """, (
        repo["id"],
        repo["name"],
        repo["full_name"],
        repo.get("description"),
        repo.get("language"),
        repo.get("stargazers_count", 0),
        repo.get("forks_count", 0),
        license_name,
        repo.get("updated_at"),
        repo.get("html_url"),
        collected_at
    ))

    # 获取数据库中的项目 ID
    cursor.execute(
        "SELECT id FROM repositories WHERE github_id = ?",
        (repo["id"],)
    )

    repository_id = cursor.fetchone()[0]

    # 将所属领域和 GitHub Topics 都作为技术标签
    topics = set(repo.get("topics") or [])
    topics.add(category)

    for topic in topics:

        cursor.execute("""
            INSERT OR IGNORE INTO technologies (
                name, category, description
            )
            VALUES (?, ?, ?)
        """, (
            topic,
            category,
            f"GitHub 技术标签：{topic}"
        ))

        cursor.execute(
            "SELECT id FROM technologies WHERE name = ?",
            (topic,)
        )

        technology_id = cursor.fetchone()[0]

        # 建立项目与技术标签的关联
        cursor.execute("""
            INSERT OR IGNORE INTO repo_technologies (
                repository_id,
                technology_id
            )
            VALUES (?, ?)
        """, (
            repository_id,
            technology_id
        ))


# =====================================
# 5. 批量采集
# =====================================

def collect_all():

    conn = get_connection()

    total_saved = 0

    try:

        for index, (category, keyword) in enumerate(
            SEARCH_CATEGORIES.items()
        ):

            try:

                repositories = search_repositories(
                    category,
                    keyword
                )

                before = conn.total_changes

                for repo in repositories:

                    save_repository(
                        conn,
                        repo,
                        category
                    )

                conn.commit()

                total_saved += len(repositories)

                print(f"✓ {category} 采集完成")

                print(
                    "本领域新增或更新的数据库操作数：",
                    conn.total_changes - before
                )

            except requests.exceptions.HTTPError as e:

                conn.rollback()

                print(f"✗ {category} 请求失败：{e}")

                if e.response is not None:
                    print(
                        "剩余 API 请求次数：",
                        e.response.headers.get(
                            "X-RateLimit-Remaining",
                            "未知"
                        )
                    )

                    print(
                        "限额重置时间：",
                        e.response.headers.get(
                            "X-RateLimit-Reset",
                            "未知"
                        )
                    )

                if e.response is not None and e.response.status_code in (403, 429):
                    print("触发 API 限制，停止后续采集。")
                    break

            except requests.exceptions.RequestException as e:

                conn.rollback()

                print(f"✗ {category} 网络请求失败：{e}")
                break

            except Exception as e:

                conn.rollback()

                print(f"✗ {category} 数据处理失败：{e}")
                break

            # 控制请求频率
            if index < len(SEARCH_CATEGORIES) - 1:
                time.sleep(7)

    finally:

        conn.close()

    print("\n" + "=" * 45)
    print("OpenPick 数据采集结束")
    print("本次获取项目记录总数：", total_saved)
    print("=" * 45)


if __name__ == "__main__":

    collect_all()
