
import sqlite3
from pathlib import Path

DB_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "openpick.db"
)

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

# 1. 统计开源项目数量
cursor.execute("SELECT COUNT(*) FROM repositories")
repo_count = cursor.fetchone()[0]

# 2. 统计技术标签数量
cursor.execute("SELECT COUNT(*) FROM technologies")
tech_count = cursor.fetchone()[0]

# 3. 统计项目与技术的关联数量
cursor.execute("SELECT COUNT(*) FROM repo_technologies")
relation_count = cursor.fetchone()[0]

print("=" * 45)
print("OpenPick 数据库统计")
print("=" * 45)

print("开源项目数量：", repo_count)
print("技术标签数量：", tech_count)
print("项目标签关联数量：", relation_count)

# 4. 查看部分项目
print("\n部分已采集项目：")

cursor.execute("""
    SELECT name, language, stars, html_url
    FROM repositories
    ORDER BY stars DESC
    LIMIT 10
""")

for row in cursor.fetchall():
    print("\n项目名称：", row[0])
    print("编程语言：", row[1])
    print("Stars：", row[2])
    print("地址：", row[3])

# 5. 按技术领域统计项目
print("\n技术领域统计：")

cursor.execute("""
    SELECT t.name, COUNT(DISTINCT rt.repository_id)
    FROM technologies t
    JOIN repo_technologies rt
    ON t.id = rt.technology_id
    WHERE t.name IN (
        'Data Analysis',
        'Machine Learning',
        'Data Visualization',
        'Web Framework',
        'Database'
    )
    GROUP BY t.name
""")

for row in cursor.fetchall():
    print(row[0], "：", row[1], "个项目")

conn.close()
