
import sqlite3
from pathlib import Path

# 数据库路径
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "openpick.db"

# 连接数据库
conn = sqlite3.connect(DB_PATH)

# 查询所有数据表
cursor = conn.cursor()

cursor.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
    AND name NOT LIKE 'sqlite_%'
    ORDER BY name
""")

tables = cursor.fetchall()

print("OpenPick 数据库检查结果")
print("-" * 35)

for table in tables:
    print("✓", table[0])

print("-" * 35)
print(f"共找到 {len(tables)} 张数据表")

conn.close()
