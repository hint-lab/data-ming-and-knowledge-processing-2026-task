"""打包分享包 → 单个 zip（zip64）。

设计目标
--------
1. **可移植**：项目根目录按脚本位置推导（`tools/` 的上一级），输出默认落在项目目录**之外**
   （避免把自己打进去）。所以把项目拷到任何盘符、任何电脑，本脚本都能直接跑。
2. **安全**：默认**不打包 `.env`**（里面有 API key），只打包 `.env.example` 模板；
   使用者首次双击 `run.bat` 时由引导脚本弹出输入框填写自己的密钥。
3. **干净**：排除 `.venv` / `__pycache__` / 备份 / 日志 / 临时文件。

用法
----
    .venv\\Scripts\\python.exe tools\\make_release.py                  # 打包到项目同级目录
    .venv\\Scripts\\python.exe tools\\make_release.py ..\\travel-assistant.zip  # 指定输出
    .venv\\Scripts\\python.exe tools\\make_release.py --no-models --no-data

--no-models  API 模式用不到本地模型，可省下约 600MB
--no-data    不带你的计划和记忆库，交给对方一个干净的程序
--root-folder  以输出文件名作为压缩包内的唯一顶层目录，便于直接解压交接
"""
from __future__ import annotations

import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT.parent / f"{ROOT.name}.zip"

# 单独文件（相对项目根）
INCLUDE_FILES = [
    # 收件人第一眼看到的东西：纯 ASCII 文件名（避免解压乱码）+ UTF-8 BOM 内容
    "START-HERE.txt",
    "run.bat",
    "setup.bat",
    "configure.bat",
    "configure-deepseek.bat",
    "HANDOFF.md",
    "stop_demo.bat",
    "run.sh",
    ".env.example",
    "requirements.txt",
    "requirements-api.txt",
    "pyproject.toml",
    ".gitignore",
    "README.txt",
    "CHANGELOG.md",
]

# 整棵目录（程序本体 + 开发工具）
INCLUDE_TREES = ["server", "web", "tools", "tests", "docs"]

# 始终排除
EXCLUDE_DIRS = {"__pycache__", ".venv", ".test-venv", "backup", "logs", "node_modules", ".git"}
EXCLUDE_SUFFIX = {".pyc", ".pyo", ".log", ".tmp", ".bak", ".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3", ".key", ".pem", ".p12", ".pfx"}
EXCLUDE_NAMES = {".env", ".env.local", ".DS_Store", "Thumbs.db"}


def main(argv: list) -> int:
    flags = {a for a in argv if a.startswith("--")}
    positional = [a for a in argv if not a.startswith("--")]
    out = Path(positional[0]).resolve() if positional else DEFAULT_OUT

    with_models = "--no-models" not in flags
    with_data = "--no-data" not in flags

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    files = []
    missing = []
    skipped = []

    def collect_tree(base: Path) -> None:
        if not base.is_dir():
            return
        for p in sorted(base.rglob("*")):
            if p.is_dir():
                continue
            if any(part in EXCLUDE_DIRS or part.startswith(".venv.previous-") for part in p.parts):
                continue
            if p.suffix.lower() in EXCLUDE_SUFFIX or p.name in EXCLUDE_NAMES:
                continue
            if p.name.startswith(".env") and p.name != ".env.example":
                continue
            files.append(p)

    for rel in INCLUDE_FILES:
        p = ROOT / rel
        if p.is_file():
            files.append(p)
        else:
            missing.append(rel)

    for tree in INCLUDE_TREES:
        collect_tree(ROOT / tree)

    if with_models:
        collect_tree(ROOT / "models")
    else:
        skipped.append("models/")

    if with_data:
        db = ROOT / "data" / "travel.db"
        if db.is_file():
            files.append(db)
        else:
            missing.append("data/travel.db")
        collect_tree(ROOT / "data" / "chroma")
        collect_tree(ROOT / "data" / "media")
        collect_tree(ROOT / "data" / "inspiration")
    else:
        skipped.append("data/")

    # 去重且保持顺序
    seen = set()
    uniq = []
    for p in files:
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            uniq.append(p)

    t0 = time.time()
    total = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1, allowZip64=True) as z:
        for p in uniq:
            relative = p.relative_to(ROOT).as_posix()
            arcname = f"{out.stem}/{relative}" if "--root-folder" in flags else relative
            z.write(p, arcname)
            total += p.stat().st_size

    print(f"files: {len(uniq)}, raw: {total/1e9:.2f} GB, "
          f"zip: {out.stat().st_size/1e9:.2f} GB, took {time.time()-t0:.0f}s")
    for m in missing:
        print("WARN missing:", m)
    if skipped:
        print("skipped by flag:", ", ".join(skipped))
    print("path:", out)

    print("integrity check...", flush=True)
    with zipfile.ZipFile(out) as z:
        bad = z.testzip()
        names = set(z.namelist())
    print("integrity:", "OK" if bad is None else f"CORRUPT at {bad}")
    # 安全断言：绝不能把密钥、环境配置或数据库打进包
    sensitive = [name for name in names if
                 (Path(name).name.startswith(".env") and Path(name).name != ".env.example")
                 or Path(name).suffix.lower() in {".key", ".pem", ".p12", ".pfx", ".db", ".sqlite", ".sqlite3"}]
    print("safety  sensitive files          =", sensitive, "(必须为 [])")
    print("safety  .env.example in package =", any(name.endswith("/.env.example") or name == ".env.example" for name in names), "(应为 True)")
    return 0 if bad is None and not sensitive else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
