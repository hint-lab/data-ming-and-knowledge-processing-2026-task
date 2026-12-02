"""环境自检：换电脑、装环境、跑不起来时，先跑这个。

用法：
    .venv\\Scripts\\python.exe tools\\check_env.py
    （没有 venv 时也可以用系统 Python：python tools\\check_env.py）

退出码：0 = 全部正常或只有提示；1 = 存在必须处理的问题。

检查内容
--------
1. Python 版本与运行位置
2. 虚拟环境是否属于**本机**（拷来的 venv 会失效）
3. 依赖是否齐全（区分必需 / 可选）
4. 目录与关键文件是否完整
5. .env 是否存在、密钥是否填好
6. 端口是否被占用
7. 后端应用能否被导入（真正的可用性判断）
"""
from __future__ import annotations

import importlib
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

fails: list[str] = []
warns: list[str] = []


def ok(msg: str) -> None:
    print(f"  [OK]   {msg}")


def warn(msg: str) -> None:
    warns.append(msg)
    print(f"  [警告] {msg}")


def fail(msg: str) -> None:
    fails.append(msg)
    print(f"  [失败] {msg}")


def info(msg: str) -> None:
    print(f"  [信息] {msg}")


def head(title: str) -> None:
    print()
    print(f"== {title} " + "=" * max(0, 56 - len(title)))


# --------------------------------------------------------------------------
head("1. Python")
info(f"版本   : {sys.version.split()[0]}  ({sys.executable})")
info(f"平台   : {sys.platform}")
if sys.version_info >= (3, 10):
    ok("Python 版本满足要求（>= 3.10）")
else:
    fail(f"需要 Python 3.10 及以上，当前是 {sys.version.split()[0]}")

in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
if in_venv:
    ok(f"正在虚拟环境中运行：{sys.prefix}")
else:
    warn("当前不是虚拟环境。建议用 setup.bat 创建 .venv，避免污染系统 Python")

# --------------------------------------------------------------------------
head("2. 虚拟环境归属")
venv_dir = ROOT / ".venv"
cfg = venv_dir / "pyvenv.cfg"
if cfg.is_file():
    text = cfg.read_text(encoding="utf-8", errors="replace")
    home = ""
    for line in text.splitlines():
        if line.strip().lower().startswith("home"):
            home = line.split("=", 1)[1].strip() if "=" in line else ""
    info(f"pyvenv.cfg home = {home or '(未记录)'}")
    if home and not Path(home).exists():
        fail(f"venv 记录的 Python 目录不存在：{home}")
        fail("     这个 .venv 是从别的电脑拷来的，必须删掉后重新运行 setup.bat")
    else:
        ok(".venv 指向本机可用的 Python")
else:
    warn("没有 .venv（还没运行过 setup.bat？）")

# --------------------------------------------------------------------------
head("3. 依赖")
REQUIRED = ["fastapi", "uvicorn", "sqlmodel", "httpx", "dotenv", "chromadb", "PIL"]
OPTIONAL = {
    "llama_cpp": ("本地 GGUF 推理", "LLM_PROVIDER=local 时必须安装"),
    "weasyprint": ("PDF 导出", "缺失不影响运行，导出会自动降级"),
}
missing_required = []
for mod in REQUIRED:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "")
        ok(f"{mod:<12} {ver}")
    except Exception as exc:
        missing_required.append(mod)
        fail(f"{mod:<12} 缺失或无法导入（{type(exc).__name__}）")

for mod, (name, note) in OPTIONAL.items():
    try:
        m = importlib.import_module(mod)
        ok(f"{mod:<12} {getattr(m, '__version__', '')}（可选：{name}）")
    except Exception:
        warn(f"{mod:<12} 未安装（可选：{name}；{note}）")

if missing_required:
    fail(f"缺少必需依赖：{', '.join(missing_required)}")
    fail("     运行 setup.bat 安装；国内网络慢可先 set PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple")

# --------------------------------------------------------------------------
head("4. 目录与文件")
for rel in ["server", "server/main.py", "web", "web/index.html",
            "web/static/app.js", "web/static/map.js",
            "web/static/vendor/leaflet/leaflet.js",
            "tools", "run.bat", "setup.bat", ".env.example"]:
    if (ROOT / rel).exists():
        ok(rel)
    else:
        fail(f"缺少 {rel}")

for rel in ["data", "data/media", "data/media/poi_images", "data/media/route_maps", "data/logs"]:
    p = ROOT / rel
    if p.exists():
        ok(rel)
    else:
        try:
            p.mkdir(parents=True, exist_ok=True)
            ok(f"{rel}（已自动创建）")
        except Exception as exc:
            fail(f"无法创建 {rel}：{exc}")

for rel in ["models", "models/Qwen3-Embedding-0.6B-Q8_0.gguf", "data/chroma", "data/travel.db"]:
    p = ROOT / rel
    if p.exists():
        ok(rel)
    else:
        warn(f"{rel} 不存在（API 模式下不影响使用）")

# --------------------------------------------------------------------------
head("5. 配置 (.env)")
env_path = ROOT / ".env"
if not env_path.is_file():
    fail("没有 .env")
    fail("     双击 run.bat 会自动生成并提示你填密钥；也可手动复制 .env.example")
else:
    ok(".env 存在")
    raw = env_path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        fail(".env 带 UTF-8 BOM，会导致第一个配置项读不到（请用无 BOM 的 UTF-8 重存）")
    try:
        from dotenv import dotenv_values
        cfgv = dotenv_values(env_path)
    except Exception:
        cfgv = {}
        for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                cfgv[k.strip()] = v.strip()

    provider = (cfgv.get("LLM_PROVIDER") or "api").strip().lower()
    info(f"LLM_PROVIDER = {provider}")
    info(f"MOCK_MODE    = {cfgv.get('MOCK_MODE')}")
    info(f"APP_PORT     = {cfgv.get('APP_PORT')}")

    key = (cfgv.get("OPENAI_API_KEY") or "").strip()
    if provider == "api":
        if key:
            ok(f"OPENAI_API_KEY 已填写（长度 {len(key)}，前缀 {key[:6]}...）")
        else:
            warn("OPENAI_API_KEY 为空：程序会以 Mock 模式启动（界面可用，但不生成真实行程）")
    else:
        info("本地模式，不检查 OPENAI_API_KEY")

# --------------------------------------------------------------------------
head("6. 端口")
port = 5045
try:
    port = int(os.getenv("APP_PORT") or 5045)
except ValueError:
    port = 5045
s = socket.socket()
s.settimeout(1.0)
busy = s.connect_ex(("127.0.0.1", port)) == 0
s.close()
if busy:
    warn(f"端口 {port} 已被占用（可能是上次的服务还在跑）。run.bat 会给出提示")
else:
    ok(f"端口 {port} 空闲")

# --------------------------------------------------------------------------
head("7. 后端可用性")
try:
    from server import main as _main  # noqa: F401
    ok("server.main 导入成功，应用代码完整")
except Exception as exc:
    fail(f"server.main 导入失败：{type(exc).__name__}: {exc}")
    fail("     通常是依赖缺失或 .env 配置有误，见上面几节")

# --------------------------------------------------------------------------
print()
print("=" * 64)
if fails:
    print(f"结论：发现 {len(fails)} 个必须处理的问题，{len(warns)} 个提示")
    for f in fails:
        print(f"  - {f.strip()}")
    sys.exit(1)
print(f"结论：环境可用（{len(warns)} 个提示）")
for w in warns:
    print(f"  - {w.strip()}")
sys.exit(0)
