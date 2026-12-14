import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def project_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else ROOT / candidate


def load_env_file(path: Path) -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(path)
        return
    except ImportError:
        pass
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


load_env_file(ROOT / ".env")

STATIC_DIR = ROOT / "static"
MEMORY_DIR = project_path(os.getenv("MEMORY_DIR", "memories"))
CHAT_DB_PATH = project_path(os.getenv("CHAT_DB_PATH", str(MEMORY_DIR / "study.sqlite3")))
UPLOADS_DIR = project_path(os.getenv("UPLOADS_DIR", "data/uploads"))

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8001"))
ALLOWED_ORIGINS = [
    item.strip()
    for item in os.getenv("ALLOWED_ORIGINS", f"http://127.0.0.1:{PORT},http://localhost:{PORT}").split(",")
    if item.strip()
]

API_KEY = (os.getenv("SILICON_FLOW_API_KEY") or os.getenv("API_KEY") or "").strip()
MODEL = (os.getenv("MODEL") or "Qwen/Qwen3-8B").strip()
API_BASE = (os.getenv("SILICON_FLOW_BASE_URL") or os.getenv("API_BASE") or "https://api.siliconflow.cn/v1").strip().rstrip("/")
API_IMAGE_INPUT = os.getenv("API_IMAGE_INPUT", "0").strip().lower() in {"1", "true", "yes", "on"}
API_AUDIO_INPUT = os.getenv("API_AUDIO_INPUT", "0").strip().lower() in {"1", "true", "yes", "on"}
