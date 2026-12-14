from http.server import ThreadingHTTPServer

from core.config import CHAT_DB_PATH, HOST, MEMORY_DIR, PORT, UPLOADS_DIR
from server.handlers import AppHandler
from storage.chat_store import init_chat_store


def ensure_runtime_dirs() -> None:
    for path in (MEMORY_DIR, CHAT_DB_PATH.parent, UPLOADS_DIR):
        path.mkdir(parents=True, exist_ok=True)
    init_chat_store()


def main() -> None:
    ensure_runtime_dirs()
    server = ThreadingHTTPServer((HOST, PORT), AppHandler)
    display_host = "127.0.0.1" if HOST in {"0.0.0.0", "::"} else HOST
    print(f"Lark Study Companion running at http://{display_host}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
