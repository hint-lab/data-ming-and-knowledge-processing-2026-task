import json
import mimetypes
import socket
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

from core.config import ALLOWED_ORIGINS, STATIC_DIR
from server.service import (
    DEFAULT_MEMORY_USER_ID,
    handle_study_chat,
    handle_study_file_delete,
    handle_study_file_upload,
    handle_study_files_query,
    handle_study_library_chunks_query,
    handle_study_library_delete,
    handle_study_library_graph_ask,
    handle_study_library_graph_query,
    handle_study_library_query,
    handle_study_library_upload,
    handle_study_messages_query,
    handle_study_session_create,
    handle_study_session_delete,
    handle_study_session_links_update,
    handle_study_sessions_query,
    stream_study_chat,
)

mimetypes.add_type("application/wasm", ".wasm")
MAX_REQUEST_BYTES = 40 * 1024 * 1024


class AppHandler(BaseHTTPRequestHandler):
    def is_local_direct_request(self) -> bool:
        client_host = self.client_address[0]
        if client_host not in {"127.0.0.1", "::1"}:
            return False
        host = self.headers.get("Host", "")
        host_name = urlparse(f"//{host}").hostname or ""
        if host_name not in {"127.0.0.1", "localhost", "::1"}:
            return False
        origin = self.headers.get("Origin", "")
        if not origin:
            return True
        parsed = urlparse(origin)
        return parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}

    @staticmethod
    def is_allowed_origin(origin: str) -> bool:
        if not origin:
            return False
        if "*" in ALLOWED_ORIGINS or origin in ALLOWED_ORIGINS:
            return True
        parsed = urlparse(origin)
        hostname = parsed.hostname or ""
        return parsed.scheme == "http" and hostname in {"127.0.0.1", "localhost"}

    @staticmethod
    def asset_version() -> str:
        candidates = [
            STATIC_DIR / "app.js",
            STATIC_DIR / "companion.js",
            STATIC_DIR / "character.js",
            STATIC_DIR / "styles.css",
            STATIC_DIR / "companion.css",
            STATIC_DIR / "live2d" / "runtime" / "p2l.js",
        ]
        latest_mtime = 0
        for candidate in candidates:
            try:
                latest_mtime = max(latest_mtime, int(candidate.stat().st_mtime))
            except FileNotFoundError:
                continue
        return str(latest_mtime or 1)

    @staticmethod
    def _is_client_disconnect(exc: Exception) -> bool:
        return isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, socket.timeout))

    def safe_write(self, data: bytes):
        try:
            self.wfile.write(data)
        except Exception as exc:
            if not self._is_client_disconnect(exc):
                raise

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_cors_headers()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        route = unquote(parsed.path)
        if route in {"/", "/index.html"}:
            self.serve_html(STATIC_DIR / "index.html")
            return
        if route == "/api/study/sessions":
            user_id = self.api_user_id()
            if user_id is None:
                return
            query = parse_qs(parsed.query)
            query["_auth_user_id"] = [user_id]
            self.send_json(handle_study_sessions_query(query))
            return
        if route == "/api/study/messages":
            user_id = self.api_user_id()
            if user_id is None:
                return
            query = parse_qs(parsed.query)
            query["_auth_user_id"] = [user_id]
            self.send_json(handle_study_messages_query(query))
            return
        if route == "/api/study/files":
            user_id = self.api_user_id()
            if user_id is None:
                return
            query = parse_qs(parsed.query)
            query["_auth_user_id"] = [user_id]
            self.send_json(handle_study_files_query(query))
            return
        if route == "/api/study/library":
            user_id = self.api_user_id()
            if user_id is None:
                return
            query = parse_qs(parsed.query)
            query["_auth_user_id"] = [user_id]
            self.send_json(handle_study_library_query(query))
            return
        if route == "/api/study/library/chunks":
            user_id = self.api_user_id()
            if user_id is None:
                return
            query = parse_qs(parsed.query)
            query["_auth_user_id"] = [user_id]
            self.send_json(handle_study_library_chunks_query(query))
            return
        if route == "/api/study/library/graph":
            user_id = self.api_user_id()
            if user_id is None:
                return
            query = parse_qs(parsed.query)
            query["_auth_user_id"] = [user_id]
            self.send_json(handle_study_library_graph_query(query))
            return
        if route in {"/api/study/library/thumb", "/api/study/library/raw"}:
            user_id = self.api_user_id()
            if user_id is None:
                return
            query = parse_qs(parsed.query)
            file_id = (query.get("file_id") or [""])[0].strip()
            if not file_id:
                self.send_error(HTTPStatus.BAD_REQUEST, "Missing file_id")
                return
            from storage.chat_store import get_library_file
            from storage.library_files import resolve_upload_path

            record = get_library_file(user_id, file_id)
            if not record:
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            is_thumb = route.endswith("/thumb")
            rel = record.get("thumb_path") if is_thumb else record.get("storage_path")
            disk_path = resolve_upload_path(str(rel or ""))
            if not disk_path:
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            content_type = "image/png" if is_thumb else (record.get("mime_type") or mimetypes.guess_type(str(disk_path))[0] or "application/octet-stream")
            data = disk_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_cors_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "private, max-age=3600")
            if not is_thumb:
                safe_name = str(record.get("file_name") or disk_path.name).replace('"', "'")
                self.send_header("Content-Disposition", f"inline; filename*=UTF-8''{quote(safe_name)}")
            self.end_headers()
            self.wfile.write(data)
            return
        if route.startswith("/api/study/library/preview/"):
            user_id = self.api_user_id()
            if user_id is None:
                return
            rest = route[len("/api/study/library/preview/") :].strip("/")
            parts = rest.split("/", 1)
            file_id = parts[0].strip() if parts else ""
            asset_rel = parts[1].strip() if len(parts) > 1 and parts[1].strip() else "Preview.html"
            if not file_id:
                self.send_error(HTTPStatus.BAD_REQUEST, "Missing file_id")
                return
            from storage.chat_store import get_library_file
            from storage.library_files import ensure_office_preview_dir, resolve_upload_path

            record = get_library_file(user_id, file_id)
            if not record:
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            raw_path = resolve_upload_path(str(record.get("storage_path") or ""))
            if not raw_path:
                self.send_error(HTTPStatus.NOT_FOUND, "Original file not found")
                return
            preview_dir = ensure_office_preview_dir(raw_path)
            if not preview_dir:
                self.send_error(HTTPStatus.NOT_FOUND, "Preview unavailable")
                return
            try:
                base = preview_dir.resolve()
                target = (base / asset_rel).resolve()
                if not target.is_relative_to(base) or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "Preview asset not found")
                    return
            except Exception:
                self.send_error(HTTPStatus.NOT_FOUND, "Preview asset not found")
                return
            ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            if ctype == "text/html":
                ctype = "text/html; charset=utf-8"
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_cors_headers()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "private, max-age=3600")
            self.end_headers()
            self.wfile.write(data)
            return
        if route.startswith("/static/"):
            relative = route.replace("/static/", "", 1)
            self.serve_file(STATIC_DIR / relative, allowed_root=STATIC_DIR)
            return
        static_asset = STATIC_DIR / route.lstrip("/")
        if static_asset.exists() and static_asset.is_file():
            self.serve_file(static_asset, allowed_root=STATIC_DIR)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self):
        route = unquote(urlparse(self.path).path)
        if route not in {
            "/api/study/sessions",
            "/api/study/sessions/delete",
            "/api/study/chat",
            "/api/study/chat/stream",
            "/api/study/files",
            "/api/study/files/delete",
            "/api/study/library",
            "/api/study/library/delete",
            "/api/study/library/graph/ask",
            "/api/study/session/links",
        }:
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        length = int(self.headers.get("Content-Length", "0"))
        if length > MAX_REQUEST_BYTES:
            self.send_json({"error": "Request payload is too large"}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        raw = self.rfile.read(length or 0)
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self.send_json({"error": "Invalid JSON payload"}, status=HTTPStatus.BAD_REQUEST)
            return

        user_id = self.api_user_id()
        if user_id is None:
            return
        payload["user_id"] = user_id

        try:
            if route == "/api/study/chat/stream":
                self.send_sse_stream(stream_study_chat(payload))
                return
            if route == "/api/study/sessions":
                response = handle_study_session_create(payload)
            elif route == "/api/study/sessions/delete":
                response = handle_study_session_delete(payload)
            elif route == "/api/study/chat":
                response = handle_study_chat(payload)
            elif route == "/api/study/files":
                response = handle_study_file_upload(payload)
            elif route == "/api/study/files/delete":
                response = handle_study_file_delete(payload)
            elif route == "/api/study/library":
                response = handle_study_library_upload(payload)
            elif route == "/api/study/library/delete":
                response = handle_study_library_delete(payload)
            elif route == "/api/study/library/graph/ask":
                response = handle_study_library_graph_ask(payload)
            else:
                response = handle_study_session_links_update(payload)
        except Exception as exc:
            status = HTTPStatus.BAD_REQUEST if isinstance(exc, ValueError) else HTTPStatus.INTERNAL_SERVER_ERROR
            self.send_json({"error": str(exc)}, status=status)
            return
        self.send_json(response)

    def send_sse_stream(self, event_iter):
        self.send_response(HTTPStatus.OK)
        self.send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for item in event_iter:
                line = f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            err_line = f"data: {json.dumps({'type': 'error', 'error': str(exc)}, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(err_line)
                self.wfile.flush()
            except Exception:
                pass

    def api_user_id(self) -> str | None:
        if self.is_local_direct_request():
            return DEFAULT_MEMORY_USER_ID
        self.send_json({"ok": False, "error": "unauthorized"}, status=HTTPStatus.UNAUTHORIZED)
        return None

    def serve_file(self, path: Path, allowed_root: Path | None = None):
        try:
            resolved = path.resolve()
            root = (allowed_root or STATIC_DIR).resolve()
            if not resolved.is_relative_to(root):
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
        except Exception:
            self.send_error(HTTPStatus.BAD_REQUEST, "Invalid path")
            return
        if not resolved.exists() or not resolved.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        mime_type, _ = mimetypes.guess_type(resolved.name)
        data = resolved.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_cors_headers()
        self.send_header("Content-Type", mime_type or "application/octet-stream")
        if resolved.suffix in {".js", ".css", ".html"}:
            self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.safe_write(data)

    def serve_html(self, path: Path):
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        html = path.read_text(encoding="utf-8").replace("{{asset_version}}", self.asset_version())
        data = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_cors_headers()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.safe_write(data)

    def send_json(self, payload, status=HTTPStatus.OK, extra_headers=None):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.safe_write(data)

    def send_cors_headers(self):
        origin = self.headers.get("Origin", "")
        if "*" in ALLOWED_ORIGINS and not origin:
            self.send_header("Access-Control-Allow-Origin", "*")
            return
        if self.is_allowed_origin(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")

    def log_message(self, fmt, *args):
        return
