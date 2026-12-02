"""E2E x3 runner v2: HTTP-level readiness, death diagnostics, no special flags."""
import io
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
PORT = 5045
LOG = ROOT / "data" / "logs" / "e2e_server.log"


def http_ready(timeout=120):
    """等 /api/status 返回 200 即视为就绪。

    ⚠ 不要改成等 main_ready：API 模式下 main_ready 是 _api_verified，
    只有**第一次真实调用成功之后**才会变成 True，服务刚启动时它一直是 False
    （实测启动 24 秒后仍为 False）。等它必然耗尽超时并误报 "SERVER FAILED TO START"。
    200 已经说明 startup 事件跑完、后端可以服务请求了。
    """
    import httpx

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/api/status", timeout=5).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def main():
    log = open(LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
    )
    try:
        if not http_ready():
            print("SERVER FAILED TO START; exitcode=%r; log tail:" % proc.poll())
            print(LOG.read_text(encoding="utf-8", errors="replace")[-1500:])
            return 1
        print("SERVER READY (pid %d, models loaded)" % proc.pid, flush=True)
        import e2e_test

        results = []
        for i in (3, 4, 5):
            print("\n===== E2E PASS %d =====" % i, flush=True)
            buf = io.StringIO()
            old = sys.stdout
            try:
                sys.stdout = buf
                try:
                    e2e_test.main()
                    ok = True
                except SystemExit as e:
                    ok = e.code in (0, None)
                except Exception as e:
                    buf.write("RUNNER EXCEPTION: %r\n" % e)
                    ok = False
            finally:
                sys.stdout = old
            out = buf.getvalue()
            print(out)
            verdict = "CLEAN" if ok and "0 failed" in out else "ERRORS"
            results.append((i, verdict))
            print("PASS %d RESULT: %s (server alive: %s)" % (i, verdict, proc.poll() is None), flush=True)
        clean = sum(1 for _, v in results if v == "CLEAN")
        print("\n===== SUMMARY: %d/3 CLEAN =====" % clean)
        return 0 if clean == 3 else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        print("SERVER STOPPED, exitcode=%r" % proc.returncode)


if __name__ == "__main__":
    sys.exit(main())
