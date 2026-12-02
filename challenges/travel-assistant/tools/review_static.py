"""静态检查第 1 遍：py_compile 全部模块 + AST 未使用导入检测。"""
import ast
import pathlib
import py_compile
import sys

# 项目根目录按脚本位置推导。
ROOT = pathlib.Path(__file__).resolve().parents[1]
SERVER_FILES = sorted((ROOT / "server").glob("*.py"))

errors = []

# 1) 编译检查
for f in SERVER_FILES:
    try:
        py_compile.compile(str(f), doraise=True)
        print(f"COMPILE OK   {f.name}")
    except py_compile.PyCompileError as e:
        errors.append(f"{f.name}: {e}")
        print(f"COMPILE FAIL {f.name}: {e}")

# 2) 未使用导入检测（__future__ 除外）
for f in SERVER_FILES:
    tree = ast.parse(f.read_text(encoding="utf-8"))
    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if getattr(node, "module", None) == "__future__":
                continue
            for a in node.names:
                name = (a.asname or a.name).split(".")[0]
                imported[name] = node.lineno
        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                continue
            for a in node.names:
                if a.name == "*":
                    continue
                imported[a.asname or a.name] = node.lineno
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            cur = node
            while isinstance(cur, ast.Attribute):
                cur = cur.value
            if isinstance(cur, ast.Name):
                used.add(cur.id)
    # __all__ / 字符串注解也算使用
    src = f.read_text(encoding="utf-8")
    for name, line in imported.items():
        if name not in used and f'"{name}' not in src and f"'{name}" not in src:
            errors.append(f"{f.name}:{line} unused import '{name}'")
            print(f"UNUSED      {f.name}:{line} '{name}'")

# 3) JS 语法不在本脚本检查（正则字面量会干扰粗查），由浏览器 pass 用
#    new Function() 做真实引擎级语法编译校验。

# 4) 关键文件存在性（§2.5 目录结构核对）
expected = [
    # 配置与入口
    # .env is intentionally user-local and must never be required in a shareable ZIP.
    ".env.example", "run.bat", "setup.bat", "configure.bat", "configure-deepseek.bat", ".gitignore",
    "run.sh", "stop_demo.bat",
    "START-HERE.txt", "requirements.txt", "requirements-api.txt", "pyproject.toml",
    # 文档
    "README.txt", "CHANGELOG.md", "docs/USAGE.md", "docs/DEVELOPMENT.md", "docs/ANIMAL_CANVAS_DESIGN.md",
    "docs/DAY_COMPOSITION_DESIGN.md", "docs/BRANCH_INTEGRATION_DESIGN.md", "docs/METHOD.md", "docs/讲课版-方法清单.md",
    # 后端
    "server/main.py", "server/llm.py", "server/orchestrator.py", "server/planner.py",
    "server/searcher.py", "server/amap.py", "server/assembler.py", "server/day_composer.py", "server/verifier.py",
    "server/retriever.py", "server/storage.py", "server/mock_data.py", "server/schemas.py",
    "server/mapview.py", "server/modifications.py", "server/canvas_order.py",
    "server/candidates.py", "server/scheduler.py", "server/photo_api.py", "server/photo_spots.py",
    "server/photo_sources.py", "server/reputation.py", "server/reputation_api.py",
    "server/share_api.py", "server/share_links.py", "server/search_budget.py",
    "server/inspiration_api.py", "server/inspiration_import.py",
    "server/inspiration_jobs.py", "server/inspiration_cluster.py", "server/intent_provenance.py", "server/intake_semantics.py",
    "server/inspiration_recommend.py", "server/inspiration_plan.py", "server/deepseek_decisions.py",
    # 前端
    "web/index.html", "web/static/style.css", "web/static/app.js", "web/static/canvas.js",
    "web/static/map.js", "web/static/animal.js", "web/static/animal.css",
    "web/static/controls.js", "web/static/controls.css",
    "web/static/inspiration.js", "web/static/mascot.js",
    "web/static/vendor/leaflet/leaflet.js", "web/static/vendor/leaflet/leaflet.css",
    "web/static/vendor/leaflet/images/marker-icon.png",
    "web/static/placeholder.svg",
    # Runtime data/model directories are created locally and intentionally not packaged.
    # 开发工具与测试
    "tools", "tests",
    "tools/check_env.py", "tools/bootstrap.py", "tools/configure_gui.py",
    "tools/check_api.py", "tools/check_api_web.py",
    "tools/check_map.py", "tools/e2e_test.py", "tools/verify_preference_decisions_live.py",
    "tools/review_static.py", "tools/make_release.py", "tools/run_e2e_x3.py",
    "tools/test_canvas_reset.py", "tools/test_conversation_safety_browser.cjs",
    "tools/test_intake_semantics_browser.cjs", "tools/test_preference_decisions_browser.cjs", "tools/reconcile_intake_deepseek.py",
    "tools/test_day_composition_browser.cjs", "tools/verify_day_composition_live.py",
    "tests/test_local_modifications.py", "tests/test_conversation_safety.py", "tests/test_intake_semantics.py",
    "tests/test_deepseek_preference_decisions.py", "tests/test_day_composition.py",
]
for rel in expected:
    p = ROOT / rel
    if not p.exists():
        errors.append(f"missing path: {rel}")
        print(f"MISSING     {rel}")
print("STRUCTURE OK" if not any(e.startswith("missing") for e in errors) else "STRUCTURE FAIL")


# 5) 依赖清单一致性。三处清单是**有意重复**的（安装走 requirements-*.txt，编辑器与
#    打包工具读 pyproject.toml），这里自动防止改一处忘另一处造成漂移。
def _dep_name(spec: str) -> str:
    """'uvicorn[standard]>=0.29' -> 'uvicorn'"""
    s = spec.strip().strip('",').strip("'").lower()
    for ch in "[<>=!~; ":
        i = s.find(ch)
        if i > 0:
            s = s[:i]
    return s.replace("_", "-").strip()


def _req_set(path: pathlib.Path) -> set:
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            names.add(_dep_name(line))
    return names


def _pyproject_sets(path: pathlib.Path):
    base, extras = set(), {}
    section = key = None

    def add(sec, k, spec):
        name = _dep_name(spec)
        if not name:
            return
        if sec == "project" and k == "dependencies":
            base.add(name)
        elif sec == "project.optional-dependencies" and k:
            extras.setdefault(k, set()).add(name)

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            section, key = line.strip("[]").strip(), None
            continue
        # 条目行必须放在赋值判断之前：'"fastapi>=0.110",' 里含 '>=' 的等号，
        # 否则会被误当成 key=value 而整条丢掉。
        if line.startswith('"') or line.startswith("'"):
            add(section, key, line)              # 多行数组的条目
            continue
        if line == "]":
            key = None
            continue
        if "=" in line:
            k, _, body = line.partition("=")
            k, body = k.strip(), body.strip()
            if body.startswith("["):
                inner = body.strip("[]").strip()
                if inner:                        # 单行数组 key = ["a", "b"]
                    for part in inner.split(","):
                        if part.strip():
                            add(section, k, part)
                    key = None
                else:                            # 多行数组开头 key = [
                    key = k
            continue
    return base, extras


try:
    _api = _req_set(ROOT / "requirements-api.txt")
    _full = _req_set(ROOT / "requirements.txt")
    _base, _extras = _pyproject_sets(ROOT / "pyproject.toml")
    _full_expected = _base | _extras.get("full", set())

    drift = False
    if _api != _base:
        drift = True
        errors.append("dependency drift: requirements-api.txt != pyproject [project.dependencies]")
        print(f"DEP-MISMATCH api  仅requirements有={sorted(_api - _base)} "
              f"仅pyproject有={sorted(_base - _api)}")
    if _full != _full_expected:
        drift = True
        errors.append("dependency drift: requirements.txt != pyproject base+full")
        print(f"DEP-MISMATCH full 仅requirements有={sorted(_full - _full_expected)} "
              f"仅pyproject有={sorted(_full_expected - _full)}")
    if not drift:
        print(f"DEPENDENCIES OK  (api={len(_api)} 项, full={len(_full)} 项, 三处清单一致)")
except Exception as exc:                          # 解析失败也要报出来，不能静默跳过
    errors.append(f"dependency check failed: {type(exc).__name__}: {exc}")
    print(f"DEP-CHECK ERROR {type(exc).__name__}: {exc}")

print()
if errors:
    print(f"===== 第1遍静态检查: {len(errors)} 个问题 =====")
    for e in errors:
        print(" -", e)
    sys.exit(1)
print("===== 第1遍静态检查: 0 错误 =====")
