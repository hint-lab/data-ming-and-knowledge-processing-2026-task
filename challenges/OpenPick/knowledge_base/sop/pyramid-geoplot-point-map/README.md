# Pyramid 与 Geoplot 点位图样例复验

模板 `pyramid-geoplot-point-map` 1.1.0。实测环境为 Windows 25H2（构建 26200.9974）、AMD64 64 位、CPython 3.11.0。两个独立环境由该解释器创建，初始 pip 22.3、setuptools 65.5.0。安装源为官方 PyPI，清单锁定 Windows AMD64 可用的 wheel 及 SHA-256。

- Web 环境安装 Pyramid 2.0.2，为 #98 `Pylons/pyramid` 提供 WSGI 服务。PyPI 发行元数据的 Issue Tracker 指向该仓库。 [Pyramid 发行记录](https://pypi.org/project/pyramid/2.0.2/)
- 绘图环境安装 Geoplot 0.5.1、GeoPandas 0.14.4、Matplotlib 3.8.4 和 Fiona 1.9.6。PyPI 发行元数据的 Homepage 和 Download 指向 #68 `ResidentMario/geoplot`。Pillow 随 Matplotlib 安装，复验脚本用它解码 PNG。 [Geoplot 发行记录](https://pypi.org/project/geoplot/0.5.1/) [Geoplot 发行源码](https://github.com/ResidentMario/geoplot/blob/0.5.1/setup.py)

## 从 Build 下载后运行

将复验包解压，在包含 `template.json` 的目录打开 PowerShell。`python` 应指向上述 64 位解释器。每次使用新的案例根目录。

```powershell
$ErrorActionPreference = 'Stop'
python -c "import sys, platform, struct; print(sys.version); print(platform.platform(), platform.machine(), struct.calcsize('P') * 8); assert sys.version_info[:3] == (3, 11, 0) and platform.machine().lower() == 'amd64' and struct.calcsize('P') == 8"
if ($LASTEXITCODE -ne 0) { throw 'Check the base Python interpreter.' }
$caseRoot = Join-Path ([IO.Path]::GetTempPath()) ("openpick-task6-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $caseRoot | Out-Null
foreach ($role in 'web', 'plot') {
    python -m venv "$caseRoot/$role"
    if ($LASTEXITCODE -ne 0) { throw "venv failed: $role" }
    $casePython = "$caseRoot/$role/Scripts/python.exe"
    & $casePython -m pip --version
    & $casePython -m pip --isolated --disable-pip-version-check install --no-cache-dir --index-url https://pypi.org/simple --only-binary=:all: --require-hashes --report "$caseRoot/install-$role.json" -r "requirements-$role.txt"
    if ($LASTEXITCODE -ne 0) { throw "Install failed: $role" }
    & $casePython -m pip check
    if ($LASTEXITCODE -ne 0) { throw "Dependency check failed: $role" }
    & $casePython -m pip freeze --all | Set-Content -Encoding utf8 "$caseRoot/installed-$role.txt"
    if ($LASTEXITCODE -ne 0) { throw "Package inventory failed: $role" }
}
$env:MPLCONFIGDIR = Join-Path $caseRoot 'mpl-cache'
& "$caseRoot/plot/Scripts/python.exe" -B -X utf8 ./reproduce.py --template ./template.json --plot-python "$caseRoot/plot/Scripts/python.exe" --web-python "$caseRoot/web/Scripts/python.exe" --case-dir "$caseRoot/case"
if ($LASTEXITCODE -ne 0) { throw "Sample check failed. See $caseRoot/case." }
```

在正式仓库中可从本目录执行相同命令，将 `--template ./template.json` 改为 `--template ../pyramid-geoplot-point-map.json`。端口 6543 已占用时，可在复验命令追加 `--port` 和一个可用端口。脚本运行结束后会关闭本次启动的 Pyramid 服务。

## 核对复验产物

- `plot.log` 记录 Fiona 读取到的 EPSG:4326、A 和 B 的两组坐标。`plot/` 内保留两份 GeoJSON 和可打开的 PNG。
- `plot.json` 记录图片尺寸和每种标记颜色的像素中心。像素坐标从左上角起算。核对蓝点 A 不变，红点 B 的横坐标增大且高度基本不变。
- `http.json` 保存五次真实 GET 请求、状态码、完整响应头、响应与交付文件 SHA-256。`matches_file` 来自字节比较。期望健康检查为 200 且正文字节为 `ok`，图像依次为 404、200、200、404。
- `web.log` 和 `server-exit.json` 记录本地服务处理请求及退出。两份安装报告、`installed-*.txt` 与案例记录一起保留，以便回查选用的构件和最终版本。

该复验使用两个固定样例点、静态 PNG 和本地回环服务。接入用户数据、改变平台或依赖组合，以及执行个性化指南中的其他操作时，各项结果需要独立验证。
