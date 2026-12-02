# Travel Assistant 旅游攻略助手

## 挑战任务与组员

- 挑战任务名称：**Travel Assistant**
- 组员：**吴志恒、金千羽、姜子川、姚悦**
- 提交版本：**v1.8.0**

本项目是在本机运行的旅行规划助手。用户可以导入攻略文字和截图，提取地点与旅行体验，核验真实 POI，生成可编辑的分日行程，并通过对话继续调整。系统包含灵感推荐、聊天规划、动物画板、地图路线、出片打卡和地点口碑分析。

## 主要功能

- 攻略文字与截图导入、地点和体验提取、主题聚类及来源回查。
- 高德地点核验、候选推荐、同 POI 配图、餐饮与住宿筛选。
- DeepSeek 参与需求确认、偏好检索、基地选择、候选排程、结果复核和负反馈分析。
- 分日排程、首尾日约束、一日三餐、连续住宿、局部修复、版本恢复和一日游组合编排。
- 画板与地图联动、机位管理、公开摘要口碑分析及双五星展示。
- 无密钥的 MOCK 全流程演示，以及隔离数据库的自动化测试。

## 数据与方法

- **语义与证据**：DeepSeek 按当前用户原文输出结构化需求，代码校验逐字证据、字段来源和确认范围，避免把助手默认建议当成用户明确要求。
- **体验聚类**：采用凝聚层次聚类、平均链接和最大簇内距离约束；无向量服务时退回体验标签聚类。
- **候选推荐**：结合体验匹配、独立来源支持、证据质量和相对交通代价排序，并使用 MMR 控制重复。
- **真实排程**：DeepSeek 规划偏好检索并只选择候选编号；代码复核城市、餐饮锚点及半径、酒店品牌或星级、娱乐与餐饮偏好覆盖、首尾日和局部修改范围。
- **一日游组合**：对三个无序景点比较 6 种排列及两餐绕行，核验同一车站的往返路线，先预览再确认。
- **口碑分析**：对公开摘要做方面分类、情感分析、TF-IDF、Jaccard 聚类、贝叶斯评分和六因子可信度计算，综合评分与可信度分开展示。
- **隐私与安全**：模型不能直接写数据库。首次生成和修改须通过质量门禁；已有行程修改先预览再确认。真实密钥、计划、媒体和数据库不随源码提交。

详细方法见 `docs/DEVELOPMENT.md`、`docs/METHOD.md` 和 `docs/DAY_COMPOSITION_DESIGN.md`。

## 依赖

- Python 3.11；Windows 为主要运行环境，亦提供 macOS/Linux 启动脚本。
- Python 依赖见 `requirements-api.txt`；本地模型和 PDF 等完整可选依赖见 `requirements.txt`。
- 在线聊天和真实地点规划需要用户自行配置 DeepSeek、高德接口。博查/Tavily 为可选搜索配置。
- 不配置任何密钥也可使用 MOCK 演示模式。浏览器验收另需 Node.js 和 Playwright，运行应用本身不需要 Node.js。

## 启动方法

### Windows（推荐）

1. 安装 Python 3.11，并在安装时勾选 **Add Python to PATH**。
2. 完整解压本项目，双击 `run.bat`。首次启动会创建虚拟环境、安装依赖并打开图形配置界面。
3. 在浏览器访问 `http://127.0.0.1:5045/`。
4. 需要修改模型或地图配置时，运行 `configure.bat` 或 `configure-deepseek.bat`。

### 演示模式

在首次生成的 `.env` 中设置以下内容并重启，即可不消耗模型接口额度体验流程：

```dotenv
MOCK_MODE=true
LLM_DISABLE=1
```

### 手动启动

在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn server.main:app --env-file .env --host 127.0.0.1 --port 5045
```

macOS/Linux 可运行 `sh run.sh`，或将上述命令中的 Python 路径改为 `.venv/bin/python`。

## 使用流程

1. 新建计划，在「导入灵感」粘贴攻略文字或上传截图并分析素材。
2. 查看主题和候选地点，采用想去的地点，设置每日时间窗后生成并确认行程。
3. 也可直接在「聊天」描述目的地、天数、人数、预算、餐饮、住宿和玩法，按摘要确认后生成。
4. 在画板中增删卡片、调整连线、停留和子卡片；在地图查看路线，在「出片打卡」管理机位。

## 验证

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe tools\review_static.py
.\.venv\Scripts\python.exe tools\test_canvas_reset.py
```

当前提交版本通过 363 项 Python 测试及 62 个子测试，另有八套隔离浏览器验收。真实 DeepSeek/高德验收脚本位于 `tools/verify_*_live.py`，只有在本机配置接口后才会产生供应商请求，且所有行程写入均使用临时目录。

## 源码与数据说明

本目录包含完整源码、测试、启动脚本和文档，不包含子项目 `.git` 目录。`.env`、真实计划数据库、Chroma、媒体缓存、模型权重、虚拟环境和 `node_modules` 均未提交。阅卷时可先使用 MOCK 模式；在线功能由阅卷者在自己的 `.env` 中配置接口，不要将真实密钥提交到课程仓库。
