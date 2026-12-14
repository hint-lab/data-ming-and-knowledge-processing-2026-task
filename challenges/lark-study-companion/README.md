# 云雀伴学（Lark Study Companion）

## 一、基本信息

- **对应挑战任务**：关联规则挖掘与知识图谱 / 推荐系统（学习资料关联规则图谱 + 溯源问答 + 下一跳学习推荐）
- **组员**：`何雨珊`

---

## 二、核心功能与数据挖掘链路

系统以「**上传课件 → 文本特征提取 → 关联规则知识图谱 → 溯源问答与双层拒答 → MMR 下一跳学习推荐**」为完整闭环：

1. **资料库与类型感知切片**：
   - 支持上传 PDF、PPT/PPTX、Word、Excel/CSV、Markdown、代码与文本等资料。
   - 按文件结构自动切分语义切片（记录页码、小节标题），并基于中英文分词与 TF-IDF 提取结构化主题词集合 $T(d)$。
   - 提供资料卡片视图、首页缩略图与内置分栏阅读器。
2. **关联规则挖掘与无向知识图谱**（`agent/association_rules.py`）：
   - 将每个切片的主题词集合视为事务（Transaction），基于 Apriori 思想挖掘频繁项集并计算 Support / Confidence / Lift。
   - 筛选强关联规则生成无向概念知识图谱（支持力导向布局、缩放/平移、点击节点查看关联切片并直连提问），同时支持检索端查询扩展（Query Expansion）。
3. **自习室溯源问答与双层防幻觉拒答**（`agent/rag.py`）：
   - 按自习室会话隔离关联资料（`study_session_files`），严格仅检索当前会话勾选的资料切片。
   - 融合 TF-IDF 余弦相似度、归一化 BM25、查询词覆盖率、主题词命中与关联规则扩展命中进行多信号打分。
   - 通过「检索阈值门控 + 模型语义校验与 `[Si]` 引用溯源」双层拒答机制抑制幻觉。
4. **多样性下一跳学习推荐**（`agent/rag.py`）：
   - 基于已引用切片，综合 TF-IDF 相似度、主题词 Jaccard 重叠度与章节邻近信号打分，并采用 **MMR（Maximal Marginal Relevance）** 重排生成「继续学习」推荐卡片。

---

## 三、目录结构

```text
challenges/lark-study-companion/
├── app.py                     # 服务启动入口
├── requirements.txt           # Python 依赖
├── .env.example               # 环境变量模板
├── core/                      # 路径、配置与时间工具
├── agent/
│   ├── agent.py               # OpenAI-compatible LLM 调用与流式输出
│   ├── association_rules.py   # Apriori 关联规则挖掘与知识图谱构建
│   ├── attachments.py         # 多格式文档解析与结构化分段
│   └── rag.py                 # TF-IDF/BM25 混合检索、引用校验与 MMR 推荐
├── storage/
│   ├── chat_store.py          # SQLite 自习室会话、消息、资料与切片持久化
│   └── library_files.py       # 文件隔离存储、缩略图与预览生成
├── server/
│   ├── handlers.py            # HTTP / SSE 路由与静态资源服务
│   └── service.py             # 自习室与资料库业务逻辑编排
└── static/                    # Web 前端（主界面、自习室、资料库与 Live2D 伴学形象）
```

---

## 四、依赖与运行方法

### 1. 环境要求与依赖安装

推荐使用 Python 3.10+：

```bash
cd challenges/lark-study-companion
pip install -r requirements.txt
```

核心依赖见 `requirements.txt`：`python-dotenv`、`certifi`、`numpy`、`jieba`、`scikit-learn`、`scipy`、`pypdf`、`python-docx`、`openpyxl`、`Pillow`。

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，并填入兼容 OpenAI Chat Completions 协议的模型 API 配置（用于自习室问答与知识图谱节点问答）：

```bash
cp .env.example .env
# 编辑 .env，填写 API_KEY / MODEL / API_BASE
```

### 3. 启动服务

```bash
python app.py
```

启动后在浏览器访问：`http://127.0.0.1:8001`（端口可通过 `.env` 中的 `PORT` 修改）。
