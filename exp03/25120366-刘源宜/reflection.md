# 实验 3 反思：医学文档实体与关系抽取

## 1. 语料、黄金集与实验配置

- **语料来源与规模**：通过 NCBI E-utilities 从 PubMed 公开检索抓取 **12 篇真实肿瘤与药物基因组学摘要**（`PMID_29462255`、`PMID_26837842`、`PMID_38723373`、`PMID_38291745`、`PMID_34081848`、`PMID_38819031`、`PMID_37673617`、`PMID_15549594`、`PMID_40531151`、`PMID_24353160`、`PMID_38438735`、`PMID_20350658`），切分为 **36 个段落**，每段保留稳定的 `doc_id`、`para_id`、`title` 与 `source_url`。
- **人工黄金集（`validate-gold` 校验 0 错误）**：
  - 共 **`28` 条三元组**，覆盖全部 4 类课程关系：`治疗`（`16`）、`抑制`（`5`）、`诱发`（`4`）、`突变`（`3`）；每条 `evidence` 均为对应段落的逐字原句子串且同时包含头尾实体。
  - 共 **`82` 条实体**（含 `35` 条独立实体行），遇到否定、未证实或背景描述（如 `PMID_38291745/p01` 的 `"conventionally considered not amenable to anti-HER2 targeting agents"`、`PMID_38819031/p03` 的 `"not detected"`）按课程规范跳过关系、仅保留实体。
  - 关系判别热身练习（`main.py exercise`）得分 `5/5`。
- **受控实跑配置**：本机 Ollama 服务（仅通过环境变量 `LAB_LLM_BASE_URL` 配置，代码中无任何硬编码地址或密钥），模型 `qwen3:4b`，`temperature=0.0`，`no_think=true`、`json_mode=true`、`max_tokens=1024`。对全部 36 段交替请求 Prompt A 与 Prompt B（共 `72` 次调用），B 相比 A 仅增加逐字原句引证与无证据省略三元组的要求。

## 2. Prompt A 与 Prompt B 定量对比（真实运行结果）

| 指标 | Prompt A | Prompt B（逐字证据约束） | 观察与说明 |
|---|---:|---:|---|
| 实体 Precision / Recall / F1 | `0.0000` / `0.0000` / **`0.0000`** | `0.0000` / `0.0000` / **`0.0000`** | TP 均为 0（中文枚举漂移为英文） |
| 三元组 Precision / Recall / F1 | `0.0000` / `0.0000` / **`0.0000`** | `0.0000` / `0.0000` / **`0.0000`** | TP 均为 0（全部关系名不在中文字典） |
| 预测关系行数 | `14` | `10` | B 输出更克制 |
| 非法关系数 / 比例 | `14` / **`100.0%`** | `10` / **`100.0%`** | 全为英文关系词 |
| 缺少证据数 | **`6`** | **`0`** | B 的逐字证据要求直接消除了空证据 |
| 溯源检查未通过数 | `8` | `5` | B 略有下降但仍未根除 |
| Schema 错误行数 | `26` | `14` | 全部预测行都存在英文类型/关系漂移 |
| 无效响应数（/36） | **`33`** | **`35`** | 极严重的输入 JSON 回显退化 |

> **诚实结论**：在 `qwen3:4b` 零样本、`format="json"` 与“中文指令 + 英文原文”的组合下，本次实跑**整体抽取质量极差**，不能宣称 F1 有所提升。唯一清晰的正向受控变化是：**Prompt B 追加逐字证据要求后，缺证据数从 `6` 降到了 `0`，溯源未通过数从 `8` 降到了 `5`**。此外，离线回放课程虚构样例（`replay`）时 Prompt A/B 三元组 F1 分别为 `0.7368` / `0.8750`、非法关系率从 `9.1%` 降至 `0.0%`，验证了评测脚本本身工作正常。

## 3. 真实错误案例分析（对照 `errors.jsonl` 与 `raw_responses.jsonl`）

本次共产生 4 类非常典型的真实错误，选出 5 条具体案例记录如下：

1. **输入 JSON 原样回显退化（`PMID_29462255/p01` Prompt B、`PMID_26837842/p01` Prompt A/B 等；共 A=`30` / B=`34` 次）**
   - 现象：模型返回了语法完全合法的 JSON，但键名却是输入时的 `{"doc_id": ..., "para_id": ..., "text": ...}`，完全没有生成 `entities` 和 `triples`，甚至在复述时轻微损坏了字符（如 `PMID_26837842/p02` 把 `nilotinib` 错写成 `nilotin:ib`、`PMID_38723373/p01` 把 `PMID_38723373` 写成 `PMID_38723:38723373`）。
   - 原因：4B 小模型在 `format="json"` 强约束下看到 user 消息本身是一个合法 JSON 对象，发生了严重的复制/回显捷径退化。

2. **中英 Schema 枚举全面漂移（`PMID_37673617/p01`，Prompt A & B）**
   - 现象：虽然模型正确识别出了核心对象，但把课程要求的中文类型 `药物/基因/疾病` 全部写成了英文 `drug/gene/gene variant/disease/process`，把关系写成了 `treats`、`has variant`、`mutated`、`causes`、`enhances`、`leads to`、`binds to`、`inhibits`、`is mutated`，导致严格字典校验全部判为非法。

3. **输出超长导致 JSON 截断（`PMID_29462255/p01`，Prompt A）**
   - 现象：模型逐词罗列了大量冗长实体名（如 `metastatic EGFR-mutant non-small-cell lung cancer`）并重复复制整段摘要作为证据，达到 `max_tokens=1024` 上限时截断在 `"relation":`，引发 `Expecting value` 解析错误。

4. **关系方向颠倒与错误连边（`PMID_38438735/p01`，Prompt A）**
   - 预测输出：`PD-1 → treatment → sintilimab`、`VEGF → treatment → colorectal cancer`、`colorectal cancer → treatment → microsatellite stable/proficient mismatch repair`，且全部 `evidence` 为空 `""`。
   - 原文事实：`sintilimab` 是靶向 `PD-1` 的单抗、`bevacizumab` 是靶向 `VEGF` 的单抗，两者均用于治疗 `MSS/pMMR colorectal cancer`。小模型不仅弄反了“药物-靶点”方向，还把基因和疾病亚型全部套用了 `treatment` 标签。

5. **逐字证据存在但实体边界/关系语义不符（`PMID_37673617/p01`，Prompt A & B）**
   - 预测输出：`Sotorasib (LUMAKRAS®) → treats → non-small cell lung cancer (NSCLC)`，证据为 `"The gene mutation that produces KRAS G12C protein, which is the target of sotorasib, is one of the oncogenic drivers observed in non-small cell lung cancer (NSCLC)"`。
   - 溯源诊断：不仅关系词非法、实体带了括号商品名，而且这段“证据”里甚至没出现大写的 `Sotorasib (LUMAKRAS®)`（原文是小写 `sotorasib`），更没有直接陈述“治疗”结论，只说明了它是靶点。这正是**即便通过了粗略子串匹配，也绝不等于语义上支持该关系**的典型例子。

## 4. 人工核验边界与交给实验 4 的数据

基于上述实测结果，如果直接把未核验的模型候选（`22` 条）输入实验 4，将引入大量噪声和非法关系。因此我在 `review.jsonl` 中严格执行了核验门控：

- 全部 **`22` 条模型候选**均因非法关系/类型漂移、缺证据、方向错误或实体边界不符，保留为 **`待核验`**（不进入下游 RAG）。
- 对 12 篇 PubMed 摘要逐段人工对照原文核验确认的 **`28` 条三元组**（`治疗` 16、`抑制` 5、`诱发` 4、`突变` 3）标记为 **`已核验`**，经 `main.py verify` 严格校验后导出为 `verified.jsonl`、`verified.json`、`verified.csv` 交给实验 4 使用。

## 5. 个人收获与改进方向

这次真实运行给了我一个非常直观的工程教训：**小参数模型在跨语言（中文指令 + 英文医学文本）零样本抽取下极易发生回显退化和 Schema 漂移**，仅仅加一句自然语言提示词远远不够。如果后续要做迭代优化，可以在不泄露测试集的前提下考虑：提供 1 个中文枚举的 few-shot 示例、使用 JSON Schema（而不是自由 `format="json"`）强制枚举值与字段名、或在 Prompt 中增加英文-中文枚举对照表，并继续保留人工核验作为知识入库的硬门控。
