# 实验3 反思：医学文档实体与关系抽取

本实验使用 14 篇公开 PubMed 摘要（每篇 1 段，保留 PMID 和段落号）和 39 条人工标注三元组。关系判别短练习 5 题全部答对：治疗、抑制、诱发、突变、无明确关系。Prompt A 只要求按 Schema 输出实体和三元组；Prompt B 在 A 的基础上要求 evidence 逐字引用原文，找不到支持就直接省略。同一 DeepSeek 模型、同一温度 0、同一语料和黄金集，只改提示词。

| 指标 | Prompt A | Prompt B |
|---|---:|---:|
| 实体 Precision / Recall / F1 | 0.261 / 0.649 / 0.372 | 0.279 / 0.754 / 0.408 |
| 三元组 Precision / Recall / F1 | 0.196 / 0.282 / 0.232 | 0.231 / 0.308 / 0.264 |
| 非法关系比例 | 0.0% | 0.0% |
| 无证据数 | 0 | 0 |
| 溯源检查未通过数 | 30 | 25 |

B 比 A 的实体 F1 高 0.036、三元组 F1 高 0.032，召回提升更明显；非法关系比例都是 0，说明模型没有自造关系名。但证据约束只把溯源未通过从 30 降到 25：A 有 8 条“evidence 不是原文逐字子串”，B 降为 0；B 仍有 25 条“证据没有同时包含头尾实体”。也就是说，Prompt B 让引文变成了原文子串，却没有保证这段子串真的包含两个实体、更没有保证它支持该关系。模型还多抽了大量实体：A 多抽 161 个、B 多抽 151 个，实体 P 低很大程度上是因为黄金集只包含三元组端点，模型另外抽出的疾病/基因/描述性短语没有被计为正确。这一点是标注范围带来的限制，不应解释成模型完全胡抽。

五条典型错误：

1. A 版输出 `Osimertinib --治疗--> T790M`；B 版没有保留这个短尾实体，而是输出 `Osimertinib --治疗--> T790M-positive advanced non-small-cell lung cancer`。原句只说 osimertinib 对 EGFR-TKI 敏感突变和 T790M 耐药突变有选择性，正确关系应是 `EGFR --突变--> T790M`。两版都把“耐药突变”侧写成了可治疗的对象，属于过度推断和关系混淆。
2. A 版输出 `capmatinib --诱发--> peripheral edema`。原文是“most frequently reported adverse events were peripheral edema (in 51%) and nausea (in 45%)”，没有说 capmatinib 诱发水肿；证据也不包含 capmatinib。这是把试验背景里的伴随事件写成了因果关系。
3. A/B 两版都输出 `Osimertinib --治疗--> CNS metastases`。原文是“metastases to the central nervous system (CNS)”，模型把短语改写成 CNS metastases；引文没有逐字包含头尾实体，而且亚组 PFS 获益不等于“治疗 CNS 转移”。
4. B 版输出 `Capmatinib --治疗--> MET-amplified advanced NSCLC`，evidence 是“The efficacy in MET-amplified advanced NSCLC was higher…”。这句没有 capmatinib，模型是在凭上下文补主语，证据不是自包含的。
5. 两版都把“epidermal growth factor receptor tyrosine kinase inhibitor”标成药物实体。这是实体边界和类型错误：真正的药物是 osimertinib，EGFR 是基因；长描述被当成药名，会污染实体集合。

人工核验时，模型额外候选留在 `review_candidates.jsonl`，最终只把 39 条逐条核对原文的黄金三元组标为“已核验”，导出 `verified.jsonl/json/csv` 交给实验4。A/B 共产生 56/52 条关系行，其中大量候选没有进入最终知识库，这符合“只把人工核验且带原文位置的记录交给下游”的要求。

这次实验让我体会到：有 Schema 约束和“逐字证据”还不够，模型会把合法关系名套到错误实体对上，也会把整段背景的常识补进一句原文没有说的话。实体边界、否定/条件/推测、大小写和别名归一化，都会影响严格匹配的 P/R/F1；如果后续要做得更稳，需要先统一实体名称规范，再谈提示词优化。

个人手记：这次我最大的收获是，模型输出“有证据”不等于“证据支持结论”。B 版把所有引文都变成了原文子串，可它仍会把一句只提到相关概念的话选作证据，仍有 25 条引文没有同时包含头尾实体。我原来以为加上逐字引用就能把幻觉压下去，实际它只能管引文格式，管不了语义。以后我会先问“这段原文能不能单独支撑这个方向”，再检查实体边界、否定和条件，最后才看 JSON 格式和 F1。这次结果也说明，标注口径和实体归一化要先定好。

说明：本次实验的代码运行和数据整理使用了 AI 助手，文中数值来自实际运行日志。
