# 上大知讯 · 校园通知推荐与阅读兴趣聚类

[独立仓库](https://github.com/yunhuier/shu-insight) · [本次提交 `862a98b`](https://github.com/yunhuier/shu-insight/commit/862a98b03c1fcdde316b05e563770d11fd640f3b) · [下载对应源码](https://github.com/yunhuier/shu-insight/archive/862a98b03c1fcdde316b05e563770d11fd640f3b.zip) · [课堂演示材料](https://github.com/yunhuier/shu-insight/tree/862a98b03c1fcdde316b05e563770d11fd640f3b/docs/presentation)

## 挑战任务

上大知讯汇集上海大学官网、本科生院、研究生院和计算机学院的公开通知，帮助学生找到感兴趣的内容，并查看每条通知的推荐理由。

- **推荐系统**根据兴趣标签扩展关键词，按标题和摘要中的匹配证据划分相关层级，再结合受众、截止时间、来源和发布时间排序。
- **聚类模块**用字符级 TF-IDF 表示已读通知，对不同文章做时间加权 K-means 聚类，从最近阅读的文章所在簇提取兴趣词，用于个性化排序。

## 组员与分工

| 组员 | GitHub | 分工 |
| --- | --- | --- |
| 殷宇辉 | `yunhuier` | 项目设计与集成、通知采集、检索增强问答（RAG） |
| 苏锐 | `happyDepth` | 关键词扩展、推荐排序与评分解释 |
| 顾嘉禾 | `Jiahe-gln` | 文章聚类、用户画像及其与推荐算法的集成 |

## 本地运行

下载并解压上方源码，进入含 `app.py` 的项目根目录。在 Python 3.11 或 3.12 的虚拟环境中依次执行以下命令。Streamlit、scikit-learn、jieba 等依赖见 [pyproject.toml](https://github.com/yunhuier/shu-insight/blob/862a98b03c1fcdde316b05e563770d11fd640f3b/pyproject.toml)。

```sh
python -m pip install -e .
python scripts/import_official_preload.py --manifest data/official/preload-2026-10-25.json --database data/shu_insight.sqlite3
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

打开 <http://127.0.0.1:8501>。首次导入空库应显示 74 条历史通知，其中 53 条已读取正文，21 条仅有列表信息。使用预置数据演示推荐与聚类无需 API Key。可选的 RAG 问答需另配 DeepSeek API Key。

## 对照与错误分析

1. 在“为你推荐”中选择“竞赛”标签，保持关键词为空，先用“通用排序”查看结果。
2. 在“全部通知”中按“最新发布”依次点开前 10 篇不同通知。回到“为你推荐”，保留相同标签，切换为“聚类画像”，查看代表词，并展开“为什么排在这里？”比较受众契合分和排序变化。

本次用新库按上述顺序模拟阅读，10 篇通知聚成 2 类。“可能适用”的通知从 4 条增至 24 条，“直接相关”始终为 1 条。这个变化反映了受众信息对排序的影响，推荐质量仍需人工判断。

两种排序都把“课程教学设计竞赛”排在首位。标题命中了“竞赛”，但摘要写的是选拔参赛教师。对寻找学生赛事的用户，这是一次误推荐。改进方向是提取“谁能参赛”，并将参赛资格与发文单位分开判断。
