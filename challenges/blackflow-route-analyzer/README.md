# 黑流树海的路线推荐

**挑战任务**　关联规则挖掘与推荐系统。以《明日方舟》集成战略「沉沦者的黑流树海」为例，在行动力和移动道具有限、部分节点仍被迷雾遮挡时，推荐下一步和后续路线。

**小组成员**　赵佳尧、薛紫宸、伍晋民、王晨旭

**提交版本**　[项目仓库](https://github.com/jiayaofm/blackflow-route-analyzer) · [v0.5.6](https://github.com/jiayaofm/blackflow-route-analyzer/releases/tag/v0.5.6) · [`fadf6747894ee0f8025232920ad89c4ee947d538`](https://github.com/jiayaofm/blackflow-route-analyzer/commit/fadf6747894ee0f8025232920ad89c4ee947d538)

## 运行路线分析器

**Windows 便携版**　下载 [Windows x64 压缩包](https://github.com/jiayaofm/blackflow-route-analyzer/releases/download/v0.5.6/Blackflow-Windows-x64-v0.5.6.zip)，完整解压到可写目录，双击 `Blackflow/启动规划器.exe`。压缩包已包含 Python，示例位于 `Blackflow/示例地图/`，双击 `Blackflow/课堂互动演示.html` 可查看实验报告。

**从源码运行**　推荐 Windows 64 位、Python 3.12 和 Chrome 或 Edge。以下命令使用 Git 下载本次提交。离线示例和数据复算只需要 Python 标准库，无需游戏客户端或 API 密钥。

```shell
git clone https://github.com/jiayaofm/blackflow-route-analyzer.git
cd blackflow-route-analyzer
git checkout fadf6747894ee0f8025232920ad89c4ee947d538
python portable.py
```

浏览器打开本地页面后，在左侧展开「示例、导入与导出」，点击「导入 JSON」，选择 [示例 10「先选路线再分配道具」](https://github.com/jiayaofm/blackflow-route-analyzer/blob/fadf6747894ee0f8025232920ad89c4ee947d538/examples/10-先选路线再分配道具.json)。源码版的示例位于 `examples/`。程序先确定可行的节点顺序，再为整段路线分配道具。该例的第一步使用标准引擎，第二步使用鸣笛。点击「只看下一步」可以单独查看首次移动。

该例显示的路线评分为 **11.45**，移动代价为 **1.25**。评分按节点价值、楼层和风险等规则计算，用于比较候选路线。移动代价单独计算。两项数值均未换算为实际游戏收益。

## 复现数据挖掘实验

我们将一次加工品移动记为一条记录，用支持度、置信度和提升度描述「加工品 → 落点类型」的关联。规划器只在原有排序条件相同、首步使用同一种加工品且历史样本足够时，才参考历史落点调整首站顺序。

在源码根目录另开终端，运行以下命令。也可以直接用浏览器打开下载到本地的 [`experiments/report.html`](https://github.com/jiayaofm/blackflow-route-analyzer/blob/fadf6747894ee0f8025232920ad89c4ee947d538/experiments/report.html) 查看交互报告。

```shell
python experiments/compare.py
```

脚本读取 [17 局游戏的 436 条匿名移动记录](https://github.com/jiayaofm/blackflow-route-analyzer/blob/fadf6747894ee0f8025232920ad89c4ee947d538/experiments/moves.csv)，每次留出完整一局，用其余 16 局的数据预测已知加工品对应的落点类型。实际落点类型出现在前三个候选中，就记为一次前三命中。

| 排序方法 | 首选命中 | 前三命中 |
| --- | ---: | ---: |
| 按全部落点的出现频次排序 | 69/436（15.8%） | 160/436（36.7%） |
| 按同一加工品的落点频次排序 | 79/436（18.1%） | 224/436（51.4%） |

按加工品分组后，前三多命中 64 次。实验衡量对历史落点类型的预测能力，无法据此推断通关率。公开版首次启动时导入的是精简演示记录，复算脚本直接读取完整匿名表。
