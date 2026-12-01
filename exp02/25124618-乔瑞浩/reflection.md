# 实验2：基于 TextCNN 的情感分类

说明：本次代码整理、补跑、结果分析和本文撰写由 AI 协助完成。以下记录来自实际运行，不代表本人已独立完成全部分析。

## 实验设置与结果

原实验1的训练产物未保留，因此使用实验1 PR #3 中的代码补跑。按照课程 prepare_data.py 从 Amazon Polarity 的 train 部分抽取5000条真实评论，种子42，去重并排除开发集和测试集重叠文本。使用 CBOW、128维、10轮、min_count=2，导出 window_5 的词向量。此次数据是重新抽取的样本，不能视为第一次实验的原始运行结果，也不用于与其他同学横向排名。

实验2完整复用此次实验1的训练CSV、词表和预处理。两组均采用长度100、卷积窗口3/4/5、各100个滤波器、Dropout 0.5、Adam学习率0.001、batch size 64、随机种子42，训练5轮。两组训练顺序相同，词嵌入均继续训练，PAD为零、UNK共享随机初值；按开发集Macro-F1选择模型，之后评估测试集。开发集中删除1条与测试集同文的评论，最终训练、开发、测试数量分别为5000、1000、1001。

| 模型 | 最佳轮次 | 测试Accuracy | 测试Macro-F1 |
|---|---:|---:|---:|
| A 随机初始化 | 5 | 0.801199 | 0.800814 |
| B Word2Vec初始化 | 4 | 0.808192 | 0.808192 |

混淆矩阵按负面、正面排列，行是真实标签，列是预测标签。A为 [[379,115],[84,423]]，B为 [[404,90],[102,405]]。

B的整体指标略高，但它把更多真实正面评论判成负面。词向量初始化没有保证每类都改善；本次只有一个种子，不能据此认定Word2Vec在所有设置下都优于随机初始化。词语共现关系也不等同于情感方向。

## 五条评论分析

以下案例选自本次 errors.csv。原因属于结合文本提出的解释，未通过消融实验验证。OOV数量仅统计模型实际使用的前100个词位。

1. “Loud - Don't get unless you plan on wearing ear plugs”：真实负面，A判正面，B判负面，OOV为1。“This pump works”与“quick inflation”是正面线索，但“loud enough to wake up the entire house”才是主要不满。A可能未充分处理转折及噪声问题的权重。
2. “A different anime”：真实正面，两组都判负面，OOV为9。开头“not your action-type anime”“no giant robots”主要描述作品类型，并非否定作品质量。评论较长，模型截断到100个词位，末尾“enjoy every moment of every episode”等明确赞美不能完整进入模型。否定词语境、专有名词和截断都值得检查。
3. “THE BEST”：真实正面，A判负面，B判正面，OOV为6。“does not come off”与“never get the caked on feeling”是通过否定缺点表达赞美；senstive、rosesea、faoundations等拼写也可能影响词表覆盖。不能仅凭OOV数量断定错误来源。
4. “its fiction/faction”：真实负面，两组都判正面，OOV为12。“making up the stories”与“he imagines”是在质疑叙述真实性，判断需要理解作者对书籍的立场。局部描述“detailed first person”等并不意味着推荐，较长文本还受到截断影响。
5. “Pure Fiction”：真实负面，两组都判正面，OOV为3。“an insult to my intelligence”直接表达不满，后文则转向事件调查和责任追究。主题性词语可能分散分类线索；OOV很少仍然出错，说明覆盖率不是充分解释。

这些案例说明，局部卷积可以识别部分短语，但处理否定范围、转折重点和长评论时仍可能失败。分析错误需要同时核对原文、输入截断和预测结果，不能只看最终准确率。

## 新评论推理

输入：The screen is very clear, but the battery life is terrible.

A预测负面，负面概率0.6308、正面概率0.3692；B预测负面，负面概率0.5837、正面概率0.4163。两组均判负面，但单条推理不能说明整体优劣。

## 复现

依赖使用课程实验2的 requirements.txt。main.py合并了课程lab_common.py，无需额外本地Python模块。以下命令从课程仓库根目录执行，将提交文件复制到当前目录命名为main.py后运行：

```bash
python main.py train --train-csv 2026-autumn/exp01-word2vec/data/train_sample.csv --dev-csv 2025-spring/exp02-sentiment-classificationn/dataset/dev.csv --test-csv 2025-spring/exp02-sentiment-classificationn/dataset/test.csv --handoff 2026-autumn/exp01-word2vec/outputs/formal/window_5 --output-dir outputs/exp02-new --epochs 5
python main.py predict --output-dir outputs/exp02-new "The screen is very clear, but the battery life is terrible."
```

训练CSV的SHA256：`3cdccbbb10da586d993203812e9bf3eaba283ead195ed09630f506edf6ca1424`。

本地保留 metrics.json、history.csv、curves.png、errors.csv 和两组模型权重；按照作业仓库要求，PR只提交main.py与reflection.md，不上传数据和模型。
