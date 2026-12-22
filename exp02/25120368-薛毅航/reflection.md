# 实验2 反思：基于 TextCNN 的情感分类

实验使用实验1的同一份训练 CSV、分词规则和 `window_5` 词表/词向量。训练集 5000 条，开发集原始 1001 条，其中 1 条与测试集同文被剔除，剩 1000 条；测试集 1001 条。训练集与开发/测试集没有文本重叠。TextCNN 输入 100 个词位，卷积窗口 3、4、5，每个窗口 100 个滤波器，池化前屏蔽超出有效长度的窗口，Dropout 0.5，Adam 学习率 0.001，batch 64，seed 42，CPU 训练 5 轮。

A 组随机初始化，B 组用 `window_5` 的 Word2Vec 向量初始化；两组都继续训练嵌入层，PAD 行为零，UNK 行共享同一随机初值，训练顺序和随机种子也相同。每组按开发集 Macro-F1 选最佳轮次，再在测试集评估一次。

| 组 | 最佳 epoch | 测试 Accuracy | 测试 Macro-F1 | 混淆矩阵（行真负/正，列预负/正） |
|---|---:|---:|---:|---|
| A 随机 | 5 | 0.7952 | 0.7947 | [[374,120],[85,422]] |
| B Word2Vec | 4 | 0.8122 | 0.8120 | [[389,105],[83,424]] |

B 的 Accuracy 和 Macro-F1 都比 A 高约 0.017。负类召回从 374/494=75.7% 升到 389/494=78.7%，正类召回从 83.2% 升到 83.6%，提升主要来自少把差评判成好评。但 dev 曲线的形状不同：A 从 0.7200 到 0.7780、0.7829、0.7897、0.8017，第 5 轮还在上升；B 从 0.7669 到 0.7819、0.7956、0.8030，第 5 轮回落到 0.7863。也就是说，A 的最佳轮次是 5，B 是 4；B 前几轮更快，但第 5 轮开始过拟合。若只固定 5 轮比较最后一轮，A 反而更高；按 dev 选最佳轮次后 B 更好。这个 1.7 个点的差距里有收敛速度的成分，不能全部归因于词向量本身。一个 seed、5 轮的证据也不足以说明差异稳定，后续至少要做多 seed 和配对检验。

从 `errors.csv` 选 5 条：

1. “Loud - Don't get unless you plan on wearing ear plugs”：“This pump works, but is loud enough to wake up the entire house…”；gold=negative，A=positive，B=negative。A 可能被 “works” 拉向正面，B 抓住了 “loud” 和标题里的 “Don't get”。这是 B 帮上忙的案例。
2. “THE BEST”：评论说 foundation “GREAT PRODUCT!!”“Easy to match”；gold=positive，A=negative，B=positive。B 比 A 更能利用 “best/great”；这条有 6 个未登录词（如 senstive、rosesea 等拼写错误），仍说明组合词和标题有作用。
3. “Go Walkabout”：说 “pretty impressed”“great information”“Well worth the price”；gold=positive，A=positive，B=negative。这是 B 反而判错的案例，可能与 B 对 “well worth the price” 一类短语的初始化有关；我也不能只凭结果断定原因。
4. “Not just a children's book!”：正文大量正面词，但末尾说 “the 1 star above appeared & isn't my real opinion - it's 5 stars all the way”；gold 却是 negative，A、B 都判 positive。这条很可能是标签噪声，而不是模型错误。
5. “One of the most outstanding films I have ever seen.”：正文有 “not seen this movie since the 1980's…hard when you can't find it”；gold=positive，A、B 都判 negative，且 OOV 为 0。说明即使没有未登录词，否定、长距离转折和混合语义仍会让模型看错。

用新评论 “The screen is very clear, but the battery life is terrible.” 现场比较：A 判 negative（0.6127），B 也判 negative（0.6008），但 B 的负面概率略低。模型都抓住了 “terrible”，但转折结构没有被显式建模。

我的体会是：实验1里看着合理的近邻没有直接变成大幅分类提升；预训练向量在这 5000 条同源评论上只是给嵌入层一个更好的起点，收益和训练轮数、数据规模、随机性纠缠在一起。后续我会把训练轮数固定到相同预算，做多 seed，并检查错误样本中否定、反讽、转折和词表覆盖的具体文本，而不是只看一个平均分。

说明：本次实验的代码运行和数据整理使用了 AI 助手，文中数值来自实际运行日志。
