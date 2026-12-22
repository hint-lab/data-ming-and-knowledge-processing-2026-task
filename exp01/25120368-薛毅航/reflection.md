# 实验1 反思：词向量表示与相似度分析

本次用 5000 条 Amazon 英文评论训练 Word2Vec，固定 CBOW、128 维、10 轮、min_count=2、seed=42、workers=1、shrink_windows=False，只把 window 从 2 改成 5。训练样本中负面 2628 条、正面 2372 条，清洗后 406109 个 token，两个窗口的词表都是 11324 个词。训练脚本检查了训练集与 dev/test 的文本重叠，结果为 0；window_5 的 `embedding.npy`、`vocab.json`、`preprocessing.json` 交给实验2。

五组词对的余弦相似度如下。window 变化不是单调的：good–great 从 0.769 降到 0.623，expensive–cheap 从 0.606 升到 0.779，screen–battery 从 0.748 降到 0.559，good–bad 基本不变（0.746/0.747）。

| 词对 | window=2 | window=5 |
|---|---:|---:|
| good–great | 0.7685 | 0.6226 |
| good–bad | 0.7464 | 0.7472 |
| phone–battery | 0.8332 | 0.8363 |
| expensive–cheap | 0.6057 | 0.7795 |
| screen–battery | 0.7484 | 0.5591 |

近邻的差异比单一相似度更直观。window=2 时 good 的前五是 cheap、nice、decent、great、funny，window=5 时变成 nice、budget、overall、cheap、ok；小窗口更像在抓直接的同义/反义和评价词，大窗口混入了更多产品、价格、整体评价的语境。easy 在 window=2 的前五有 difficult、hard，window=5 则变成 clean、dryer、perfect、breeze、assemble，后者更像“easy to clean / easy to assemble”这类搭配。window=2 的 bad 前五有 cool、cute、funny，window=5 有 sad、funny、stupid、hype、creepiness；小窗口里的 cool/cute 很可能来自“not bad”“bad ass”或短评中的共现，不能直接读成“bad 和 cool 同义”。

至少有两个结果不符合直觉。第一，window=2 的 screen 前五几乎是 control、wall、bag、bar、hole（相似度 0.92 以上），这些不是 screen 的语义近义词，更像短评论里反复出现的物理名词和商品描述；window=5 的 phone 近邻里还有 22、steering、kit，说明分词保留了数字、商品名和领域词，词频与共现会制造噪声。第二，window=5 的 poor 前五出现了 outstanding（0.850），这可能来自“not outstanding”或“poor … but outstanding”这类混合评价；同样，good 和 bad 的相似度始终在 0.75 左右，因为两者经常出现在相似的句式（尤其是否定和转折）里。余弦相似度衡量的是上下文分布，不直接编码情感极性。

上面的数值和近邻来自真实运行输出；对“为什么会出现这些近邻”的解释只是假设，需要用 concordance 或更多语料验证。二维 PCA/t-SNE 图也有局限：只取最多 200 个高频词、只标 30 个词，两个窗口分别拟合，坐标轴没有对齐，不能根据两图中某个点的绝对位置判断词向量变化。

近邻看着合理，仍不能保证情感分类准确。词向量是无监督的，good/bad 可以用在相同句法槽位；而情感分类需要区分否定、转折、反讽和整句极性。这个疑问留到实验2：用同一份 window_5 词向量初始化 TextCNN，再和随机初始化对比，看近邻的“语义合理性”到底能带来多少分类收益。

说明：本次实验的代码运行和数据整理使用了 AI 助手，文中数值来自实际运行日志。
