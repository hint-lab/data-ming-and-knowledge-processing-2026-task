# 实验 1 反思：词向量表示与相似度分析（Word2Vec）

## 1. 实验设置与数据校验

本次实验从公开数据集 `fancyzhx/amazon_polarity` 的 `train` 划分按随机批次抽样（`seed=42`）并去重，同时严格排除实验 2 将使用的 `dev.csv` 与 `test.csv`。全部运行在 Python `3.12.13`、`gensim 4.4.0`、`numpy 2.5.4`、`scipy 1.18.1`、`matplotlib 3.11.2`、`scikit-learn 1.9.1` 环境下完成，并通过子进程固定 `PYTHONHASHSEED=42` 保证可复现性。

- **训练集规模与分布**：`5000` 条唯一英文评论（负面标签 `1`：`2628` 条；正面标签 `2`：`2372` 条），`train_sample.csv` 与 `dev.csv` / `test.csv` 文本指纹重叠数为 **`0`**。
- **分词与词表统计**：采用与实验 2 对齐的预处理规则（NFKC 标准化、HTML 反转义与去标签、小写化、保留否定词 `not`/`no`/`never` 与英文缩写）。总 token 数 `406,109`，原始去重词数 `21,833`；在 `min_count=2` 下保留词表 **`11,324`** 个词、覆盖 `395,600` 个 token。评论长度最小 `8`、中位数 `72.0`、均值 `81.22`、P95 `165.0`、最长 `215`。
- **受控对照参数**：除 `window` 分别为 `2` 和 `5` 外，其余全部固定：CBOW、`vector_size=128`、`epochs=10`、`min_count=2`、`seed=42`、`workers=1`、`shrink_windows=False`、`alpha=0.025`、`min_alpha=0.0001`、`negative=5`、`hs=0`、`sample=1e-3`。

### 训练概况与词对相似度对照

| 项目 | window=2 | window=5 | 差值 (w5 - w2) |
|---|---:|---:|---:|
| 词表大小 | 11,324 | 11,324 | 0 |
| 训练耗时 (s) | 3.1561 | 3.4789 | +0.3228 |
| Gensim 累计训练损失* | 6,840,082.0 | 6,975,783.5 | — |
| `good` – `great`（核心） | 0.7686 | 0.6226 | -0.1460 |
| `good` – `bad`（核心） | 0.7464 | 0.7472 | +0.0008 |
| `phone` – `battery`（核心） | 0.8332 | 0.8363 | +0.0032 |
| `expensive` – `cheap`（核心） | 0.6057 | 0.7795 | +0.1737 |
| `screen` – `battery`（核心） | 0.7484 | 0.5592 | -0.1893 |
| `easy` – `difficult`（拓展） | 0.8121 | 0.7392 | -0.0729 |
| `love` – `hate`（拓展） | 0.6544 | 0.5166 | -0.1378 |
| `fast` – `slow`（拓展） | 0.8412 | 0.6501 | -0.1911 |
| `quality` – `price`（拓展） | 0.6971 | 0.7483 | +0.0512 |

> \*说明：不同窗口大小改变了每次中心词预测所覆盖的上下文样本数量，因此 Gensim 打印的累计 `training_loss` 不能用来直接比较两个窗口的语义质量优劣。

## 2. 窗口 2 与窗口 5 的近邻差异

对比 `neighbors.csv` 可以看到，在 5000 条评论规模下，小窗口更倾向于聚集**局部句法槽位可替换的词**，而大窗口更容易混入**同一讨论主题或商品评价场景的共现词**：

- **`good`**：`window=2` 的 Top-5 是 `cheap (0.8479)`、`nice (0.8444)`、`decent (0.8191)`、`great (0.7686)`、`funny (0.7682)`，大多是紧接在 `a/is/very/pretty` 后面的评价形容词；`window=5` 变成了 `nice (0.7724)`、`budget (0.7566)`、`overall (0.7534)`、`cheap (0.7505)`、`ok (0.7491)`，开始出现描述“性价比/总体评价”的主题词 `budget`、`overall`。
- **`great`**：`window=2` 聚集了 `nice (0.7774)`、`good (0.7686)`、`awesome (0.7522)`、`fantastic (0.7387)`、`wonderful (0.7311)` 等强句法同类形容词；到 `window=5`，`good` 跌出 Top-5，相似度也从 `0.7686` 降到 `0.6226`，被 `fun (0.7392)`、`mellow (0.6993)` 等更偏氛围/体验描述的词取代。
- **`battery`**：`window=2` 近邻为 `unit (0.8752)`、`cable (0.8604)`、`holster (0.8569)`、`card (0.8547)`、`disk (0.8522)`，主要是硬件配件名词；`window=5` 则引入了售后/物流与使用动作词 `shipping (0.9089)`、`unit (0.8937)`、`charge (0.8821)`、`replacement (0.8729)`、`card (0.8590)`，明显体现了更宽的上下文范围拉近了网购电子配件的整段话题词。
- **`price`**：`window=2` 给出 `size (0.7772)`、`investment (0.7689)`、`cost (0.7574)`、`camera (0.7540)`、`value (0.7497)`（多为抽象属性/近义词）；`window=5` 变成 `printer (0.8477)`、`sale (0.8240)`、`camera (0.8043)`、`copier (0.7997)`、`design (0.7942)`，明显更偏向与价格常一起讨论的具体商品品类。
- **`easy`**：`window=2` 同时命中同义词 `simple (0.7827)` 和反义词 `difficult (0.8121)`、`hard (0.7710)`，体现的是“在 `is/very ___ to ...` 槽位里可互换”；`window=5` 转为 `clean (0.8510)`、`dryer (0.7669)`、`perfect (0.7500)`、`breeze (0.7434)`、`assemble (0.7424)`，围绕家电/组装类“easy to clean / easy to assemble / a breeze”的主题搭配聚集。

## 3. 不符合直觉的结果与语料证据分析

从真实运行结果里，我挑出了 3 个明显反直觉的现象，并用语料统计和上下文原句做了排查：

1. **反义词高度相似：`good`–`bad` 在两个窗口下都高达 `0.7464` / `0.7472`，`expensive`–`cheap` 在 `window=5` 升至 `0.7795`，`poor` 的 Top-3 近邻里甚至出现了反义词 `outstanding (0.8499)`**
   - 语料证据：`good` 出现 `1496` 次、`bad` 出现 `469` 次，两词同评共现 `126` 次，且左邻词高度重合——`good` 的高频左邻是 `a (360)`、`very (146)`、`as (66)`、`is (61)`、`not (30)`、`so (30)`，`bad` 的高频左邻同样是 `a (55)`、`too (42)`、`so (23)`、`is (16)`、`not (14)`、`very (14)`；在 `window=5` 下两者共享上下文词型多达 `708` 个（Jaccard `0.2349`）。
   - `poor`（`170` 次）与 `outstanding`（`27` 次）同理，两者都常落在 `"<obj> is (very) ___"` 或 `"___ <noun>"` 槽位中（如样本 `"is very poor quality"`、`"clarity is outstanding"`、`"poor book construction"`、`"outstanding book"`），而 `outstanding` 频次很低，向量受少量高频功能词上下文主导，因而极易被拉到同样评价质量高低的词附近。
   - 同样地，`easy`（`342`）–`difficult`（`98`）共享 `very/is/it/too/extremely` 左邻与 `to/and/for` 右邻，在 `window=2` 下相似度高达 `0.8121`。这正是分布假说的固有特征：**它衡量的是上下文可替换性，而不是情感极性同向性**。

2. **跨品类“八竿子打不着”的词排第一：`phone` 的 Top-1 近邻在两个窗口下都是 `grill`（`0.9303` / `0.9305`）**
   - 语料证据：`phone` 频次为 `113`，`grill` 频次仅 `54`。抽样看原文片段：`"a cell phone don't waste"`、`"decent phone not as"`、`"new princess phone"`，以及 `"cheap ass grill cover"`、`"replace my grill cover"`、`"made my grill last"`、`"bought another grill"`。
   - 原因推断：在只有 `5000` 条、跨越多品类的 Amazon 评论子集里，电子产品评论和户外烤炉评论各自占的比例都不大，但 `phone` 和 `grill` 都充当了“被购买/替换/评价寿命的实体物品名词”角色（如 `my/a/the/another <noun>`），再加上低频词的向量方差较大，导致两者余弦相似度被抬到 `0.93` 以上。

3. **极端低频词挤进近邻：`quality` 与 `poor` 在 `window=5` 下均与 `grainy` 高度相似（`0.8251` / `0.8819`），同时数字 `22`、`740` 也进入 Top-5**
   - 语料证据：`grainy` 在整个语料中只出现了 **`6` 次**（刚好越过 `min_count=2` 门槛）。它几乎只出现在“image/picture quality is poor and grainy”这种极窄的语境里，导致向量高度集中在 `quality`/`poor`/`image` 附近并拿到高余弦值。这说明 `min_count=2` 在小语料下会保留不少采样噪声很强的低频词，其相似度分数不能与高频词等量齐观。

## 4. 真实观察、解释假设与二维投影局限

- **直接来自运行结果的事实**：数据量与标签分布、零重叠校验、词表规模 `11,324`、各词对相似度数值、Top-5 近邻排序、词频与共享上下文计数、以及 OOV 查询表现——用 `query` 查询 `new_unknown_word` 时，模型显式报告 `OOV (or multi-token); no vector available`，不会为词表外新词凭空生成向量。
- **属于解释假设的部分**：上面关于“为什么 `phone` 与 `grill` 相近”以及“小窗口偏句法、大窗口偏主题”的归因，都是结合语料样本分布做出的合理解释，若要严格验证因果，需要控制语料品类、提高样本量、调整 `min_count` 或改为 Skip-gram 做消融对照。
- **二维 PCA 投影的局限**：`window_2/pca.png` 与 `window_5/pca.png` 各自对同一批前 `200` 个高频词（图上仅标注前 `30` 个）**独立拟合** PCA。把 `128` 维压到 `2` 维会丢失大量几何结构信息，且两张图的坐标轴方向、正负号甚至旋转角度并未对齐，因此**不能**通过肉眼对比某词在两图中的绝对 `(x, y)` 位置来判定向量漂移。

## 5. 为什么近邻看着合理仍不能保证情感分类准确

本实验为实验 2（TextCNN）提供了 `window_5/embedding.npy`（形状 `(11326, 128)`，`float32`，`<PAD>` 行范数 `0.000000`，`<UNK>` 行范数 `0.450284`）、`vocab.json` 与 `preprocessing.json`。但从结果可以预判，Word2Vec 预训练向量并不能自动带来情感分类的大幅提升：

1. **反义词在几何空间紧邻**：`good`/`bad`（`0.7472`）、`expensive`/`cheap`（`0.7795`）、`quality`/`poor`（`0.8675`）在初始化阶段几乎指向相近方向，如果不经下游监督信号微调，很容易混淆正负情感。
2. **静态词向量缺乏语境消歧与篇章结构**：像 `"The screen is very clear, but the battery life is terrible."` 这类带转折（`but`）或否定作用域（`not good`）的句子，单靠静态词向量本身无法区分谁是主评价、否定修饰了哪个词。
3. **OOV 与低频噪声**：5000 条训练样本仅保留 `11,324` 个词，测试集中新出现的评价词和拼写变体全部会落到共享的 `<UNK>` 行，而像 `grainy`（6 次）这样的低频词初值也存在明显噪声。

这些局限正好留待实验 2 通过随机初始化 vs Word2Vec 初始化的端到端 TextCNN 对照实验去检验。

## 6. 实践过程遇到并解决的问题

在用 Hugging Face `datasets-server` 拉取 `5000` 条训练样本时，前 `3000` 条下载顺利，随后连续请求触发了 `HTTP Error 429: Too Many Requests`。我给下载逻辑补上了每次真实网络请求的 `0.8s` 间隔和对 `Retry-After` 响应头的退避重试，同时复用本地 `download_cache/` 里已缓存的批次，顺利补齐了全部 `5000` 条且没有破坏抽样种子和防泄漏校验。此外，在实现交接导出时专门核对了 `PYTHONHASHSEED=42`、`<PAD>` 全零与 `<UNK>` 固定种子随机行、以及 `run_manifest.json` 中的 `training_sha256` 校验，确保实验 2 可以无缝加载这次的 `window_5` 产物。
