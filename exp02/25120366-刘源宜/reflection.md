# 实验 2 反思：基于 TextCNN 的情感分类

## 1. 数据校验与实验设置

本实验严格复用实验 1 同一次运行生成的训练样本与 `window_5` 交接包（`embedding.npy`、`vocab.json`、`preprocessing.json`），并通过 `run_manifest.json` 校验 `training_sha256`（`3cdccbbb10da...`）及预处理契约一致。

- **数据集规模与防泄漏检查**：
  - `train`：`5,000` 条唯一英文评论（与 `dev` / `test` 文本重叠为 **`0`**）
  - `dev`：去除与 `test` 同文的 `1` 条评论后保留 **`1,000`** 条（`dev_removed_test_overlap = 1`）
  - `test`：保持完整冻结 **`1,001`** 条（负面 `494` / 正面 `507`）
- **标签映射**：原始 Amazon CSV 标签 `1`（负面）→ `0`，`2`（正面）→ `1`。
- **模型与训练协议**：输入截断/补齐至 `100` 个词位，词表大小 `11,326`（含 `<PAD>=0`、`<UNK>=1`），向量维度 `128`，卷积核窗口 `(3, 4, 5)` 各 `100` 个滤波器；1-max 池化前显式屏蔽越界 padding 窗口；`Dropout(0.5)` + `Linear(300, 2)`；`Adam(lr=1e-3)`，`batch_size=64`，`epochs=5`，`seed=42`。
- **受控对照变量**：`A_random` 与 `B_word2vec` 在训练前重置同一随机种子，共享全零 `<PAD>` 行、相同的随机 `<UNK>` 行以及相同的批次顺序和 Dropout 序列；唯一差异是 `B_word2vec` 的 `embedding.weight[2:]` 初始化自实验 1 的 `window_5/embedding.npy`。两组均继续端到端微调词嵌入。

## 2. 训练过程与测试集对比

### 逐轮开发集表现

| Epoch | A_random Train Loss | A_random Dev Macro-F1 | B_word2vec Train Loss | B_word2vec Dev Macro-F1 |
|---:|---:|---:|---:|---:|
| 1 | 0.7351 | 0.7200 | 0.6267 | **0.7679** |
| 2 | 0.5408 | 0.7780 | 0.4878 | 0.7848 |
| 3 | 0.4526 | 0.7829 | 0.4193 | **0.7986**（最佳） |
| 4 | 0.3973 | 0.7947 | 0.3902 | 0.7969 |
| 5 | 0.3200 | **0.7999**（最佳） | 0.3170 | 0.7958 |

### 冻结测试集一次评估结果

| 组别 | 最佳 Epoch | Test Accuracy | Test Macro-F1 | Test Loss | 混淆矩阵 `[[TN,FP],[FN,TP]]` | 负类 P / R / F1 | 正类 P / R / F1 |
|---|---:|---:|---:|---:|---|---|---|
| A：随机初始化 | 5 | 0.7982 | 0.7978 | 0.4252 | `[[377, 117], [85, 422]]` | 0.8160 / 0.7632 / 0.7887 | 0.7829 / 0.8323 / 0.8069 |
| B：Word2Vec 初始化 | 3 | **0.7992** | **0.7992** | 0.4346 | `[[405, 89], [112, 395]]` | 0.7834 / 0.8198 / 0.8012 | 0.8161 / 0.7791 / 0.7972 |

**结论解读**：
- **收敛速度明显加快，但最终上限几乎持平**：在第 1 轮结束时，Word2Vec 初始化的 `dev_macro_f1` 比随机初始化高出 `+0.0479`（`0.7679` vs `0.7200`），且在第 3 轮即达到最佳；而最终测试集 Accuracy 仅从 `0.7982` 升至 `0.7992`（`+0.0010`），Macro-F1 从 `0.7978` 升至 `0.7992`（`+0.0014`），差异非常小。
- **两组的类别偏向发生反转**：`A_random` 偏重预测正面（正类召回 `83.23%`、负类召回 `76.32%`），而 `B_word2vec` 明显拉高了负类召回（`81.98%`），但以正类召回下降（`77.91%`）为代价，测试集上共有 `69` 条“A 错 B 对”、`68` 条“A 对 B 错”和 `133` 条“两组均错”（合计 `270` 条误差/分歧记录）。

## 3. 5 条典型误判 / 分歧样本分析（摘自 `errors.csv`）

1. **双重转折与否定比较导致两路同错（`test_index=39`，`gold=negative`，`A=positive (0.5614)`，`B=positive (0.5239)`，`oov=3/74`）**
   - 标题：`Disappointing`
   - 原文摘录：`"I haven't seen the movie Swordfish because I've heard it's not that great, but I have heard plenty from Paul Oakenfold. His mix CDs set the high mark for trance compilations, but this soundtrack is most definitely not his best work. These tracks sound contrived and completely out of context."`
   - 分析：前半段出现了 `"set the high mark"`、`"best work"`、`"great"` 等高权重正面短语，虽然前面接了 `"not that great"` 和 `"most definitely not his best work"`，但 3–5 元局部卷积难以长距离判断否定作用域与两次 `but` 后的情感反转，导致两路都被拉向了正面边界（概率 `0.56` / `0.52`）。

2. **高 OOV 与“负面词汇写好评”的影评风格（`test_index=205`，`gold=positive`，`A=negative (0.3620)`，`B=negative (0.3704)`，`oov=19/100`）**
   - 标题：`Wonderfully bizarre!`
   - 原文摘录：`"One could describe the setting as grim - urban decay at its worst with a strongly interwoven theme of sterile sexuality. The droning soundtrack adds to the mood of claustrophobia. A spineless protagonist sporting an astonisghing hairstyle finds himself trapped in a world without logic..."`
   - 分析：前 100 个词里有 **`19` 个 OOV**（含拼写错误 `astonisghing` 和生僻文学词），几乎五分之一信息退化为 `<UNK>`；同时评论用 `grim`、`worst`、`decay`、`claustrophobia`、`spineless`、`trapped` 描述电影营造的荒诞氛围，其实是高度称赞。TextCNN 缺少篇章语境理解，直接把大量表面负面词池化为负面判断。

3. **A 错 B 对：Word2Vec 预训练带来更好泛化（`test_index=13`，`gold=positive`，`A=negative (0.4316)`，`B=positive (0.7434)`，`oov=6/73`）**
   - 标题：`THE BEST`
   - 原文摘录：`"It has taken me forever to find the perfect foundation for my senstive skin. I have rosesea, and you would not know it when I have my powder on. It stays put. It does not come off on your hand when you rub your face. ... You never get the caked on feeling..."`
   - 分析：正文中连续出现 `"would not know"`、`"does not come off"`、`"never get"` 等看似负面的否定结构（实际在夸粉底不脱妆、不卡粉），同时包含拼写变体导致 `6` 个 OOV。`A_random` 被这些局部否定词误导判为负面（`0.4316`），而 `B_word2vec` 结合预训练向量对 `best`/`perfect`/`stays` 等词的更稳健表征，以 `0.7434` 正确判为正面。

4. **A 对 B 错：轻度反讽与反直觉转折（`test_index=19`，`gold=negative`，`A=negative (0.3124)`，`B=positive (0.5282)`，`oov=1/63`）**
   - 标题：`Boring isn't the word for it!`
   - 原文摘录：`"My 2 year-old daughter received this toy for her 2nd birthday. She was so excited about it and played with it for all of an hour. That was a month and a half ago and Lily hasn't been played with since. She really doesn't do much. She only sings two songs! Really, really boring toy."`
   - 分析：文本中出现了 `"so excited"`、`"birthday"`、`"played with it"` 等常出现在正面玩具评论中的搭配，B 组在词向量初始化阶段更早将这类场景词关联到好评，而未能压过结尾的 `"boring"` 和标题 `"Boring isn't the word for it!"`，以 `0.5282` 的微弱优势误判为正面。

5. **低 OOV 仍高置信度误判：标签/正文落差（`test_index=485`，`gold=negative`，`A=positive (0.9754)`，`B=positive (0.9531)`，`oov=0/50`）**
   - 标题：`Pop-up Play Barn`
   - 原文摘录：`"Gave this to my 4-year-old niece for Christmas and she played with it for a while then moved on. It's small; really just big enough for her and a few toys. Easy pop-up and break down; great for small places and small people."`
   - 分析：虽然 **OOV 为 0**，但评论本身措辞非常克制温和（`"Easy pop-up"`、`"great for small places"`），仅有隐性的抱怨 `"played with it for a while then moved on"` 与 `"It's small"`。在缺乏明确负面情感词时，模型给出了极高的正面置信度（`0.9754` / `0.9531`），这也说明数据本身的标注噪声与隐性差评构成了简单词袋/浅层卷积模型的性能天花板。

## 4. 新评论现场对比预测

在两句自定义转折句上分别调用 `main.py predict`：

| 测试评论 | OOV 数 | A_random（P_neg / P_pos） | B_word2vec（P_neg / P_pos） | 真实含义 |
|---|---:|---|---|---|
| `"The screen is very clear, but the battery life is terrible."` | 0 | `negative`（`0.6303` / `0.3697`） | `negative`（`0.5502` / `0.4498`） | 偏负面 |
| `"I expected a great product, but it broke on the second day."` | 0 | `positive`（`0.0339` / **`0.9661`**） | `positive`（`0.1510` / **`0.8490`**） | 明确负面 |

第 2 句的对比非常典型：**`terrible` 缺失时，两路都被前半句的 `"a great product"` 强烈主导，误判为正面**；虽然 `B_word2vec` 的错误置信度比 `A_random` 低了一些（`0.8490` vs `0.9661`），但依然没能理解 `"expected ..., but it broke"` 的语义转折。

## 5. 个人遇到并解决的问题与衔接思考

本实验直接印证了实验 1 的预判：当训练语料仅有 5,000 条时，Word2Vec 预训练向量确实能加快早期收敛、改变类别召回权衡，但在“反义词靠近”（如实验 1 中 `good`–`bad` 相似度达 `0.7472`）与浅层 TextCNN 无法建模长距离否定/转折的共同限制下，整体 Macro-F1 只带来了 `+0.0014` 的微小变化。在工程实现上，通过严格校验 `training_sha256`、`dev` 与 `test` 去重剔除（移除 1 条重复样本）以及训练前重置随机种子和共享 `<PAD>`/`<UNK>` 行，保证了这次对比实验的可解释性与公平性。
