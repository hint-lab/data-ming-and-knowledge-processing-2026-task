1.TextCNN模型结构:
class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_size):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_size, padding_idx=0
        )
        self.convolutions = nn.ModuleList(
            nn.Conv2d(1, 100, (width, embedding_size))
            for width in KERNELS
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(300, 2)
        )

    def forward(self, token_ids):
        embedded = self.embedding(token_ids).unsqueeze(1)

        # 统计每条评论的实际长度，用于屏蔽进入PAD区域的卷积窗口
        lengths = token_ids.ne(0).sum(dim=1)
        features = []

        for width, conv in zip(KERNELS, self.convolutions):
            activated = conv(embedded).squeeze(-1).relu()

            valid_starts = (lengths - width + 1).clamp_min(1)
            valid = torch.arange(
                activated.size(-1), device=token_ids.device
            ) < valid_starts[:, None]

            # 无效窗口置零，再进行1-max池化
            pooled = activated.masked_fill(
                ~valid[:, None, :], 0
            ).amax(dim=-1)
            features.append(pooled)

        return self.classifier(torch.cat(features, dim=1))

2.对照实验的核心:A、B的初始化
torch.manual_seed(seed)
model = TextCNN(
    len(vocab["id_to_token"]),
    vocab["vector_size"]
)

if initial is not None:
    with torch.no_grad():
        # B只替换普通词的向量，PAD和UNK仍与A共享初始值
        model.embedding.weight[2:].copy_(initial[2:])

3.训练与最佳模型选择
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(1, epochs + 1):
    model.train()

    for x, y in train_loader:
        optimizer.zero_grad(set_to_none=True)

        # 前向传播并计算损失
        loss = loss_fn(model(x), y)

        # 反向传播并更新参数
        loss.backward()
        optimizer.step()

    # 每轮结束后在开发集上评价
    score, _ = evaluate(model, dev_loader, loss_fn)

    # 保存开发集Macro-F1最高的模型
    if score["macro_f1"] > best_score:
        best_score = score["macro_f1"]
        best_epoch = epoch
        best_state = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }

# 恢复最佳轮次，再评估测试集
model.load_state_dict(best_state)
score, predictions = evaluate(
    model,
    DataLoader(test, batch_size=BATCH_SIZE),
    loss_fn
)



4.计算Accuracy、Macro-F1和混淆矩阵的计算
def metrics(target, prediction):
    matrix = torch.bincount(
        target * 2 + prediction,
        minlength=4
    ).reshape(2, 2)

    true_positive = matrix.diag()

    # 对每一类计算F1，再取平均得到Macro-F1
    totals = matrix.sum(0) + matrix.sum(1)
    f1 = 2 * true_positive / totals.clamp_min(1)

    return {
        "accuracy": float(true_positive.sum() / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": matrix.tolist()
    }















