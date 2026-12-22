"""实验2核心代码：比较随机词向量与 Word2Vec 初始化的 TextCNN。"""

from copy import deepcopy

import torch
from torch import nn


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            nn.Conv1d(embedding_dim, 100, k) for k in (3, 4, 5)
        )
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(300, 2))

    def forward(self, x):
        lengths = x.ne(0).sum(dim=1)
        embedded = self.embedding(x).transpose(1, 2)
        features = []
        for conv in self.convs:
            h = conv(embedded).relu()
            count = (lengths - conv.kernel_size[0] + 1).clamp_min(1)
            valid = torch.arange(h.size(2), device=x.device) < count[:, None]
            features.append(h.masked_fill(~valid[:, None, :], 0).amax(dim=2))
        return self.classifier(torch.cat(features, dim=1))


@torch.no_grad()
def macro_f1(model, loader):
    model.eval()
    matrix = torch.zeros(2, 2, dtype=torch.long)
    for x, y in loader:
        prediction = model(x).argmax(dim=1)
        matrix += torch.bincount((y * 2 + prediction).cpu(), minlength=4).reshape(2, 2)
    # 每类 F1 = 2TP / (2TP + FP + FN)，再对两个类别取平均。
    denominator = matrix.sum(0) + matrix.sum(1)
    return (2 * matrix.diag() / denominator.clamp_min(1)).mean().item()


def compare(train_loader, dev_loader, test_loader, embedding, epochs=5):
    """按验证集 Macro-F1 选最佳轮次，再比较两组测试集 Macro-F1。"""
    if epochs < 1:
        raise ValueError("epochs 必须至少为 1")
    embedding = torch.as_tensor(embedding, dtype=torch.float32)
    results = {}
    for name in ("random", "word2vec"):
        torch.manual_seed(42)
        if train_loader.generator is not None:
            train_loader.generator.manual_seed(42)
        model = TextCNN(*embedding.shape)
        if name == "word2vec":
            with torch.no_grad():
                model.embedding.weight[2:].copy_(embedding[2:])  # PAD、UNK 保持相同
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.CrossEntropyLoss()
        best_f1, best_state = -1, None
        for epoch in range(epochs):
            model.train()
            for x, y in train_loader:
                optimizer.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                optimizer.step()
            dev_f1 = macro_f1(model, dev_loader)
            print(f"{name} 第{epoch + 1}轮：验证 Macro-F1 {dev_f1:.4f}")
            if dev_f1 > best_f1:
                best_f1, best_state = dev_f1, deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        results[name] = macro_f1(model, test_loader)
        print(f"{name} 测试 Macro-F1：{results[name]:.4f}")
    return results
