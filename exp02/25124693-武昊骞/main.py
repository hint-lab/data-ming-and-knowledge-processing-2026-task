import torch
from torch import nn
from torch.utils.data import DataLoader

BATCH_SIZE = 64
KERNELS = (3, 4, 5)


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.convolutions = nn.ModuleList(
            nn.Conv2d(1, 100, (width, embedding_size)) for width in KERNELS
        )
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(300, 2))

    def forward(self, token_ids):
        embedded = self.embedding(token_ids).unsqueeze(1)
        # Mask windows that extend into padding before 1-max pooling.
        lengths = token_ids.ne(0).sum(dim=1)
        features = []
        for width, conv in zip(KERNELS, self.convolutions):
            activated = conv(embedded).squeeze(-1).relu()
            valid_starts = (lengths - width + 1).clamp_min(1)
            valid = torch.arange(activated.size(-1), device=token_ids.device) < valid_starts[:, None]
            pooled = activated.masked_fill(~valid[:, None, :], 0).amax(dim=-1)
            features.append(pooled)
        return self.classifier(torch.cat(features, dim=1))


def metrics(target, prediction):
    matrix = torch.bincount(target * 2 + prediction, minlength=4).reshape(2, 2)
    true_positive = matrix.diag()
    totals = matrix.sum(0) + matrix.sum(1)
    f1 = 2 * true_positive / totals.clamp_min(1)
    return {"accuracy": float(true_positive.sum() / matrix.sum()),
            "macro_f1": float(f1.mean()), "confusion_matrix": matrix.tolist()}


@torch.inference_mode()
def evaluate(model, loader, loss_fn):
    model.eval()
    total = 0.0
    predictions, targets = [], []
    for x, y in loader:
        logits = model(x)
        total += loss_fn(logits, y).item() * y.size(0)
        predictions.append(logits.argmax(dim=1))
        targets.append(y)
    target, prediction = torch.cat(targets), torch.cat(predictions)
    return {**metrics(target, prediction), "loss": total / len(target)}, prediction.tolist()


def train_model(name, data, initial, vocab, epochs, seed):
    train, dev, test = data
    # Reset model, dropout and minibatch ordering for each arm.
    torch.manual_seed(seed)
    model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
    if initial is not None:
        with torch.no_grad():
            # Share the random UNK row and zero PAD row between A and B.
            model.embedding.weight[2:].copy_(initial[2:])
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    dev_loader = DataLoader(dev, batch_size=BATCH_SIZE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_score = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.size(0)
        score, _ = evaluate(model, dev_loader, loss_fn)
        history.append({"model": name, "epoch": epoch, "train_loss": loss_sum / len(train),
                        "dev_loss": score["loss"], "dev_macro_f1": score["macro_f1"]})
        print(f"{name} epoch {epoch}: dev macro-F1 {score['macro_f1']:.4f}", flush=True)
        if score["macro_f1"] > best_score:
            best_score, best_epoch = score["macro_f1"], epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    score, predictions = evaluate(model, DataLoader(test, batch_size=BATCH_SIZE), loss_fn)
    return model, {"best_dev_epoch": best_epoch, **score}, predictions, history


def compare_initializations(data, vocab, embedding, epochs=5, seed=42):
    """用同一数据和设置比较随机初始化与 Word2Vec 初始化。"""
    results = {}
    for name, initial in (("A_random", None), ("B_word2vec", embedding)):
        _, scores, _, _ = train_model(name, data, initial, vocab, epochs, seed)
        results[name] = scores
    return results
