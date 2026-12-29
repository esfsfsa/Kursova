"""Основне рішення: трансформер, донавчений розпізнавати наміри."""
import time

from common import BASE_MODEL, LABEL2ID, LABELS, set_seed  # першим: вимикає мережеві запити

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN, BATCH, LR, EPOCHS = 48, 16, 5e-5, 10


def _batch(tokenizer, texts, device=DEVICE):
    return tokenizer(list(texts), padding=True, truncation=True,
                     max_length=MAX_LEN, return_tensors="pt").to(device)


def train(texts, intents, seed, epochs=EPOCHS, on_epoch=None):
    """Донавчає модель. Повертає (tokenizer, model)."""
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    # Поверх трансформера додається новий шар: 768 чисел -> 12 намірів
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id=LABEL2ID).to(DEVICE)
    texts = np.array(list(texts), dtype=object)
    y = torch.tensor([LABEL2ID[i] for i in intents])
    steps = epochs * int(np.ceil(len(texts) / BATCH))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    # Крок навчання 10% часу зростає, потім плавно спадає до нуля
    warmup = max(1, steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / max(1, steps - warmup))))

    for epoch in range(epochs):
        model.train()
        order, total = torch.randperm(len(texts)), 0.0
        for start in range(0, len(texts), BATCH):
            idx = order[start:start + BATCH]
            out = model(**_batch(tokenizer, texts[idx.numpy()]), labels=y[idx].to(DEVICE))
            out.loss.backward()                                      # рахуємо градієнти
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # захист від стрибків
            optimizer.step()                                         # змінюємо ваги
            scheduler.step()
            optimizer.zero_grad()
            total += out.loss.item() * len(idx)
        if on_epoch:
            on_epoch(epoch + 1, total / len(texts), tokenizer, model)
    return tokenizer, model


@torch.no_grad()
def predict(tokenizer, model, texts):
    """Повертає (наміри, впевненість 0..1)."""
    model.eval()
    probs = []
    texts = list(texts)
    for start in range(0, len(texts), 32):
        logits = model(**_batch(tokenizer, texts[start:start + 32], model.device)).logits
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    probs = np.concatenate(probs)
    return [LABELS[i] for i in probs.argmax(1)], probs.max(1)


def latency(tokenizer, model, texts):
    """Середній час на одне повідомлення, мс. Завжди на процесорі, як і мовна модель."""
    model.to("cpu")
    predict(tokenizer, model, texts[:1])  # перший виклик завжди повільніший
    start = time.perf_counter()
    for t in texts:
        predict(tokenizer, model, [t])
    ms = (time.perf_counter() - start) / len(texts) * 1000
    model.to(DEVICE)
    return ms
