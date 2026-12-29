"""Спільні речі для всіх скриптів: шляхи, дані, метрики."""
import json
import os
import random
import sys
from pathlib import Path

# Transformers на відеокарті шукає в мережі прискорені «ядра» і може впертися в
# ліміт запитів Hugging Face. Вони не потрібні: рахуємо звичайним PyTorch.
os.environ["USE_HUB_KERNELS"] = "NO"

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
# Моделі важать сотні мегабайтів, тому на Windows тримаємо їх поза OneDrive.
# Не в AppData: Python з Microsoft Store непомітно перенаправляє цю папку.
MODELS = Path.home() / "kursova-nlp" / "models" if os.name == "nt" else ROOT / "models"
BASE_MODEL = MODELS / "base"            # попередньо навчений трансформер
FINETUNED = MODELS / "intent-classifier"  # наша донавчена модель
SEED = 42

RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
# Щоб українські літери правильно показувались у консолі Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

INTENTS = json.loads((DATA / "intents.json").read_text(encoding="utf-8"))
LABELS = list(INTENTS)                       # порядок намірів фіксований
LABEL2ID = {name: i for i, name in enumerate(LABELS)}


def load_split(name):
    """Читає data/train.csv або data/test.csv. Обидва підходи беруть той самий файл."""
    path = DATA / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"Немає файлу {path}. Скопіюйте папку data повністю.")
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df[df["text"].astype(str).str.strip() != ""]
    unknown = set(df["intent"]) - set(LABELS)
    if unknown:
        raise SystemExit(f"Невідомі наміри у {path.name}: {unknown}")
    return df.reset_index(drop=True)


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metrics(y_true, y_pred):
    """Дві метрики, обрані ДО експерименту: точність і macro-F1."""
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS,
                                       average="macro", zero_division=0))}


def save_json(name, obj):
    (RESULTS / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(name):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
