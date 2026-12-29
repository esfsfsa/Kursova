"""Крок 2. Донавчання класифікатора та оцінювання на data/test.csv.

    python src/step2_train.py              основний запуск (3 зерна)
    python src/step2_train.py --curve      ще й крива навчання (5/10/20 прикладів)
    python src/step2_train.py --validate   перевірка кількості епох без тесту
"""
import argparse

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from classifier import BATCH, DEVICE, EPOCHS, LR, latency, predict, train
from common import (BASE_MODEL, DATA, FINETUNED, LABELS, RESULTS, SEED, load_json, load_split,
                    metrics, save_json)

SEEDS = (42, 43, 44)


def subset(df, k, seed):
    """k прикладів на кожен намір."""
    return df.groupby("intent", group_keys=False).sample(n=k, random_state=seed)


def validate(train_df):
    """Кількість епох обираємо на частині train, тестові дані не чіпаємо."""
    fit, val = train_test_split(train_df, test_size=0.2, stratify=train_df["intent"],
                                random_state=SEED)
    history = []

    def report(epoch, loss, tok, model):
        acc = metrics(val["intent"], predict(tok, model, val["text"])[0])
        history.append({"epoch": epoch, "loss": loss, **acc})
        print(f"епоха {epoch:2d}  втрати {loss:.3f}  точність на валідації {acc['accuracy']:.3f}", flush=True)

    train(fit["text"], fit["intent"], SEED, on_epoch=report)
    save_json("validation.json", history)


def simple_models(train_df, test_df):
    """Прості орієнтири: найчастіший клас і TF-IDF + логістична регресія."""
    out = {}
    for name, model in {
        "majority": DummyClassifier(strategy="most_frequent"),
        "tfidf": make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
                               LogisticRegression(C=10, max_iter=2000, random_state=SEED)),
    }.items():
        model.fit(train_df["text"], train_df["intent"])
        pred = list(model.predict(test_df["text"]))
        out[name] = {**metrics(test_df["intent"], pred), "pred": pred}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curve", action="store_true")
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    if not (BASE_MODEL / "config.json").exists():
        raise SystemExit("Спершу запустіть: python src/step1_get_base_model.py")
    train_df, test_df = load_split("train"), load_split("test")
    print(f"Пристрій: {DEVICE}. Навчальних: {len(train_df)}, тестових: {len(test_df)}", flush=True)
    if args.validate:
        return validate(train_df)

    save_json("simple_models.json", simple_models(train_df, test_df))
    import pandas as pd
    oos = pd.read_csv(DATA / "out_of_scope.csv", encoding="utf-8-sig")
    runs = []
    for seed in SEEDS:
        tok, model = train(train_df["text"], train_df["intent"], seed)
        pred, conf = predict(tok, model, test_df["text"])
        run = {"seed": seed, **metrics(test_df["intent"], pred), "pred": pred,
               "confidence": [round(float(c), 4) for c in conf]}
        if seed == SEED:  # цю модель використовує чат-бот
            run["latency_ms"] = latency(tok, model, list(test_df["text"]))
            run["oos_confidence"] = [round(float(c), 4) for c in predict(tok, model, oos["text"])[1]]
            tok.save_pretrained(FINETUNED)
            model.save_pretrained(FINETUNED)
        runs.append(run)
        print(f"зерно {seed}: точність {run['accuracy']:.3f}, macro-F1 {run['macro_f1']:.3f}", flush=True)
        del model
    f1 = [r["macro_f1"] for r in runs]
    save_json("finetuned.json", {
        "device": DEVICE, "epochs": EPOCHS, "lr": LR, "batch": BATCH, "runs": runs,
        "mean_accuracy": float(np.mean([r["accuracy"] for r in runs])),
        "mean_macro_f1": float(np.mean(f1)), "std_macro_f1": float(np.std(f1, ddof=1))})

    if args.curve:
        curve = []
        for k in (5, 10, 20):
            for seed in SEEDS:
                part = subset(train_df, k, seed)
                tok, model = train(part["text"], part["intent"], seed)
                m = metrics(test_df["intent"], predict(tok, model, test_df["text"])[0])
                t = simple_models(part, test_df)["tfidf"]
                curve.append({"k": k, "seed": seed, **m, "tfidf_macro_f1": t["macro_f1"]})
                print(f"{k} прикладів, зерно {seed}: macro-F1 {m['macro_f1']:.3f}", flush=True)
                save_json("learning_curve.json", curve)
                del model


if __name__ == "__main__":
    main()
