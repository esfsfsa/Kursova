"""Крок 4. Чесне порівняння: таблиця, довірчий інтервал, помилки, графіки."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.metrics import confusion_matrix, f1_score

from common import INTENTS, LABELS, RESULTS, SEED, load_json, load_split, metrics, save_json

BLUE, ORANGE, GRAY = "#1F5FA8", "#D9772B", "#8A8F98"
_installed = {f.name for f in font_manager.fontManager.ttflist}
_font = next(f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in _installed)
plt.rcParams.update({"font.family": _font,
                     "font.size": 13, "axes.spines.top": False, "axes.spines.right": False})


def bootstrap_diff(y, a, b, n=2000):
    """95% інтервал різниці macro-F1 (a - b): тест багато разів перевибираємо з поверненням."""
    rng = np.random.default_rng(SEED)
    y, a, b = map(np.array, (y, a, b))
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs.append(metrics(y[i], a[i])["macro_f1"] - metrics(y[i], b[i])["macro_f1"])
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def pairs(y, pred, top=5):
    """Які наміри плутаються найчастіше."""
    c = pd.Series([(t, p) for t, p in zip(y, pred) if t != p]).value_counts().head(top)
    return [{"true": t, "pred": p, "count": int(n)} for (t, p), n in c.items()]


def plot_confusion(y, pred, name):
    cm = confusion_matrix(y, pred, labels=LABELS)
    names = [INTENTS[x]["name"] for x in LABELS]
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=11)
    ax.set_yticks(range(len(names)), names, fontsize=11)
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Передбачений намір")
    ax.set_ylabel("Правильний намір")
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=200)
    plt.close(fig)


def main():
    test = load_split("test")
    y = list(test["intent"])
    simple, ft, prompt = (load_json(f) for f in ("simple_models.json", "finetuned.json", "prompt.json"))
    if not ft or not simple:
        raise SystemExit("Немає результатів навчання. Запустіть python src/step2_train.py")
    main_run = next(r for r in ft["runs"] if r["seed"] == SEED)

    rows = [["Найчастіший клас", simple["majority"]["accuracy"], simple["majority"]["macro_f1"], None],
            ["TF-IDF + логістична регресія", simple["tfidf"]["accuracy"], simple["tfidf"]["macro_f1"], None]]
    if prompt:
        for key, name in (("zero_shot", "Промпт без прикладів"), ("few_shot", "Промпт із прикладами")):
            v = prompt["variants"][key]
            rows.append([name, v["accuracy"], v["macro_f1"], v["latency_ms"]])
    rows.append(["Донавчений трансформер", ft["mean_accuracy"], ft["mean_macro_f1"], main_run["latency_ms"]])
    table = pd.DataFrame(rows, columns=["Підхід", "Точність", "Macro-F1", "Час, мс"])
    table.to_csv(RESULTS / "comparison.csv", index=False, encoding="utf-8-sig", float_format="%.3f")
    print(table.round(3).to_string(index=False))

    per_class = f1_score(y, main_run["pred"], labels=LABELS, average=None, zero_division=0)
    # Поріг упевненості бота: скільки звернень він візьме і скільки чужих відсіє
    from chatbot import THRESHOLD
    conf, right = np.array(main_run["confidence"]), np.array(main_run["pred"]) == np.array(y)
    taken = conf >= THRESHOLD
    bot = {"threshold": THRESHOLD, "answered": float(taken.mean()),
           "accuracy_answered": float(right[taken].mean()),
           "oos_rejected": float((np.array(main_run["oos_confidence"]) < THRESHOLD).mean())}

    out = {"bot": bot, "finetuned_pairs": pairs(y, main_run["pred"]),
           "finetuned_errors": [{"text": t, "true": a, "pred": p, "confidence": c} for t, a, p, c in
                                zip(test["text"], y, main_run["pred"], main_run["confidence"]) if a != p],
           "per_class_f1": dict(zip(LABELS, map(float, per_class))),
           "ci_vs_tfidf": bootstrap_diff(y, main_run["pred"], simple["tfidf"]["pred"])}
    if prompt:
        out["prompt"] = {}
        for key, v in prompt["variants"].items():
            both = list(zip(test["text"], y, main_run["pred"], v["pred"]))
            out["prompt"][key] = {
                "diff_vs_seeds": [r["macro_f1"] - v["macro_f1"] for r in ft["runs"]],
                "ci": bootstrap_diff(y, main_run["pred"], v["pred"]), "pairs": pairs(y, v["pred"]),
                "only_finetuned_right": [dict(text=t, true=a, finetuned=f, prompt=p) for t, a, f, p in both if f == a != p],
                "only_prompt_right": [dict(text=t, true=a, finetuned=f, prompt=p) for t, a, f, p in both if p == a != f]}
        plot_confusion(y, prompt["variants"]["zero_shot"]["pred"], "confusion_prompt.png")
    save_json("analysis.json", out)
    plot_confusion(y, main_run["pred"], "confusion_finetuned.png")

    # Графік порівняння
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = [GRAY, GRAY] + ([ORANGE, ORANGE] if prompt else []) + [BLUE]
    ax.barh(table["Підхід"], table["Macro-F1"], color=colors, height=0.6)
    for i, v in enumerate(table["Macro-F1"]):
        ax.text(v + 0.01, i, f"{v:.3f}".replace(".", ","), va="center")
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Macro-F1 на тестовій вибірці")
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=200)
    plt.close(fig)

    # Крива навчання
    curve = load_json("learning_curve.json")
    if curve:
        c = pd.DataFrame(curve)
        full = len(load_split("train")) // len(LABELS)
        c = pd.concat([c, pd.DataFrame([{"k": full, "seed": r["seed"], "macro_f1": r["macro_f1"],
                                         "tfidf_macro_f1": simple["tfidf"]["macro_f1"]} for r in ft["runs"]])])
        g = c.groupby("k")
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.errorbar(g.size().index, g["macro_f1"].mean(), yerr=g["macro_f1"].std(), color=BLUE,
                    marker="o", capsize=4, label="Донавчений трансформер")
        ax.plot(g.size().index, g["tfidf_macro_f1"].mean(), color=GRAY, marker="s", label="TF-IDF + логістична регресія")
        if prompt:
            ax.axhline(prompt["variants"]["zero_shot"]["macro_f1"], color=ORANGE, ls="--", label="Промпт без прикладів")
        ax.set_xticks(list(g.size().index))
        ax.set_ylim(0, 1)
        ax.set_xlabel("Навчальних прикладів на один намір")
        ax.set_ylabel("Macro-F1")
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(RESULTS / "learning_curve.png", dpi=200)
        plt.close(fig)
    if not prompt:
        print("\nРезультатів промптів ще немає. Запустіть python src/step3_prompt_baseline.py")


if __name__ == "__main__":
    main()
