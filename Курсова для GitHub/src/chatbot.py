"""Чат-бот банку. Визначає намір повідомлення і дає підготовлену відповідь.

    python src/chatbot.py                 донавчений класифікатор
    python src/chatbot.py --mode prompt   мовна модель з промптом
"""
import argparse

from common import FINETUNED, INTENTS

THRESHOLD = 0.8  # нижче цієї впевненості бот перепитує, а не вгадує
FALLBACK = "Не впевнений, що правильно зрозумів. Перефразуйте, будь ласка, або напишіть «оператор»."


def make_classifier(mode):
    """Повертає функцію: текст -> (намір або None, впевненість або None)."""
    if mode == "prompt":
        from step3_prompt_baseline import PromptClassifier, build_system_prompt, find_model
        clf, prompt = PromptClassifier(find_model()), build_system_prompt()
        return lambda text: (clf.classify(prompt, text)[0], None)
    if not (FINETUNED / "config.json").exists():
        raise SystemExit("Немає навченої моделі. Спершу запустіть: python src/step2_train.py")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from classifier import DEVICE, predict
    tok = AutoTokenizer.from_pretrained(FINETUNED)
    model = AutoModelForSequenceClassification.from_pretrained(FINETUNED).to(DEVICE)

    def classify(text):
        intents, conf = predict(tok, model, [text])
        return intents[0], float(conf[0])
    return classify


def reply(classify, text):
    text = text.strip()[:500]
    if not any(ch.isalpha() for ch in text):
        return "Напишіть, будь ласка, запитання словами."
    if "оператор" in text.lower():
        return "З'єдную з оператором."
    intent, conf = classify(text)
    if intent is None or (conf is not None and conf < THRESHOLD):
        return FALLBACK
    note = f"  [намір: {INTENTS[intent]['name']}" + (f", впевненість {conf:.2f}]" if conf is not None else "]")
    return INTENTS[intent]["answer"] + "\n" + note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("finetuned", "prompt"), default="finetuned")
    classify = make_classifier(ap.parse_args().mode)
    print("Вітаю! Я бот підтримки банку. Щоб завершити, напишіть «вихід».")
    while True:
        try:
            text = input("Ви: ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip().lower() in ("вихід", "exit"):
            break
        print("Бот:", reply(classify, text))
    print("Гарного дня!")


if __name__ == "__main__":
    main()
