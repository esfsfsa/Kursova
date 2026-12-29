"""Крок 3. Базова лінія: мовна модель без навчання, лише промпт.

Два варіанти промпта, зафіксовані до запуску:
  zero_shot  тільки список намірів з описами (основна базова лінія)
  few_shot   те саме + 2 приклади на намір з data/train.csv (посилена)

    python src/step3_prompt_baseline.py
    python src/step3_prompt_baseline.py --model C:\\шлях\\до\\model.gguf
    python src/step3_prompt_baseline.py --limit 5     швидка перевірка
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

from common import INTENTS, LABELS, MODELS, RESULTS, SEED, load_split, metrics, save_json

HF_REPO = "bartowski/microsoft_Phi-4-mini-instruct-GGUF"
HF_FILE = "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"


def find_model():
    """Шукає вже завантажену Phi-4-mini, щоб не качати 2,5 ГБ удруге."""
    home = Path.home()
    places = [MODELS, home / "ml-course", home / ".cache" / "huggingface",
              Path(os.environ.get("HF_HOME", home / ".cache" / "huggingface"))]
    for place in places:
        if place.exists():
            found = [p for p in place.rglob("*.gguf") if re.search(r"phi-?4-?mini", p.name, re.I)]
            if found:
                return str(sorted(found)[0])
    print("Модель не знайдено, завантажую (~2,5 ГБ)...")
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_REPO, HF_FILE, local_dir=MODELS)


def build_system_prompt(examples=None):
    lines = ["Ти класифікатор звернень клієнтів банку. Визнач намір повідомлення.",
             "Дозволені наміри:"]
    lines += [f"- {name}: {info['description']}" for name, info in INTENTS.items()]
    if examples is not None:
        lines.append("Приклади:")
        lines += [f"Повідомлення: {r.text}\nНамір: {r.intent}" for r in examples.itertuples()]
    lines.append("Відповідай лише однією назвою наміру зі списку, без пояснень.")
    return "\n".join(lines)


def parse(answer):
    """Знаходить назву наміру у відповіді. None означає, що формат порушено."""
    text = answer.lower().replace("-", "_").replace("\\_", "_")
    hits = [(text.find(name), name) for name in LABELS if name in text]
    return min(hits)[1] if hits else None


class PromptClassifier:
    def __init__(self, model_path, gpu_layers=0):
        from llama_cpp import Llama
        self.llm = Llama(model_path=model_path, n_ctx=4096, n_gpu_layers=gpu_layers,
                         seed=SEED, verbose=False)

    def classify(self, system_prompt, message):
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user", "content": f"Повідомлення: {message}\nНамір:"}],
            temperature=0.0, max_tokens=24)
        answer = out["choices"][0]["message"]["content"] or ""
        return parse(answer), answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--limit", type=int, help="лише перші N звернень (результат не зберігається)")
    ap.add_argument("--gpu-layers", type=int, default=0)
    args = ap.parse_args()

    model_path = args.model or find_model()
    if not Path(model_path).exists():
        raise SystemExit(f"Немає файлу моделі: {model_path}")
    print("Модель:", Path(model_path).name, flush=True)
    clf = PromptClassifier(model_path, args.gpu_layers)

    train_df, test_df = load_split("train"), load_split("test")
    if args.limit:
        test_df = test_df.sample(min(args.limit, len(test_df)), random_state=SEED)
    examples = train_df.groupby("intent", group_keys=False).sample(n=2, random_state=SEED)
    prompts = {"zero_shot": build_system_prompt(), "few_shot": build_system_prompt(examples)}

    results = {"model": Path(model_path).name, "variants": {}}
    for variant, prompt in prompts.items():
        # Проміжний файл: якщо запуск перервати, він продовжиться з того ж місця
        partial = RESULTS / f"_partial_{variant}.json"
        key = [Path(model_path).name, prompt]
        done = []
        if partial.exists() and not args.limit:
            saved = json.loads(partial.read_text(encoding="utf-8"))
            done = saved["done"] if saved["key"] == key else []
        clf.classify(prompt, "тест")  # прогрів: промпт обробляється один раз і кешується
        for n, text in enumerate(list(test_df["text"])[len(done):], start=len(done) + 1):
            start = time.perf_counter()
            pred, raw = clf.classify(prompt, text)
            done.append({"pred": pred, "raw": raw, "ms": (time.perf_counter() - start) * 1000})
            if args.limit:
                print(f"  {text} -> {raw!r}", flush=True)
            elif n % 10 == 0 or n == len(test_df):
                partial.write_text(json.dumps({"key": key, "done": done}, ensure_ascii=False), encoding="utf-8")
                print(f"{variant}: {n}/{len(test_df)}", flush=True)
        # Відповідь поза списком намірів рахується як помилка
        pred = [d["pred"] or "invalid" for d in done]
        m = metrics(test_df["intent"], pred)
        results["variants"][variant] = {
            **m, "pred": pred, "raw": [d["raw"] for d in done],
            "invalid": sum(d["pred"] is None for d in done),
            "latency_ms": sum(d["ms"] for d in done) / len(done), "prompt": prompt}
        print(f"{variant}: точність {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f}", flush=True)
    if not args.limit:
        save_json("prompt.json", results)


if __name__ == "__main__":
    main()
