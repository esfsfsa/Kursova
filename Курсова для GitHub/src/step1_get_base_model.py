"""Крок 1. Завантажує попередньо навчений трансформер.

Це XLM-RoBERTa для української (ukr-models/xlm-roberta-base-uk). Беремо її з
офіційного релізу spaCy (uk_core_news_trf 3.5.0): версія зафіксована, тому
експеримент можна повторити. Розмір завантаження близько 414 МБ.
"""
import io
import shutil
import sys
import urllib.request
import zipfile

from common import BASE_MODEL, MODELS

import msgpack
import torch
from transformers import AutoConfig, AutoModel

URL = ("https://github.com/explosion/spacy-models/releases/download/"
       "uk_core_news_trf-3.5.0/uk_core_news_trf-3.5.0-py3-none-any.whl")
INNER = "uk_core_news_trf/uk_core_news_trf-3.5.0/transformer/model"
TOKENIZER_FILES = ("sentencepiece.bpe.model", "tokenizer.json",
                   "tokenizer_config.json", "special_tokens_map.json")


def main():
    if (BASE_MODEL / "config.json").exists():
        print("Базова модель уже є:", BASE_MODEL)
        return
    wheel = MODELS / "uk_core_news_trf.whl"
    if not wheel.exists():
        print("Завантажую базову модель (~414 МБ)...")
        tmp = wheel.with_suffix(".part")
        with urllib.request.urlopen(URL) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst)
        tmp.rename(wheel)

    # Усередині файлу лежать конфігурація, ваги та токенізатор у форматі msgpack
    raw = zipfile.ZipFile(wheel).read(INNER)
    packed = msgpack.unpackb(raw, strict_map_key=False)["shims"][1][0]
    parts = msgpack.unpackb(packed, strict_map_key=False)

    keep = ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
            "intermediate_size", "max_position_embeddings", "type_vocab_size",
            "layer_norm_eps", "pad_token_id", "bos_token_id", "eos_token_id",
            "hidden_act", "hidden_dropout_prob", "attention_probs_dropout_prob")
    config = AutoConfig.for_model("xlm-roberta", **{k: parts["config"][k] for k in keep})
    state = torch.load(io.BytesIO(parts["state"]), weights_only=True, map_location="cpu")
    state.pop("embeddings.position_ids", None)
    model = AutoModel.from_config(config)
    model.load_state_dict(state, strict=True)   # strict: жодна вага не загубилась

    BASE_MODEL.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        (BASE_MODEL / name).write_bytes(parts["tokenizer"][name])
    model.save_pretrained(BASE_MODEL)
    print("Готово:", BASE_MODEL)


if __name__ == "__main__":
    try:
        main()
    except OSError as err:
        sys.exit(f"Не вдалося завантажити модель, перевірте інтернет: {err}")
