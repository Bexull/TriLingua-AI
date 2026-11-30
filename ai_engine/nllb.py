"""Низкоуровневая работа с NLLB-200: загрузка, токенизация, языковые токены.

Формат последовательностей NLLB:
    вход кодера:   [язык источника] токены </s>
    цель декодера: [язык перевода]  токены </s>
Язык перевода задаётся первым токеном декодера (target-language forcing), поэтому
одна сеть с общими весами обслуживает все шесть направлений, а примеры разных
направлений можно смешивать в одном батче.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from .langs import LANGS
from .textnorm import normalize
from .vocab import VocabTrim

DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"

# Матрицы проекций внимания, к которым подключаются LoRA-адаптеры.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]

log = logging.getLogger("trilingua")


def pick_device(prefer: str = "auto") -> torch.device:
    """cuda → mps (Apple Silicon) → cpu."""
    if prefer and prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def limit_memory(device: torch.device, max_gb: float | None) -> None:
    """Жёсткий потолок памяти GPU на Apple Silicon.

    У Mac память общая для CPU и GPU: без ограничения PyTorch при нехватке уходит
    в подкачку и подвешивает систему. С ограничением процесс получает обычную
    ошибку нехватки памяти.
    """
    if device.type == "mps" and max_gb:
        fraction = max(0.05, min(2.0, max_gb * 2**30 / torch.mps.recommended_max_memory()))
        torch.mps.set_per_process_memory_fraction(fraction)


def resolve_model_path(model_name: str, root: Path | None = None) -> str:
    """Локальная папка (в т.ч. относительно корня проекта) или имя модели на Hugging Face."""
    candidate = Path(model_name)
    if candidate.is_dir():
        return str(candidate)
    if root is not None and (root / model_name).is_dir():
        return str(root / model_name)
    return model_name


def load_tokenizer(model_name: str = DEFAULT_MODEL):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def load_base_model(model_name: str = DEFAULT_MODEL, *, dtype: torch.dtype | None = None):
    from transformers import AutoModelForSeq2SeqLM

    kwargs = {"dtype": dtype} if dtype is not None else {}
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **kwargs)
    except TypeError:  # transformers < 4.56 называет аргумент torch_dtype
        kwargs = {"torch_dtype": dtype} if dtype is not None else {}
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **kwargs)
    # В конфиге NLLB зашит max_length=200; длину ограничиваем сами через max_new_tokens.
    model.generation_config.max_length = None
    return model


def load_nllb(model_name: str = DEFAULT_MODEL, *, dtype: torch.dtype | None = None):
    """Возвращает (модель, кодек). Сокращённый словарь подхватывается автоматически,
    если в папке модели лежит vocab_trim.json."""
    tokenizer = load_tokenizer(model_name)
    trim = VocabTrim.load(model_name) if Path(model_name).is_dir() else None
    model = load_base_model(model_name, dtype=dtype)
    return model, NllbCodec(tokenizer, trim)


def attach_lora(model, *, r: int = 16, alpha: int = 32, dropout: float = 0.05, targets: list[str] | None = None):
    """Замораживает базовые веса и добавляет обучаемые LoRA-адаптеры."""
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        task_type="SEQ_2_SEQ_LM",
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=list(targets or LORA_TARGETS),
        bias="none",
    )
    return get_peft_model(model, config)


def load_adapter(model, adapter_dir: str | Path, *, trainable: bool = False):
    from peft import PeftModel

    return PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=trainable)


def count_parameters(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


class NllbCodec:
    """Токенизация без «глобального состояния» tokenizer.src_lang.

    Стандартный интерфейс transformers задаёт язык один раз на весь батч. Для
    совместного обучения нужны батчи, в которых перемешаны все шесть направлений,
    поэтому языковые токены добавляются вручную для каждого примера.

    Если задан сокращённый словарь (VocabTrim), все идентификаторы наружу и
    внутрь модели идут уже в сокращённой нумерации.
    """

    def __init__(self, tokenizer, trim: VocabTrim | None = None) -> None:
        self.tok = tokenizer
        self.trim = trim.bind(tokenizer) if trim is not None else None
        remap = self.trim.new_id if self.trim is not None else (lambda i: i)
        self.pad_id: int = remap(tokenizer.pad_token_id)
        self.eos_id: int = remap(tokenizer.eos_token_id)
        self.unk_id: int = remap(tokenizer.unk_token_id)
        self.vocab_size: int = len(self.trim) if self.trim is not None else len(tokenizer)
        self.lang_id: dict[str, int] = {}
        for code, lang in LANGS.items():
            token_id = tokenizer.convert_tokens_to_ids(lang.nllb)
            if token_id is None or token_id == tokenizer.unk_token_id:
                raise ValueError(f"В токенизаторе нет языкового токена {lang.nllb}: модель не поддерживает {code}")
            self.lang_id[code] = remap(token_id)
        self.id_lang = {v: k for k, v in self.lang_id.items()}

    def tokenize(self, texts: list[str], lang: str | list[str] | None = None) -> list[list[int]]:
        """Сабворд-токены без служебных.

        Текст перед токенизацией нормализуется (пунктуация, невидимые символы, двойники):
        одна и та же обработка гарантирована при обучении, оценке и переводе.
        """
        if not texts:
            return []
        langs = lang if isinstance(lang, list) else [lang] * len(texts)
        texts = [normalize(text, lang=code) for text, code in zip(texts, langs)]
        ids = self.tok(texts, add_special_tokens=False)["input_ids"]
        if self.trim is not None:
            encode = self.trim.encode
            return [encode(seq) for seq in ids]
        return ids

    def wrap(self, ids: list[int], lang: str) -> list[int]:
        return [self.lang_id[lang], *ids, self.eos_id]

    def pad(self, seqs: list[list[int]], value: int, device: torch.device | None = None) -> torch.Tensor:
        width = max(len(s) for s in seqs)
        out = torch.full((len(seqs), width), value, dtype=torch.long)
        for i, seq in enumerate(seqs):
            out[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        return out.to(device) if device is not None else out

    def encoder_inputs(
        self, token_lists: list[list[int]], lang: str | list[str], device: torch.device | None = None
    ) -> dict[str, torch.Tensor]:
        langs = [lang] * len(token_lists) if isinstance(lang, str) else lang
        seqs = [self.wrap(ids, code) for ids, code in zip(token_lists, langs)]
        input_ids = self.pad(seqs, self.pad_id, device)
        return {"input_ids": input_ids, "attention_mask": (input_ids != self.pad_id).long()}

    def labels(self, token_lists: list[list[int]], lang: str | list[str], device: torch.device | None = None):
        langs = [lang] * len(token_lists) if isinstance(lang, str) else lang
        seqs = [self.wrap(ids, code) for ids, code in zip(token_lists, langs)]
        return self.pad(seqs, -100, device)

    def decoder_inputs(self, labels: torch.Tensor) -> torch.Tensor:
        """Сдвиг вправо: декодер стартует с </s>, затем видит [язык перевода] и токены."""
        shifted = labels.new_full(labels.shape, self.pad_id)
        shifted[:, 0] = self.eos_id
        shifted[:, 1:] = labels[:, :-1]
        shifted[shifted == -100] = self.pad_id
        return shifted

    def decode(self, sequences) -> list[str]:
        if isinstance(sequences, torch.Tensor):
            sequences = sequences.tolist()
        if self.trim is not None:
            sequences = [self.trim.decode(seq) for seq in sequences]
        return [t.strip() for t in self.tok.batch_decode(sequences, skip_special_tokens=True)]
