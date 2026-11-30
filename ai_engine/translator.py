"""Движок перевода: одна модель NLLB-200 (+ LoRA-адаптер совместного обучения)
на все шесть направлений RU / KK / EN.

Этот же класс используется приложением и скриптами оценки качества — метрики
в отчётах измеряют ровно то, что видит пользователь.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from . import langid
from .langs import LANGS, nllb_code
from .nllb import DEFAULT_MODEL, NllbCodec, count_parameters, limit_memory, load_adapter, load_nllb, pick_device
from .segment import Segment, split_long, split_text
from .terms import Applied, Protected, Terms
from .textnorm import has_leading_dash, has_letters, is_all_caps, normalize, restore_typography

log = logging.getLogger("trilingua")

BASE = "base"    # исходные веса NLLB-200
JOINT = "joint"  # те же веса + LoRA-адаптер совместного обучения


@dataclass
class TranslatedSegment:
    source: str
    target: str
    tail: str = ""


@dataclass
class Translation:
    text: str
    source_lang: str
    target_lang: str
    variant: str
    segments: list[TranslatedSegment] = field(default_factory=list)
    source_tokens: int = 0
    target_tokens: int = 0
    seconds: float = 0.0
    detected: langid.Detection | None = None
    terms: list[Applied] = field(default_factory=list)       # защищённые названия и имена
    name_hints: list[str] = field(default_factory=list)      # слова, которые, возможно, являются именами


class Translator:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        adapter: str | Path | None = None,
        *,
        device: str = "auto",
        max_memory_gb: float | None = None,
        num_beams: int = 4,
        max_source_tokens: int = 200,
        max_batch_tokens: int | None = None,
        half_precision: bool | None = None,
        terms: Terms | bool = True,
        merge_adapter: bool = False,
    ) -> None:
        self.device = pick_device(device)
        limit_memory(self.device, max_memory_gb)
        self.model_name = str(model)
        self.adapter_path = str(adapter) if adapter else None
        self.num_beams = num_beams
        self.max_source_tokens = max_source_tokens
        # Словарь названий и имён: True — встроенный, False — без защиты (так измеряется сама модель).
        self.terms: Terms | None = Terms() if terms is True else (terms or None)
        # Половинная точность на GPU: вдвое меньше памяти, переводы практически те же
        # (на FLORES совпадают 284 из 288, chrF++ отличается менее чем на 0,1).
        if half_precision is None:
            half_precision = self.device.type in ("cuda", "mps")
        self.half_precision = bool(half_precision) and self.device.type in ("cuda", "mps")
        self.max_batch_tokens = max_batch_tokens or (2000 if self.half_precision else 1200)
        self._lock = threading.Lock()

        started = time.time()
        dtype = torch.float16 if self.half_precision else None
        model_obj, self.codec = load_nllb(self.model_name, dtype=dtype)
        _, self.base_parameters = count_parameters(model_obj)
        self.adapter_parameters = 0
        self.merged = False
        if self.adapter_path:
            model_obj = load_adapter(model_obj, self.adapter_path)
            self.adapter_parameters = sum(p.numel() for n, p in model_obj.named_parameters() if "lora_" in n)
            if merge_adapter:
                # Адаптер вливается в веса: перевод быстрее (нет 144 дополнительных операций на шаг),
                # но вариант «без дообучения» для сравнения становится недоступен.
                model_obj = model_obj.merge_and_unload()
                self.merged = True
        self.model = model_obj.to(self.device).eval()
        self.load_seconds = time.time() - started
        log.info(
            "Модель %s загружена за %.1f с на %s (адаптер: %s, словарь: %d)",
            self.model_name, self.load_seconds, self.device, self.adapter_path or "нет", self.codec.vocab_size,
        )

    # ------------------------------------------------------------------ сведения

    @property
    def variants(self) -> list[str]:
        if not self.adapter_path:
            return [BASE]
        return [JOINT] if self.merged else [JOINT, BASE]

    @property
    def default_variant(self) -> str:
        return JOINT if self.adapter_path else BASE

    def info(self) -> dict:
        return {
            "model": self.model_name,
            "adapter": self.adapter_path,
            "device": str(self.device),
            "half_precision": self.half_precision,
            "vocab_size": self.codec.vocab_size,
            "compact_vocab": self.codec.trim is not None,
            "base_parameters": self.base_parameters,
            "adapter_parameters": self.adapter_parameters,
            "variants": self.variants,
            "default_variant": self.default_variant,
            "num_beams": self.num_beams,
            "glossary_terms": len(self.terms.terms) if self.terms else 0,
            "protected_names": len(self.terms.names) if self.terms else 0,
            "languages": list(LANGS),
            "load_seconds": round(self.load_seconds, 2),
        }

    # ------------------------------------------------------------------ перевод предложений

    def _release_memory(self) -> None:
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _too_long(self, text: str) -> bool:
        return len(self.codec.tokenize([text])[0]) > self.max_source_tokens

    def _prepare(self, text: str, lang: str | None):
        """Нормализует текст и режет на предложения, помещающиеся в модель."""
        prefix, segments = split_text(normalize(text, keep_newlines=True, lang=lang))
        out: list[Segment] = []
        for seg in segments:
            if self._too_long(seg.text):
                parts = split_long(seg.text, self._too_long)
                out.extend(Segment(part, " ") for part in parts[:-1])
                out.append(Segment(parts[-1], seg.tail))
            else:
                out.append(seg)
        return prefix, out

    @torch.inference_mode()
    def _generate(self, token_lists: list[list[int]], src: str, tgt: str, variant: str, beams: int) -> list[list[int]]:
        inputs = self.codec.encoder_inputs(token_lists, src, self.device)
        longest = inputs["input_ids"].shape[1]
        kwargs = dict(
            **inputs,
            forced_bos_token_id=self.codec.lang_id[tgt],
            num_beams=beams,
            # Перевод редко длиннее источника более чем вдвое; предел нужен только от зацикливания.
            max_new_tokens=min(400, int(longest * 2.0) + 12),
            do_sample=False,
        )
        if variant == BASE and self.adapter_path:
            with self.model.disable_adapter():
                output = self.model.generate(**kwargs)
        else:
            output = self.model.generate(**kwargs)
        return output.tolist()

    def translate_sentences(
        self, sentences: list[str], src: str, tgt: str, *, variant: str | None = None, beams: int | None = None,
        on_progress=None, leading_dash: bool = False, names: set[str] | list[str] | None = None,
        details: dict | None = None,
    ) -> tuple[list[str], int, int]:
        """Переводит список предложений. Возвращает (переводы, токенов на входе, токенов на выходе).

        names — слова, которые пользователь подтвердил как имена; в details (если передан словарь)
        записывается, какие названия и имена были защищены ("terms") и какие слова в начале
        предложения, возможно, являются именами ("hints").
        """
        nllb_code(src), nllb_code(tgt)
        variant = variant or self.default_variant
        if variant not in self.variants:
            raise ValueError(f"Вариант модели {variant!r} недоступен. Доступны: {self.variants}")
        beams = beams or self.num_beams
        results: list[str | None] = [None] * len(sentences)

        texts = [normalize(s, lang=src) for s in sentences]
        # Текст ЗАГЛАВНЫМИ буквами сабворд-токенизатор дробит почти до символов, и перевод получается
        # случайным. Такое предложение переводится в обычном регистре, а результат поднимается обратно.
        shouting = {i for i, text in enumerate(texts) if is_all_caps(text)}
        for i in shouting:
            texts[i] = texts[i].capitalize()
        # Строки без букв (числа, знаки, пустые) модель «переводит» выдумками — их оставляем как есть.
        todo = [i for i, text in enumerate(texts) if has_letters(text)]
        translatable = set(todo)
        for i in range(len(texts)):
            if i not in translatable:
                results[i] = sentences[i].strip()

        # Названия, имена и реалии, которые модель иначе «перевела» бы (см. ai_engine/terms.py).
        protections: dict[int, Protected] = {}
        hints: list[str] = []
        if self.terms is not None:
            plain = [i for i in todo if i not in shouting]
            confirmed = set(names or ())
            if src == "kk":
                confirmed |= self.terms.confirmed_names([texts[i] for i in plain])
            for i in plain:
                protected = self.terms.protect(texts[i], src, tgt, confirmed=confirmed)
                hints.extend(hint for hint in protected.hints if hint not in hints)
                if protected.applied:
                    protections[i] = protected

        counts = {"source": 0, "target": 0, "done": 0}

        def run(indices: list[int]) -> list[int]:
            """Переводит предложения с данными номерами; возвращает номера, где защита не сработала."""
            inputs = [protections[i].text if i in protections else texts[i] for i in indices]
            pending = sorted(
                ((i, tokens[: self.max_source_tokens]) for i, tokens in zip(indices, self.codec.tokenize(inputs, src))),
                key=lambda item: len(item[1]),
            )
            counts["source"] += sum(len(tokens) for _, tokens in pending)
            batches: list[list[tuple[int, list[int]]]] = []
            current: list[tuple[int, list[int]]] = []
            for item in pending:
                width = len(item[1]) + 2
                if current and (width * (len(current) + 1) > self.max_batch_tokens or len(current) >= 32):
                    batches.append(current)
                    current = []
                current.append(item)
            if current:
                batches.append(current)

            failed: list[int] = []
            queue = batches[::-1]
            while queue:
                batch = queue.pop()
                try:
                    output = self._generate([tokens for _, tokens in batch], src, tgt, variant, beams)
                except RuntimeError as error:
                    # Лучевой поиск хранит кэш для каждой гипотезы; если батч не поместился в память,
                    # он делится пополам — длинный текст не должен ронять перевод.
                    if "out of memory" not in str(error).lower() or len(batch) < 2:
                        raise
                    self._release_memory()
                    half = len(batch) // 2
                    queue.extend([batch[half:], batch[:half]])
                    continue
                for (index, _), ids, text in zip(batch, output, self.codec.decode(output)):
                    text = restore_typography(text, tgt, leading_dash=leading_dash)
                    if index in protections:
                        restored = Terms.restore(text, protections[index])
                        if restored is None:
                            failed.append(index)
                            continue
                        text = restored
                    results[index] = text.upper() if index in shouting else text
                    counts["target"] += sum(1 for t in ids if t not in (self.codec.pad_id, self.codec.eos_id)) - 1
                counts["done"] += len(batch)
                if on_progress:
                    on_progress(min(counts["done"], len(todo)), len(todo))
            return failed

        with self._lock:
            failed = run(todo)
            if failed:
                # Метка или имя-носитель потерялись в переводе: эти предложения переводятся заново
                # без защиты, чтобы результат не оказался хуже, чем без словаря.
                for index in failed:
                    del protections[index]
                run(failed)

        if details is not None:
            applied: list[Applied] = []
            for index in sorted(protections):
                for item in protections[index].applied:
                    if not any(a.source == item.source and a.target == item.target for a in applied):
                        applied.append(item)
            details["terms"] = applied
            details["hints"] = hints
        return [r if r is not None else "" for r in results], counts["source"], max(0, counts["target"])

    # ------------------------------------------------------------------ перевод текста

    def detect(self, text: str) -> langid.Detection:
        return langid.detect(text)

    def segment(self, text: str, lang: str | None = None) -> tuple[str, list[Segment]]:
        """Нормализует текст и режет на предложения, помещающиеся в модель."""
        return self._prepare(text, lang)

    def translate(
        self, text: str, src: str, tgt: str, *, variant: str | None = None, beams: int | None = None, on_progress=None,
        names: set[str] | list[str] | None = None,
    ) -> Translation:
        """Переводит произвольный текст; src="auto" — определить язык автоматически."""
        started = time.time()
        detection = None
        if src == "auto":
            detection = self.detect(text)
            src = detection.lang if detection.lang != "und" else ("en" if tgt != "en" else "ru")
        nllb_code(src), nllb_code(tgt)
        variant = variant or self.default_variant

        prefix, segments = self.segment(text, src)
        if src == tgt:
            return Translation(
                text=text, source_lang=src, target_lang=tgt, variant=variant, detected=detection,
                segments=[TranslatedSegment(restore_typography(s.text, src), s.text, s.tail) for s in segments],
            )
        details: dict = {}
        translations, n_src, n_tgt = self.translate_sentences(
            [s.text for s in segments], src, tgt, variant=variant, beams=beams, on_progress=on_progress,
            leading_dash=has_leading_dash(text), names=names, details=details,
        )
        translated = [
            TranslatedSegment(restore_typography(s.text, src), t, s.tail) for s, t in zip(segments, translations)
        ]
        full = prefix + "".join(seg.target + seg.tail for seg in translated)
        return Translation(
            text=full.rstrip() if not text.endswith(("\n", " ")) else full,
            source_lang=src, target_lang=tgt, variant=variant, segments=translated,
            source_tokens=n_src, target_tokens=n_tgt, seconds=time.time() - started, detected=detection,
            terms=details.get("terms", []), name_hints=details.get("hints", []),
        )
