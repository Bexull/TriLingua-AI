"""Сокращение общего словаря NLLB-200 под языковую триаду RU / KK / EN.

Зачем. NLLB-200 хранит единый словарь из 256 204 сабворд-токенов на 200 языков.
Матрица эмбеддингов (она же выходной слой, веса связаны) занимает 262 млн из
615 млн параметров, а вычисление softmax по 256 тыс. позиций стоит дороже, чем
все 12 слоёв декодера вместе:

    выходной слой:  d · |V| = 1024 · 256 204 ≈ 262 млн умножений на токен
    слой декодера:  ≈ 17 млн умножений на токен, 12 слоёв ≈ 200 млн

Русскому, казахскому и английскому нужна лишь малая часть этого словаря.

Как. Оставляются служебные токены, языковые токены трёх языков и все сабворды,
которые встречаются в корпусе. Сегментация текста при этом не меняется:
токенизатор остаётся исходным, меняется только нумерация (старый id → новый id),
а из матриц эмбеддингов и выходного слоя вырезаются соответствующие строки.

Проблема OOV. Если токенизатор выдал редкий токен, которого нет в сокращённом
словаре, он не превращается в <unk>, а раскладывается на более короткие
сохранённые сабворды (жадно, по самому длинному совпадению). Все одиночные
символы трёх алфавитов сохраняются принудительно, поэтому любое слово на
кириллице или латинице остаётся представимым.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

FILE_NAME = "vocab_trim.json"

# Символы, которые должны оставаться в словаре всегда (как отдельные сабворды и
# как начало слова), чтобы разложение редких токенов никогда не заканчивалось <unk>.
ALPHABET = (
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
    "әғқңөұүһі"
    "abcdefghijklmnopqrstuvwxyz"
)
ALWAYS_KEEP_CHARS = ALPHABET + ALPHABET.upper() + "0123456789" + ".,!?;:-–—()[]{}\"'«»“”‘’…/\\%№$€₸+=*&@#<>|~^_°"


class VocabTrim:
    """Отображение между полным словарём NLLB и сокращённым."""

    def __init__(self, keep: list[int], full_size: int, meta: dict | None = None) -> None:
        self.keep = list(keep)
        self.full_size = int(full_size)
        self.meta = meta or {}
        self._old2new = {old: new for new, old in enumerate(self.keep)}
        self._fallback: dict[int, list[int]] = {}
        self._pieces: dict[str, int] | None = None
        self._tokenizer = None

    def __len__(self) -> int:
        return len(self.keep)

    # ---- построение

    @classmethod
    def build(cls, tokenizer, counts, *, min_count: int = 1, lang_tokens: list[str], meta: dict | None = None):
        """counts — массив частот токенов (по полному словарю), собранный по корпусу."""
        full_size = len(tokenizer)
        keep: set[int] = {i for i in range(full_size) if i < len(counts) and counts[i] >= min_count}
        keep.update(
            {tokenizer.bos_token_id, tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.unk_token_id}
        )
        for token in lang_tokens:
            keep.add(tokenizer.convert_tokens_to_ids(token))
        unk = tokenizer.unk_token_id
        forced = 0
        for ch in ALWAYS_KEEP_CHARS:
            for piece in (ch, "▁" + ch):
                token_id = tokenizer.convert_tokens_to_ids(piece)
                if token_id is not None and token_id != unk and token_id not in keep:
                    keep.add(token_id)
                    forced += 1
        word_start = tokenizer.convert_tokens_to_ids("▁")
        if word_start is not None and word_start != unk:
            keep.add(word_start)
        info = dict(meta or {})
        info.update({"min_count": min_count, "forced_alphabet_tokens": forced})
        return cls(sorted(keep), full_size, info)

    # ---- сохранение

    def save(self, directory: str | Path) -> Path:
        path = Path(directory) / FILE_NAME
        payload = {"full_size": self.full_size, "size": len(self.keep), "meta": self.meta, "keep": self.keep}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: str | Path) -> "VocabTrim | None":
        path = Path(directory) / FILE_NAME
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(payload["keep"], payload["full_size"], payload.get("meta"))

    # ---- перевод идентификаторов

    def bind(self, tokenizer) -> "VocabTrim":
        """Привязка к токенизатору: нужна для разложения отсутствующих токенов."""
        self._tokenizer = tokenizer
        self._pieces = None
        self._fallback.clear()
        return self

    def new_id(self, old_id: int) -> int:
        return self._old2new[old_id]

    def _decompose(self, old_id: int) -> list[int]:
        unk = [self._old2new[self._tokenizer.unk_token_id]]
        if self._pieces is None:
            tokens = self._tokenizer.convert_ids_to_tokens(self.keep)
            self._pieces = {token: new for new, token in enumerate(tokens)}
        text = self._tokenizer.convert_ids_to_tokens(old_id)
        if not isinstance(text, str) or not text:
            return unk
        out: list[int] = []
        start = 0
        while start < len(text):
            for end in range(len(text), start, -1):
                piece = self._pieces.get(text[start:end])
                if piece is not None:
                    out.append(piece)
                    start = end
                    break
            else:
                # Символ, которого нет среди сохранённых сабвордов (редкая буква с диакритикой,
                # иероглиф): <unk> заменяет только его, остальная часть слова сохраняется.
                if not out or out[-1] != unk[0]:
                    out.append(unk[0])
                start += 1
        return out

    def encode(self, old_ids: list[int]) -> list[int]:
        """Полный словарь → сокращённый (отсутствующие токены раскладываются на части)."""
        mapping = self._old2new
        out: list[int] = []
        for old in old_ids:
            new = mapping.get(old)
            if new is not None:
                out.append(new)
                continue
            parts = self._fallback.get(old)
            if parts is None:
                if self._tokenizer is None:
                    raise RuntimeError("VocabTrim не привязан к токенизатору: вызовите bind(tokenizer)")
                parts = self._fallback[old] = self._decompose(old)
            out.extend(parts)
        return out

    def is_kept(self, old_id: int) -> bool:
        return old_id in self._old2new

    def decode(self, new_ids) -> list[int]:
        """Сокращённый словарь → полный (для детокенизации исходным токенизатором)."""
        keep = self.keep
        return [keep[int(i)] for i in new_ids]

    # ---- сокращение модели

    def apply_to_model(self, model) -> None:
        """Вырезает из эмбеддингов и выходного слоя строки сохранённых токенов."""
        embedding = model.get_input_embeddings()
        if embedding.weight.shape[0] == len(self.keep):
            return  # модель уже сокращена
        index = torch.tensor(self.keep, dtype=torch.long, device=embedding.weight.device)
        weight = torch.nn.Parameter(
            embedding.weight.data.index_select(0, index).clone(), requires_grad=embedding.weight.requires_grad
        )
        inner = getattr(model, "model", model)
        modules = [embedding, getattr(inner, "shared", None)]
        for part in ("encoder", "decoder"):
            block = getattr(inner, part, None)
            modules.append(getattr(block, "embed_tokens", None))
        for module in {id(m): m for m in modules if m is not None}.values():
            module.weight = weight
            module.num_embeddings = len(self.keep)
        head = model.get_output_embeddings()
        head.weight = weight  # веса входных эмбеддингов и выходного слоя связаны
        head.out_features = len(self.keep)
        model.config.vocab_size = len(self.keep)
