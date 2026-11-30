"""Совместное дообучение NLLB-200 на шести направлениях RU / KK / EN (LoRA).

Одна модель с общими весами обучается сразу на всех направлениях. Базовые веса
NLLB-200 заморожены, обучаются только LoRA-адаптеры в проекциях внимания
(0,76 % параметров). Примеры разных направлений смешиваются в одном батче;
доля каждого направления задаётся динамическим температурным сэмплированием
(см. research/sampling.py).

Запуск из корня проекта:
    python -m research.train_joint --config research/configs/train_local.yaml
    python -m research.train_joint --config ... --resume          # продолжить после остановки
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.langs import DIRECTIONS  # noqa: E402
from ai_engine.textnorm import restore_typography  # noqa: E402
from ai_engine.nllb import (  # noqa: E402
    LORA_TARGETS,
    NllbCodec,
    attach_lora,
    count_parameters,
    limit_memory,
    load_adapter,
    load_nllb,
    pick_device,
    resolve_model_path,
)
from research.data import Pairs, describe, load_flores, load_pairs  # noqa: E402
from research.sampling import DirectionSampler  # noqa: E402

DEFAULTS: dict = {
    "run_name": "joint-lora",
    # Компактная модель с сокращённым словарём (python -m research.build_compact_model).
    # Можно указать и исходную facebook/nllb-200-distilled-600M, но её выходной слой
    # на 256 тыс. токенов требует в ~5 раз больше памяти на батч.
    "model": "artifacts/models/nllb-ru-kk-en",
    "seed": 42,
    "device": "auto",
    "max_memory_gb": 8.0,  # потолок памяти GPU на Apple Silicon
    "output_dir": "artifacts/models",
    "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": LORA_TARGETS},
    "data": {
        "train": "datasets/processed/train.jsonl",
        "bidirectional": True,
        "dev": "datasets/processed/dev.jsonl",
        "dev_bidirectional": True,
        "flores_dev": True,
        "selection": "flores",
        "directions": None,
    },
    "sampling": {
        "strategy": "dynamic",
        "temperature": 1.0,
        "temperature_end": 5.0,
        "warmup_steps": 1000,
        "loss_gamma": 0.5,
    },
    "optim": {
        "lr": 2.0e-4,
        "min_lr_ratio": 0.05,
        "weight_decay": 0.01,
        "warmup_steps": 300,
        "max_steps": 5000,
        "max_minutes": None,
        "max_tokens": 800,        # бюджет батча: число предложений × длина самого длинного
        "max_sentences": 96,
        "grad_accum": 1,
        "max_len": 128,
        "label_smoothing": 0.1,
        "max_grad_norm": 1.0,
        "fp16": True,
        "bucket_examples": 3000,  # сколько примеров набирать перед сортировкой по длине
        "data_parallel": False,
    },
    # chrf_sentences > 0: на валидации модель реально переводит столько предложений на направление,
    # и лучшая контрольная точка выбирается по chrF++, а не по функции потерь.
    "eval": {"every": 500, "max_tokens": 1200, "max_per_direction": 400, "chrf_sentences": 150, "chrf_beams": 1},
    "log_every": 25,
}


def deep_update(base: dict, patch: dict) -> dict:
    out = dict(base)
    for key, value in (patch or {}).items():
        out[key] = deep_update(base[key], value) if isinstance(value, dict) and isinstance(base.get(key), dict) else value
    return out


def dname(direction: tuple[str, str]) -> str:
    return f"{direction[0]}-{direction[1]}"


# --------------------------------------------------------------------------- модель и функция потерь


class TokenLoss(torch.nn.Module):
    """Возвращает по каждому примеру сумму потерь по токенам и число токенов.

    Потери считаются внутри forward, чтобы наружу выходили два маленьких вектора,
    а не тензор логитов размером батч × длина × 256 тыс. слов словаря.
    """

    def __init__(self, model: torch.nn.Module, label_smoothing: float) -> None:
        super().__init__()
        self.model = model
        self.label_smoothing = label_smoothing

    def forward(self, input_ids, attention_mask, decoder_input_ids, labels, label_smoothing: float | None = None):
        smoothing = self.label_smoothing if label_smoothing is None else label_smoothing
        logits = self.model(
            input_ids=input_ids, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids
        ).logits
        losses = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
            label_smoothing=smoothing,
        ).view_as(labels)
        mask = labels.ne(-100)
        return (losses * mask).sum(dim=1), mask.sum(dim=1)


# --------------------------------------------------------------------------- поток батчей


def pack_by_tokens(items: list, length, max_tokens: int, max_sentences: int) -> list[list]:
    """Режет отсортированные по длине примеры на батчи с ограничением
    «число предложений × длина самого длинного ≤ max_tokens».

    Память и время шага определяются размером тензора логитов
    (предложения × длина × словарь), поэтому ограничивается именно он:
    коротких предложений в батч помещается много, длинных — мало.
    """
    batches: list[list] = []
    current: list = []
    widest = 0
    for item in items:
        size = length(item)
        if current and (max(widest, size) * (len(current) + 1) > max_tokens or len(current) >= max_sentences):
            batches.append(current)
            current, widest = [], 0
        current.append(item)
        widest = max(widest, size)
    if current:
        batches.append(current)
    return batches


class BatchStream:
    """Бесконечный поток смешанных по направлениям батчей.

    Направление каждого примера выбирает сэмплер. Примеры набираются крупной
    порцией, сортируются по длине и режутся на батчи — так в батче почти нет
    паддинга, а доли направлений в среднем остаются заданными.
    """

    def __init__(self, pairs: Pairs, codec: NllbCodec, sampler: DirectionSampler, *, max_tokens: int,
                 max_sentences: int, max_len: int, bucket_examples: int, seed: int) -> None:
        self.pairs = {dname(d): rows for d, rows in pairs.items() if rows}
        self.codec = codec
        self.sampler = sampler
        self.max_tokens = max_tokens
        self.max_sentences = max_sentences
        self.max_len = max_len
        self.bucket_examples = bucket_examples
        self.rng = random.Random(seed)
        self.order = {name: self._shuffled(len(rows)) for name, rows in self.pairs.items()}
        self.position: Counter[str] = Counter()
        self.epochs: Counter[str] = Counter()
        self.seen: Counter[str] = Counter()
        self.too_long = 0
        self._queue: list[dict] = []

    def _shuffled(self, n: int) -> list[int]:
        order = list(range(n))
        self.rng.shuffle(order)
        return order

    def _next_example(self, name: str) -> tuple[str, str]:
        if self.position[name] >= len(self.order[name]):
            self.order[name] = self._shuffled(len(self.order[name]))
            self.position[name] = 0
            self.epochs[name] += 1
        index = self.order[name][self.position[name]]
        self.position[name] += 1
        return self.pairs[name][index]

    def _fill(self, step: int) -> None:
        names = self.sampler.sample(self.bucket_examples, step)
        examples = [self._next_example(name) for name in names]
        src_tokens = self.codec.tokenize([src for src, _ in examples], [name.split("-")[0] for name in names])
        tgt_tokens = self.codec.tokenize([tgt for _, tgt in examples], [name.split("-")[1] for name in names])
        limit = self.max_len - 2  # место под языковой токен и </s>
        items = []
        for name, src, tgt in zip(names, src_tokens, tgt_tokens):
            # Слишком длинные примеры пропускаются, а не обрезаются: обрезанный перевод
            # учил бы модель обрывать предложение раньше времени.
            if not src or not tgt or len(src) > limit or len(tgt) > limit:
                self.too_long += 1
                continue
            items.append((name, src, tgt))
        width = lambda item: max(len(item[1]), len(item[2])) + 2  # noqa: E731
        items.sort(key=width)
        batches = pack_by_tokens(items, width, self.max_tokens, self.max_sentences)
        self.rng.shuffle(batches)
        for batch in batches:
            names_in_batch = [name for name, _, _ in batch]
            src_langs = [name.split("-")[0] for name in names_in_batch]
            tgt_langs = [name.split("-")[1] for name in names_in_batch]
            encoded = self.codec.encoder_inputs([src for _, src, _ in batch], src_langs)
            labels = self.codec.labels([tgt for _, _, tgt in batch], tgt_langs)
            self._queue.append(
                {
                    "names": names_in_batch,
                    "input_ids": encoded["input_ids"],
                    "attention_mask": encoded["attention_mask"],
                    "labels": labels,
                    "decoder_input_ids": self.codec.decoder_inputs(labels),
                }
            )

    def next(self, step: int) -> dict:
        if not self._queue:
            self._fill(step)
        batch = self._queue.pop()
        self.seen.update(batch["names"])
        return batch


# --------------------------------------------------------------------------- валидация


@torch.no_grad()
def evaluate_loss(loss_module: TokenLoss, codec: NllbCodec, pairs: Pairs, device: torch.device, *,
                  max_tokens: int, max_len: int, max_per_direction: int | None, use_amp: bool) -> dict[str, float]:
    """Средняя отрицательная лог-вероятность эталонного перевода на токен (без сглаживания)."""
    loss_module.eval()
    release_memory(device)  # после шагов обучения в кэше GPU остаются крупные блоки
    result: dict[str, float] = {}
    limit = max_len - 2
    for direction in DIRECTIONS:
        rows = pairs.get(direction) or []
        if max_per_direction:
            rows = rows[:max_per_direction]
        if not rows:
            continue
        src_tokens = codec.tokenize([s for s, _ in rows], direction[0])
        tgt_tokens = codec.tokenize([t for _, t in rows], direction[1])
        items = [(s, t) for s, t in zip(src_tokens, tgt_tokens) if s and t and len(s) <= limit and len(t) <= limit]
        width = lambda item: max(len(item[0]), len(item[1])) + 2  # noqa: E731
        items.sort(key=width)
        total_loss, total_tokens = 0.0, 0
        queue = pack_by_tokens(items, width, max_tokens, 256)
        while queue:
            chunk = queue.pop()
            try:
                encoded = codec.encoder_inputs([s for s, _ in chunk], direction[0], device)
                labels = codec.labels([t for _, t in chunk], direction[1], device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    loss_sum, tokens = loss_module(
                        encoded["input_ids"], encoded["attention_mask"], codec.decoder_inputs(labels), labels, 0.0
                    )
                total_loss += loss_sum.float().sum().item()
                total_tokens += int(tokens.sum().item())
            except RuntimeError as error:
                # Батч не поместился в память: освобождаем кэш и считаем его двумя половинами.
                if "out of memory" not in str(error).lower() or len(chunk) < 2:
                    raise
                release_memory(device)
                half = len(chunk) // 2
                queue.extend([chunk[:half], chunk[half:]])
        result[dname(direction)] = total_loss / max(1, total_tokens)
    release_memory(device)
    loss_module.train()
    return result


@torch.no_grad()
def evaluate_chrf(model, codec: NllbCodec, pairs: Pairs, device: torch.device, *, sentences: int, beams: int,
                  max_tokens: int, max_len: int) -> dict[str, float]:
    """chrF++ настоящих переводов на валидационных предложениях.

    Функция потерь — ненадёжный критерий: при дообучении со сглаживанием меток она
    может расти (модель становится менее «самоуверенной»), хотя переводы улучшаются.
    """
    from sacrebleu.metrics import CHRF

    model.eval()
    release_memory(device)
    result: dict[str, float] = {}
    for direction in DIRECTIONS:
        rows = (pairs.get(direction) or [])[:sentences]
        if not rows:
            continue
        tokens = codec.tokenize([s for s, _ in rows], direction[0])
        order = sorted(range(len(rows)), key=lambda i: len(tokens[i]))
        hypotheses = [""] * len(rows)
        width = lambda i: min(len(tokens[i]), max_len - 2) + 2  # noqa: E731
        for batch in pack_by_tokens(order, width, max_tokens, 64):
            inputs = codec.encoder_inputs([tokens[i][: max_len - 2] for i in batch], direction[0], device)
            output = model.generate(
                **inputs, forced_bos_token_id=codec.lang_id[direction[1]], num_beams=beams, do_sample=False,
                max_new_tokens=min(400, inputs["input_ids"].shape[1] * 2 + 12),
            )
            for i, text in zip(batch, codec.decode(output)):
                hypotheses[i] = restore_typography(text, direction[1])
        result[dname(direction)] = CHRF(word_order=2).corpus_score(hypotheses, [[r for _, r in rows]]).score
    release_memory(device)
    model.train()
    return result


def release_memory(device: torch.device) -> None:
    """Возвращает системе закэшированную память GPU (на Mac кэш иначе только растёт)."""
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def gpu_memory_gb(device: torch.device) -> float:
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**30
    return 0.0


def macro(values: dict[str, float]) -> float:
    return sum(values.values()) / max(1, len(values))


# --------------------------------------------------------------------------- обучение


def lr_factor(step: int, warmup: int, total: int, min_ratio: float) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="research/configs/train_local.yaml")
    parser.add_argument("--resume", action="store_true", help="продолжить с последней контрольной точки")
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--max_minutes", type=float, default=None)
    parser.add_argument("--run_name", default=None)
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    cfg = deep_update(DEFAULTS, yaml.safe_load(config_path.read_text(encoding="utf-8")))
    if args.max_steps:
        cfg["optim"]["max_steps"] = args.max_steps
    if args.max_minutes:
        cfg["optim"]["max_minutes"] = args.max_minutes
    if args.run_name:
        cfg["run_name"] = args.run_name
    ocfg, dcfg, ecfg = cfg["optim"], cfg["data"], cfg["eval"]

    seed = int(cfg["seed"])
    random.seed(seed)
    torch.manual_seed(seed)

    device = pick_device(cfg["device"])
    limit_memory(device, cfg.get("max_memory_gb"))
    use_amp = device.type == "cuda" and bool(ocfg["fp16"])
    out_dir = Path(cfg["output_dir"])
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    run_dir = out_dir / cfg["run_name"]
    (run_dir / "last").mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.jsonl"

    print(f"Запуск: {cfg['run_name']}  |  устройство: {device}  |  смешанная точность: {use_amp}")

    # ---- данные
    print("Загрузка данных…")
    train_pairs = load_pairs(dcfg["train"], bidirectional=dcfg["bidirectional"], split=dcfg.get("train_split"))
    if dcfg.get("directions"):
        wanted = {tuple(d.split("-")) for d in dcfg["directions"]}
        train_pairs = {d: rows for d, rows in train_pairs.items() if d in wanted}
    sizes = describe(train_pairs)
    print("  обучающих примеров по направлениям:", sizes, "всего", f"{sum(sizes.values()):,}")

    dev_sets: dict[str, Pairs] = {}
    if dcfg.get("flores_dev"):
        dev_sets["flores"] = load_flores("dev")
    if dcfg.get("dev"):
        dev_sets["indomain"] = load_pairs(dcfg["dev"], bidirectional=dcfg["dev_bidirectional"], split=dcfg.get("dev_split"))
    if not dev_sets:
        raise SystemExit("Нужна хотя бы одна валидационная выборка (data.dev или data.flores_dev).")
    selection = dcfg["selection"] if dcfg["selection"] in dev_sets else next(iter(dev_sets))
    for name, pairs in dev_sets.items():
        print(f"  валидация «{name}»:", describe(pairs))

    # ---- модель
    model_path = resolve_model_path(cfg["model"], ROOT)
    print(f"Загрузка модели {model_path}…")
    base, codec = load_nllb(model_path)
    print(f"  словарь: {codec.vocab_size:,} токенов")
    lora = cfg["lora"]
    resume_dir = run_dir / "last"
    resuming = args.resume and (resume_dir / "adapter_config.json").exists() and (resume_dir / "state.pt").exists()
    if resuming:
        model = load_adapter(base, resume_dir, trainable=True)
    else:
        model = attach_lora(base, r=lora["r"], alpha=lora["alpha"], dropout=lora["dropout"], targets=lora["targets"])
    # В конфиг адаптера записывается исходная модель, а не локальная папка компактной сборки:
    # LoRA не зависит от словаря, и адаптер должен находить базу на любом компьютере.
    source_model = codec.trim.meta.get("source_model") if codec.trim is not None else cfg["model"]
    for peft_config in model.peft_config.values():
        peft_config.base_model_name_or_path = source_model
    model.to(device)
    model.train()
    trainable, total = count_parameters(model)
    print(f"  обучаемых параметров: {trainable:,} из {total:,} ({100 * trainable / total:.4f} %)")

    loss_module: torch.nn.Module = TokenLoss(model, float(ocfg["label_smoothing"]))
    eval_module = loss_module
    if ocfg.get("data_parallel") and device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"  DataParallel на {torch.cuda.device_count()} GPU")
        loss_module = torch.nn.DataParallel(loss_module)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(ocfg["lr"]), weight_decay=float(ocfg["weight_decay"]), betas=(0.9, 0.98))
    max_steps = int(ocfg["max_steps"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, int(ocfg["warmup_steps"]), max_steps, float(ocfg["min_lr_ratio"]))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler") \
        else torch.cuda.amp.GradScaler(enabled=use_amp)

    scfg = cfg["sampling"]
    sampler = DirectionSampler(
        sizes={name: size for name, size in sizes.items() if size > 0},
        strategy=scfg["strategy"],
        temperature=float(scfg["temperature"]),
        temperature_end=None if scfg.get("temperature_end") is None else float(scfg["temperature_end"]),
        warmup_steps=int(scfg.get("warmup_steps") or 0),
        loss_gamma=float(scfg.get("loss_gamma") or 0.0),
        seed=seed,
    )

    use_chrf = int(ecfg.get("chrf_sentences") or 0) > 0
    # Критерий выбора контрольной точки: chrF++ (больше — лучше) или потери со знаком минус.
    step, best_score, best_step, elapsed_before = 0, -math.inf, -1, 0.0
    if resuming:
        state = torch.load(resume_dir / "state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        sampler.load_state_dict(state["sampler"])
        step, best_score, best_step = state["step"], state["best_score"], state["best_step"]
        elapsed_before = state.get("elapsed", 0.0)
        if log_path.exists():
            kept = [line for line in log_path.read_text(encoding="utf-8").splitlines()
                    if line.strip() and json.loads(line)["step"] <= step]
            log_path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
        print(f"  продолжение с шага {step} (лучший результат {abs(best_score):.4f} на шаге {best_step})")
    else:
        log_path.write_text("", encoding="utf-8")
        (run_dir / "run_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    stream = BatchStream(
        train_pairs, codec, sampler, max_tokens=int(ocfg["max_tokens"]), max_sentences=int(ocfg["max_sentences"]),
        max_len=int(ocfg["max_len"]), bucket_examples=int(ocfg["bucket_examples"]), seed=seed + step,
    )

    def log(record: dict) -> None:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def save_last() -> None:
        model.save_pretrained(str(resume_dir))
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "sampler": sampler.state_dict(),
                "step": step,
                "best_score": best_score,
                "best_step": best_step,
                "elapsed": elapsed_before + time.time() - started,
            },
            resume_dir / "state.pt",
        )

    def run_eval() -> None:
        nonlocal best_score, best_step
        scores = {
            name: evaluate_loss(
                eval_module, codec, pairs, device, max_tokens=int(ecfg["max_tokens"]), max_len=int(ocfg["max_len"]),
                max_per_direction=ecfg.get("max_per_direction"), use_amp=use_amp,
            )
            for name, pairs in dev_sets.items()
        }
        chrf: dict[str, float] = {}
        if use_chrf:
            chrf = evaluate_chrf(
                model, codec, dev_sets[selection], device, sentences=int(ecfg["chrf_sentences"]),
                beams=int(ecfg.get("chrf_beams") or 1), max_tokens=int(ecfg["max_tokens"]), max_len=int(ocfg["max_len"]),
            )
        score = macro(chrf) if use_chrf else -macro(scores[selection])
        improved = score > best_score
        if improved:
            best_score, best_step = score, step
            model.save_pretrained(str(run_dir / "best"))
        record = {"type": "eval", "step": step, "scores": scores, "macro": {n: macro(s) for n, s in scores.items()},
                  "best": improved, "elapsed": elapsed_before + time.time() - started}
        if use_chrf:
            record.update(chrf=chrf, macro_chrf=macro(chrf))
        log(record)
        summary = "  ".join(f"потери {n}: {macro(s):.4f}" for n, s in scores.items())
        if use_chrf:
            detail = " ".join(f"{d}={v:.1f}" for d, v in chrf.items())
            print(f"  [валидация, шаг {step}] chrF++ {macro(chrf):.2f}{'  ← лучший' if improved else ''}   {summary}\n"
                  f"    chrF++ ({selection}): {detail}", flush=True)
        else:
            detail = " ".join(f"{d}={v:.3f}" for d, v in scores[selection].items())
            print(f"  [валидация, шаг {step}] {summary}{'  ← лучший' if improved else ''}\n    {selection}: {detail}",
                  flush=True)
        save_last()

    started = time.time()
    if not resuming:
        run_eval()  # точка отсчёта: адаптеры ещё нулевые, это качество базовой NLLB-200

    accum = int(ocfg["grad_accum"])
    max_minutes = ocfg.get("max_minutes")
    window_loss, window_tokens, window_examples, window_started = 0.0, 0, 0, time.time()
    direction_loss: dict[str, list[float]] = defaultdict(list)
    skipped_nan = skipped_oom = 0
    optimizer.zero_grad(set_to_none=True)

    while step < max_steps:
        for _ in range(accum):
            batch = stream.next(step)
            tensors = {k: v.to(device) for k, v in batch.items() if k != "names"}
            try:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    loss_sum, tokens = loss_module(**tensors)
                loss = loss_sum.float().sum() / tokens.sum().clamp(min=1)
                if not torch.isfinite(loss):
                    skipped_nan += 1
                    continue
                scaler.scale(loss / accum).backward()
            except RuntimeError as error:
                # Нехватка памяти на одном батче не должна обрывать многочасовой запуск.
                if "out of memory" not in str(error).lower():
                    raise
                skipped_oom += 1
                del tensors
                optimizer.zero_grad(set_to_none=True)
                release_memory(device)
                if skipped_oom > 50:
                    raise RuntimeError("Слишком много батчей не помещается в память: уменьшите optim.max_tokens") from error
                continue

            per_example = (loss_sum.detach().float() / tokens.clamp(min=1)).cpu().tolist()
            grouped: dict[str, list[float]] = defaultdict(list)
            for name, value in zip(batch["names"], per_example):
                grouped[name].append(value)
            for name, values in grouped.items():
                mean = sum(values) / len(values)
                sampler.update_loss(name, mean)
                direction_loss[name].append(mean)
            window_loss += loss_sum.detach().float().sum().item()
            window_tokens += int(tokens.sum().item())
            window_examples += len(batch["names"])

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, float(ocfg["max_grad_norm"]))
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        step += 1

        if step % int(cfg["log_every"]) == 0:
            now = time.time()
            speed = window_examples / max(1e-6, now - window_started)
            probs = sampler.probabilities(step)
            record = {
                "type": "train",
                "step": step,
                "loss": window_loss / max(1, window_tokens),
                "lr": scheduler.get_last_lr()[0],
                "temperature": sampler.current_temperature(step),
                "probs": {k: round(v, 4) for k, v in probs.items()},
                "direction_loss": {k: round(sum(v) / len(v), 4) for k, v in direction_loss.items()},
                "examples_per_sec": round(speed, 1),
                "memory_gb": round(gpu_memory_gb(device), 2),
                "elapsed": elapsed_before + now - started,
            }
            log(record)
            eta = (max_steps - step) * (now - window_started) / int(cfg["log_every"])
            print(
                f"шаг {step:>6}/{max_steps}  loss {record['loss']:.4f}  lr {record['lr']:.2e}  "
                f"T {record['temperature']:.2f}  {speed:6.1f} прим/с  память {record['memory_gb']:.1f} ГБ  "
                f"осталось ~{eta / 60:.0f} мин",
                flush=True,
            )
            window_loss, window_tokens, window_examples, window_started = 0.0, 0, 0, now
            direction_loss.clear()
            release_memory(device)

        if step % int(ecfg["every"]) == 0 or step == max_steps:
            run_eval()
            window_started = time.time()

        if max_minutes and (time.time() - started) / 60 >= float(max_minutes):
            print(f"Достигнут лимит времени {max_minutes} мин — сохраняю состояние, продолжить можно с --resume.")
            if step % int(ecfg["every"]) != 0:
                run_eval()
            break

    total_time = elapsed_before + time.time() - started
    summary = {
        "run_name": cfg["run_name"],
        "model": cfg["model"],
        "device": str(device),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "steps": step,
        "best_step": best_step,
        "best_dev_score": abs(best_score),
        "selection_metric": "chrF++" if use_chrf else "loss",
        "selection": selection,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "train_sizes": sizes,
        "examples_seen": dict(stream.seen),
        "epochs_completed": dict(stream.epochs),
        "skipped_too_long": stream.too_long,
        "skipped_non_finite": skipped_nan,
        "skipped_out_of_memory": skipped_oom,
        "training_minutes": round(total_time / 60, 1),
        "config": cfg,
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Готово за {total_time / 60:.1f} мин. Лучшая точка: шаг {best_step}, "
          f"{'chrF++' if use_chrf else 'потери'} на «{selection}»: {abs(best_score):.4f}")
    print(f"Адаптер: {run_dir / 'best'}")


if __name__ == "__main__":
    main()
