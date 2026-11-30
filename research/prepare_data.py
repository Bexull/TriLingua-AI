"""Подготовка параллельного корпуса RU / KK / EN.

Конвейер: загрузка открытых корпусов OPUS и FLORES-200 → нормализация →
фильтрация шума → дедупликация → разбиение train / dev / test без утечек.

Запуск из корня проекта:
    python -m research.prepare_data --config research/configs/data_opus.yaml

Результат:
    datasets/processed/{train,dev,test}.jsonl   — пары предложений (по одной записи на пару)
    datasets/flores200/{dev,devtest}.{ru,kk,en}.txt — эталонный мультипараллельный тест
    artifacts/results/data_report.json          — сколько примеров отсеял каждый фильтр
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.langid import script_counts  # noqa: E402
from ai_engine.langs import LANGS  # noqa: E402
from ai_engine.textnorm import dedup_key, normalize  # noqa: E402

RAW = ROOT / "datasets" / "raw"
PROCESSED = ROOT / "datasets" / "processed"
FLORES = ROOT / "datasets" / "flores200"
RESULTS = ROOT / "artifacts" / "results"

OPUS_URL = "https://object.pouta.csc.fi/OPUS-{name}/{version}/moses/{pair}.txt.zip"
_DIGITS = re.compile(r"\d+")
_WORDS = re.compile(r"\S+")


# --------------------------------------------------------------------------- загрузка


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "trilingua-data-prep/1.0"})
    print(f"  загрузка {url}", flush=True)
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    tmp.rename(dest)
    return dest


def read_opus_pair(archive: Path, l1: str, l2: str) -> list[tuple[str, str]]:
    """Читает выровненные построчно файлы *.l1 и *.l2 из moses-архива OPUS."""
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        f1 = next(n for n in names if n.endswith(f".{l1}") and f"{l1}-{l2}" in n)
        f2 = next(n for n in names if n.endswith(f".{l2}") and f"{l1}-{l2}" in n)
        side1 = zf.read(f1).decode("utf-8", errors="replace").split("\n")
        side2 = zf.read(f2).decode("utf-8", errors="replace").split("\n")
    if side1 and side1[-1] == "":
        side1.pop()
    if side2 and side2[-1] == "":
        side2.pop()
    if len(side1) != len(side2):
        raise ValueError(f"{archive.name}: стороны не выровнены ({len(side1)} vs {len(side2)} строк)")
    return list(zip(side1, side2))


def prepare_flores(url: str) -> dict[str, dict[str, list[str]]]:
    """FLORES-200: dev (997 предложений) и devtest (1012) на трёх языках."""
    archive = download(url, RAW / "flores200_dataset.tar.gz")
    FLORES.mkdir(parents=True, exist_ok=True)
    data: dict[str, dict[str, list[str]]] = {"dev": {}, "devtest": {}}
    with tarfile.open(archive) as tf:
        members = {m.name.removeprefix("./"): m for m in tf.getmembers() if m.isfile()}
        for split in data:
            for lang in LANGS.values():
                member = f"flores200_dataset/{split}/{lang.nllb}.{split}"
                if member not in members:
                    raise FileNotFoundError(f"В архиве FLORES-200 нет файла {member}")
                handle = tf.extractfile(members[member])
                assert handle is not None
                lines = handle.read().decode("utf-8").rstrip("\n").split("\n")
                data[split][lang.code] = lines
                (FLORES / f"{split}.{lang.code}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for split, by_lang in data.items():
        sizes = {code: len(lines) for code, lines in by_lang.items()}
        assert len(set(sizes.values())) == 1, f"FLORES {split}: разное число строк {sizes}"
        print(f"  FLORES-200 {split}: {next(iter(sizes.values()))} предложений × {len(sizes)} языка")
    return data


# --------------------------------------------------------------------------- фильтры


def script_ok(text: str, lang: str, min_share: float) -> bool:
    cyr, lat, _ = script_counts(text)
    letters = cyr + lat
    if letters == 0:
        return False
    own = lat if lang == "en" else cyr
    return own / letters >= min_share


def language_ok(text: str, lang: str) -> bool:
    """Грубая проверка языка внутри кириллицы по специфическим казахским буквам.

    Типичный шум в казахских корпусах — непереведённые русские предложения на
    «казахской» стороне и наоборот.
    """
    cyr, _, kk = script_counts(text)
    if lang == "ru":
        return cyr == 0 or kk / cyr <= 0.03
    if lang == "kk":
        # Короткая казахская фраза может не содержать специфических букв,
        # но в 25+ буквах они встречаются практически всегда.
        return cyr < 25 or kk >= 1
    return True


def numbers_ok(a: str, b: str) -> bool:
    na, nb = set(_DIGITS.findall(a)), set(_DIGITS.findall(b))
    if not na or not nb:
        return True
    return len(na & nb) / len(na | nb) >= 0.5


def filter_pair(a: str, b: str, l1: str, l2: str, cfg: dict) -> str | None:
    """Возвращает причину отсева или None, если пара годится."""
    if not a or not b:
        return "пустая сторона"
    la, lb = len(a), len(b)
    if la < cfg["min_chars"] or lb < cfg["min_chars"]:
        return "слишком короткая"
    if la > cfg["max_chars"] or lb > cfg["max_chars"]:
        return "слишком длинная"
    if len(_WORDS.findall(a)) > cfg["max_words"] or len(_WORDS.findall(b)) > cfg["max_words"]:
        return "слишком длинная"
    if max(la, lb) > 20:
        ratio = max(la, lb) / max(1, min(la, lb))
        if ratio > cfg["max_length_ratio"]:
            return "несоразмерные длины"
    if not script_ok(a, l1, cfg["min_script_share"]) or not script_ok(b, l2, cfg["min_script_share"]):
        return "чужая письменность"
    if cfg.get("check_language") and not (language_ok(a, l1) and language_ok(b, l2)):
        return "не тот язык"
    if cfg.get("drop_identical") and dedup_key(a) == dedup_key(b):
        return "источник = перевод"
    if cfg.get("check_numbers") and not numbers_ok(a, b):
        return "не совпадают числа"
    return None


# --------------------------------------------------------------------------- разбиение


class DisjointSet:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        parent = self.parent
        root = x
        while parent.setdefault(root, root) != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def unit_hash(text: str, seed: int) -> float:
    digest = hashlib.sha1(f"{seed}:{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


# --------------------------------------------------------------------------- основной конвейер


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="research/configs/data_opus.yaml")
    parser.add_argument("--flores-only", action="store_true", help="скачать только FLORES-200 (корпус уже есть)")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)
    fcfg = cfg["filters"]

    print("[1/5] FLORES-200")
    flores = prepare_flores(cfg["flores200"]["url"])
    if args.flores_only:
        return
    flores_keys: dict[str, set[str]] = {
        code: {dedup_key(s) for split in flores.values() for s in split[code]} for code in LANGS
    }

    print("[2/5] Загрузка и фильтрация OPUS")
    report: dict = {"config": args.config, "seed": seed, "pairs": {}}
    kept: dict[str, list[dict]] = {}
    for pair, corpora in cfg["corpora"].items():
        l1, l2 = pair.split("-")
        drops: Counter[str] = Counter()
        per_corpus: dict[str, dict[str, int]] = {}
        seen1: set[str] = set()
        seen2: set[str] = set()
        rows: list[dict] = []
        for spec in corpora:
            name, version = spec["name"], spec["version"]
            url = OPUS_URL.format(name=name, version=version, pair=pair)
            archive = download(url, RAW / "opus" / f"{name}.{version}.{pair}.zip")
            raw_pairs = read_opus_pair(archive, l1, l2)
            accepted: list[dict] = []
            for a, b in raw_pairs:
                a, b = normalize(a, lang=l1), normalize(b, lang=l2)
                reason = filter_pair(a, b, l1, l2, fcfg)
                if reason is None:
                    k1, k2 = dedup_key(a), dedup_key(b)
                    if k1 in flores_keys[l1] or k2 in flores_keys[l2]:
                        reason = "есть в FLORES (утечка)"
                    elif k1 in seen1 or k2 in seen2:
                        reason = "дубликат"
                    else:
                        seen1.add(k1)
                        seen2.add(k2)
                if reason is not None:
                    drops[reason] += 1
                    continue
                accepted.append(
                    {"source_lang": l1, "target_lang": l2, "source_text": a, "target_text": b, "corpus": name}
                )
            limit = spec.get("max_pairs")
            if limit and len(accepted) > limit:
                drops["лимит корпуса"] += len(accepted) - limit
                accepted = rng.sample(accepted, limit)
            per_corpus[name] = {"raw": len(raw_pairs), "kept": len(accepted)}
            rows.extend(accepted)
            print(f"  {pair:<6} {name:<28} сырых {len(raw_pairs):>8,}  принято {len(accepted):>8,}")
        limit = cfg.get("max_pairs_per_language_pair", {}).get(pair)
        if limit and len(rows) > limit:
            drops["лимит пары"] += len(rows) - limit
            rows = rng.sample(rows, limit)
        kept[pair] = rows
        report["pairs"][pair] = {
            "raw": sum(c["raw"] for c in per_corpus.values()),
            "after_filters": len(rows),
            "dropped": dict(drops.most_common()),
            "corpora": per_corpus,
        }

    print("[3/5] Разбиение без утечек (компоненты связности по совпадающим предложениям)")
    # Одно и то же предложение встречается в разных парах (доклад TED есть и в en-kk, и в kk-ru).
    # Если разбивать каждую пару независимо, казахское предложение из теста kk-ru окажется
    # в обучении en-kk. Поэтому сплит назначается целой компоненте связности.
    dsu = DisjointSet()
    for pair, rows in kept.items():
        for row in rows:
            n1 = f"{row['source_lang']}:{dedup_key(row['source_text'])}"
            n2 = f"{row['target_lang']}:{dedup_key(row['target_text'])}"
            dsu.union(n1, n2)
    scfg = cfg["split"]
    splits: dict[str, dict[str, list[dict]]] = {s: defaultdict(list) for s in ("train", "dev", "test")}
    for pair, rows in kept.items():
        for row in rows:
            root = dsu.find(f"{row['source_lang']}:{dedup_key(row['source_text'])}")
            u = unit_hash(root, seed)
            if u < scfg["test_share"]:
                split = "test"
            elif u < scfg["test_share"] + scfg["dev_share"]:
                split = "dev"
            else:
                split = "train"
            splits[split][pair].append(row)
    for split, cap in (("dev", scfg["max_dev_per_pair"]), ("test", scfg["max_test_per_pair"])):
        for pair, rows in splits[split].items():
            if len(rows) > cap:
                splits[split][pair] = rng.sample(rows, cap)

    print("[4/5] Контроль утечек")
    side_keys: dict[str, set[str]] = {}
    for split, by_pair in splits.items():
        keys: set[str] = set()
        for rows in by_pair.values():
            for row in rows:
                keys.add(f"{row['source_lang']}:{dedup_key(row['source_text'])}")
                keys.add(f"{row['target_lang']}:{dedup_key(row['target_text'])}")
        side_keys[split] = keys
    leaks = {
        "train∩dev": len(side_keys["train"] & side_keys["dev"]),
        "train∩test": len(side_keys["train"] & side_keys["test"]),
        "dev∩test": len(side_keys["dev"] & side_keys["test"]),
        "train∩FLORES": sum(
            1 for key in side_keys["train"] if key.split(":", 1)[1] in flores_keys[key.split(":", 1)[0]]
        ),
    }
    print("  общих предложений между выборками:", leaks)
    if any(leaks.values()):
        raise SystemExit("Обнаружена утечка между выборками — разбиение некорректно.")
    report["leakage_check"] = leaks

    print("[5/5] Запись")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    report["splits"] = {}
    for split, by_pair in splits.items():
        rows = [row for pair in sorted(by_pair) for row in by_pair[pair]]
        rng.shuffle(rows)
        with (PROCESSED / f"{split}.jsonl").open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        report["splits"][split] = {pair: len(by_pair[pair]) for pair in sorted(by_pair)}
        total = sum(report["splits"][split].values())
        print(f"  {split:<5} {total:>9,} пар  {report['splits'][split]}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "data_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Отчёт: {RESULTS / 'data_report.json'}")


if __name__ == "__main__":
    main()
