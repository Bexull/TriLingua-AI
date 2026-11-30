"""Графики хода совместного обучения по журналу train_log.jsonl.

Строит рисунки (PNG, пригодны для чёрно-белой печати: линии различаются
не только цветом, но и штрихом):
    1. chrF++ на валидации по каждому из шести направлений (изменение к базовой модели);
    2. функция потерь на валидации по направлениям;
    3. доли направлений в батче (температурное сэмплирование) и температура;
    4. функция потерь на обучении по направлениям.

Запуск из корня проекта:
    python -m research.plot_training
    python -m research.plot_training --run artifacts/models/joint-lora
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DIRECTIONS = ["ru-kk", "kk-ru", "en-kk", "kk-en", "ru-en", "en-ru"]
STYLE = {
    "ru-kk": ("#0b7785", "-"), "kk-ru": ("#0b7785", "--"),
    "en-kk": ("#b47a14", "-"), "kk-en": ("#b47a14", "--"),
    "ru-en": ("#555555", "-"), "en-ru": ("#555555", "--"),
}
LABEL = {d: d.replace("-", " → ").upper() for d in DIRECTIONS}


def smooth(values: list[float], window: int) -> list[float]:
    out, total = [], 0.0
    for index, value in enumerate(values):
        total += value
        if index >= window:
            total -= values[index - window]
        out.append(total / min(index + 1, window))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="artifacts/models/joint-lora")
    parser.add_argument("--output", default="artifacts/results")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(args.run) if Path(args.run).is_absolute() else ROOT / args.run
    out = Path(args.output) if Path(args.output).is_absolute() else ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in (run / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    train = [r for r in records if r["type"] == "train"]
    evals = [r for r in records if r["type"] == "eval"]
    if not evals:
        raise SystemExit("В журнале нет записей валидации.")

    plt.rcParams.update({
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#dddddd", "grid.linewidth": 0.6, "figure.dpi": 150, "savefig.bbox": "tight",
        "font.family": ["DejaVu Sans"],
    })

    # 1. chrF++ на валидации: изменение относительно шага 0 (базовая модель без дообучения)
    if "chrf" in evals[0]:
        fig, axis = plt.subplots(figsize=(7.4, 4.4))
        steps = [r["step"] for r in evals]
        for direction in DIRECTIONS:
            if direction not in evals[0]["chrf"]:
                continue
            color, dash = STYLE[direction]
            start = evals[0]["chrf"][direction]
            axis.plot(steps, [r["chrf"][direction] - start for r in evals], color=color, linestyle=dash, marker="o",
                      markersize=3, linewidth=1.6, label=f"{LABEL[direction]} (база {start:.1f})")
        axis.plot(steps, [r["macro_chrf"] - evals[0]["macro_chrf"] for r in evals], color="#000000", linewidth=2.4,
                  label="среднее по шести")
        axis.axhline(0, color="#000000", linewidth=0.8)
        axis.set_xlabel("шаг обучения")
        axis.set_ylabel("изменение chrF++ к базовой модели")
        axis.legend(frameon=False, ncol=2, fontsize=9)
        fig.savefig(out / "training_chrf.png")
        plt.close(fig)

    # 2. Потери на валидации
    sets = list(evals[0]["scores"])
    fig, axes = plt.subplots(1, len(sets), figsize=(6.2 * len(sets), 4.2), squeeze=False)
    titles = {"flores": "FLORES-200 dev (общий домен)", "indomain": "Отложенная часть корпуса"}
    for axis, name in zip(axes[0], sets):
        steps = [r["step"] for r in evals]
        for direction in DIRECTIONS:
            if direction not in evals[0]["scores"][name]:
                continue
            color, dash = STYLE[direction]
            axis.plot(steps, [r["scores"][name][direction] for r in evals], color=color, linestyle=dash, marker="o",
                      markersize=3, linewidth=1.6, label=LABEL[direction])
        axis.set_title(titles.get(name, name))
        axis.set_xlabel("шаг обучения")
        axis.set_ylabel("потери на токен (меньше — лучше)")
    axes[0][0].legend(frameon=False, ncol=2)
    fig.savefig(out / "training_validation.png")
    plt.close(fig)

    if train:
        steps = [r["step"] for r in train]
        # 3. Сэмплирование
        fig, axis = plt.subplots(figsize=(7.4, 4.2))
        for direction in DIRECTIONS:
            if direction not in train[0]["probs"]:
                continue
            color, dash = STYLE[direction]
            axis.plot(steps, [100 * r["probs"][direction] for r in train], color=color, linestyle=dash, linewidth=1.6,
                      label=LABEL[direction])
        axis.set_xlabel("шаг обучения")
        axis.set_ylabel("доля направления в батче, %")
        axis.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
        twin = axis.twinx()
        twin.plot(steps, [r["temperature"] for r in train], color="#000000", linestyle=":", linewidth=1.4)
        twin.set_ylabel("температура T (пунктир)")
        twin.spines["top"].set_visible(False)
        twin.grid(False)
        fig.savefig(out / "training_sampling.png")
        plt.close(fig)

        # 4. Потери на обучении
        fig, axis = plt.subplots(figsize=(7.4, 4.2))
        window = max(1, len(train) // 25)
        for direction in DIRECTIONS:
            points = [(r["step"], r["direction_loss"][direction]) for r in train if direction in r["direction_loss"]]
            if not points:
                continue
            color, dash = STYLE[direction]
            axis.plot([p[0] for p in points], smooth([p[1] for p in points], window), color=color, linestyle=dash,
                      linewidth=1.6, label=LABEL[direction])
        axis.set_xlabel("шаг обучения")
        axis.set_ylabel("потери на обучении (со сглаживанием меток)")
        axis.legend(frameon=False, ncol=2)
        fig.savefig(out / "training_loss.png")
        plt.close(fig)

    print(f"Графики сохранены в {out}: training_chrf.png, training_validation.png, training_sampling.png, "
          "training_loss.png")


if __name__ == "__main__":
    main()
