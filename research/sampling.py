"""Балансировка направлений перевода при совместном обучении.

Проблема. Размеры корпусов различаются на порядок (RU–EN ≫ KK–EN, KK–RU). Если
выбирать примеры пропорционально размеру, модель почти всё время обновляется на
высокоресурсной паре, а градиенты малоресурсных казахских направлений теряются.

Температурное сэмплирование (Arivazhagan et al., 2019). Вероятность выбрать
направление d с n_d примерами:

        p_d = n_d^(1/T) / Σ_k n_k^(1/T)

T = 1 — пропорционально размеру, T → ∞ — равномерно. Стандартное значение T = 5.

Динамический вариант, реализованный здесь, добавляет два механизма:

1. Расписание температуры T(t): линейный рост от T_start к T_end за первые
   warmup шагов. В начале обучение близко к естественному распределению данных
   (высокоресурсная пара служит «донором» общих закономерностей), затем доля
   малоресурсных направлений постепенно растёт.

2. Поправка по текущей ошибке (loss-aware):

        p_d ∝ n_d^(1/T(t)) · (L_d / L̄)^γ

   где L_d — скользящее среднее функции потерь направления d, L̄ — среднее по
   направлениям. Направление, на котором модель сейчас ошибается сильнее,
   получает больше обновлений. γ = 0 отключает поправку.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

STRATEGIES = ("proportional", "uniform", "temperature", "dynamic")


@dataclass
class DirectionSampler:
    sizes: dict[str, int]                 # направление → число обучающих примеров
    strategy: str = "temperature"
    temperature: float = 5.0              # T (для dynamic — начальное значение)
    temperature_end: float | None = None  # конечное T для dynamic
    warmup_steps: int = 0                 # за сколько шагов T проходит путь от начала к концу
    loss_gamma: float = 0.0               # сила поправки по ошибке
    loss_ema: float = 0.98                # сглаживание ошибки по направлениям
    seed: int = 42
    losses: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"Неизвестная стратегия {self.strategy!r}; доступны: {STRATEGIES}")
        self.names = [name for name, size in self.sizes.items() if size > 0]
        if not self.names:
            raise ValueError("Нет ни одного направления с данными")
        self._rng = random.Random(self.seed)

    def current_temperature(self, step: int) -> float:
        if self.strategy == "proportional":
            return 1.0
        if self.strategy == "uniform":
            return math.inf
        if self.strategy == "temperature" or self.temperature_end is None or self.warmup_steps <= 0:
            return self.temperature
        progress = min(1.0, step / self.warmup_steps)
        return self.temperature + (self.temperature_end - self.temperature) * progress

    def probabilities(self, step: int = 0) -> dict[str, float]:
        temperature = self.current_temperature(step)
        if math.isinf(temperature):
            weights = {name: 1.0 for name in self.names}
        else:
            weights = {name: self.sizes[name] ** (1.0 / temperature) for name in self.names}
        if self.strategy == "dynamic" and self.loss_gamma > 0 and len(self.losses) == len(self.names):
            mean_loss = sum(self.losses.values()) / len(self.losses)
            if mean_loss > 0:
                for name in self.names:
                    weights[name] *= (self.losses[name] / mean_loss) ** self.loss_gamma
        total = sum(weights.values())
        return {name: weight / total for name, weight in weights.items()}

    def sample(self, k: int, step: int = 0) -> list[str]:
        probs = self.probabilities(step)
        return self._rng.choices(self.names, weights=[probs[name] for name in self.names], k=k)

    def update_loss(self, name: str, loss: float) -> None:
        if not math.isfinite(loss):
            return
        previous = self.losses.get(name)
        self.losses[name] = loss if previous is None else self.loss_ema * previous + (1 - self.loss_ema) * loss

    def state_dict(self) -> dict:
        return {"losses": dict(self.losses), "rng": self._rng.getstate()}

    def load_state_dict(self, state: dict) -> None:
        self.losses = dict(state.get("losses", {}))
        if "rng" in state:
            rng_state = state["rng"]
            self._rng.setstate((rng_state[0], tuple(rng_state[1]), rng_state[2]))
