"""TriLingua-AI: ядро нейросетевого перевода для языковой триады RU / KK / EN.

Пакет не зависит от веб-части и используется и приложением (backend),
и исследовательскими скриптами (research).
"""

from .langs import DIRECTIONS, LANGS, Lang, direction_name, nllb_code

__all__ = ["DIRECTIONS", "LANGS", "Lang", "direction_name", "nllb_code"]
__version__ = "1.0.0"
