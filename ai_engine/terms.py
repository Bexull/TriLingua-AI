"""Защита имён собственных и реалий при переводе.

Проблема. Модель «переводит» то, что переводить нельзя. В казахском многие имена
и названия совпадают с обычными словами: «абай» — осторожный, «азат» — свободный,
«бақыт» — счастье, «жібек» — шёлк. Поэтому «Абай жолы» превращается в «Острый путь»,
«Қыз Жібек» — в «Девушку Шёлка», а «Азат пен Бақыт келді» — в «Пришли свобода и счастье».

Решение — три приёма, проверенных на модели:

1. Названия произведений (словарь, тип title) заменяются в исходном тексте числовой
   меткой в кавычках: «9001». Числа модель переносит без изменений; после перевода
   метка заменяется правильным названием на языке перевода.

2. Двусмысленные казахские имена (список names.tsv) временно подменяются однозначным
   именем того же рода («носителем»: Антон, Алина…), которое модель передаёт стабильно.
   В русском переводе падежное окончание носителя переносится на настоящее имя:
   «Азатпен» → «Антонмен» → «с Антоном» → «с Азатом».

3. Полные имена и реалии (типы person, term) подставляются сразу на языке перевода,
   казахское окончание сохраняется через дефис: «Шоқан Уәлихановтың» →
   «Чокан Валиханов-тың» → «труды Чокана Валиханова».

Если метка или носитель потерялись в переводе, предложение переводится заново без
защиты — результат не может стать хуже, чем без этого модуля.

Имя защищается, когда оно написано с заглавной буквы не в начале предложения.
В начале предложения заглавная буква ничего не доказывает («Бақыт деген не?» —
«Что такое счастье?»), поэтому там нужны дополнительные признаки: следом идёт
фамилия или второе имя через союз, после имени запятая, это же имя встречается
в тексте в середине предложения, либо пользователь сам подтвердил, что это имя.
Неподтверждённые случаи возвращаются как подсказки для интерфейса.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .textnorm import normalize

RESOURCES = Path(__file__).parent / "resources"
GLOSSARY_FILE = RESOURCES / "glossary.tsv"
NAMES_FILE = RESOURCES / "names.tsv"

LANG_COLUMNS = ("kk", "ru", "en")
_LETTER = "а-яёәғқңөұүһіА-ЯЁӘҒҚҢӨҰҮҺІa-zA-Z"

# ---------------------------------------------------------------- казахские падежные окончания

# Окончание → падеж. Порядок важен: длинные раньше коротких.
_CASES: list[tuple[str, str]] = [
    ("abl", "нан|нен|дан|ден|тан|тен"),
    ("gen", "ның|нің|дың|дің|тың|тің"),
    ("loc", "нда|нде|да|де|та|те"),
    ("ins", "мен|бен|пен"),
    ("dat", "ға|ге|қа|ке|на|не"),
    ("acc", "ны|ні|ды|ді|ты|ті|н"),
]
_CASE_OF = {suffix: case for case, group in _CASES for suffix in group.split("|")}
_SUFFIX = "|".join(sorted(_CASE_OF, key=len, reverse=True))


@dataclass(frozen=True)
class Carrier:
    """Однозначное имя, которым подменяется двусмысленное."""

    kk: str
    gender: str
    forms: dict[str, str]   # падеж → казахская форма носителя
    ru: str                 # основа для поиска в русском переводе
    en: str


def _carrier(kk: str, gender: str, en: str, suffixes: str, ru_stem: str | None = None) -> Carrier:
    cases = ("ins", "gen", "dat", "acc", "loc", "abl")
    return Carrier(kk, gender, {c: kk + s for c, s in zip(cases, suffixes.split())}, ru_stem or kk, en)


# Отобраны по результатам проверки: во всех падежах и в обоих языках перевода модель
# передаёт эти имена одинаково (Руслан, Данияр, Мадина, Динара проверку не прошли).
CARRIERS = [
    _carrier("Антон", "m", "Anton", "мен ның ға ды да нан"),
    _carrier("Олег", "m", "Oleg", "пен тің ке ті те тен"),
    _carrier("Роберт", "m", "Robert", "пен тің ке ті те тен"),
    _carrier("Марат", "m", "Marat", "пен тың қа ты та тан"),
    _carrier("Алина", "f", "Alina", "мен ның ға ны да дан", "Алин"),
    _carrier("Диана", "f", "Diana", "мен ның ға ны да дан", "Диан"),
    _carrier("Карина", "f", "Karina", "мен ның ға ны да дан", "Карин"),
    _carrier("Анна", "f", "Anna", "мен ның ға ны да дан", "Анн"),
]

_SURNAME = re.compile(r"[А-ЯЁӘҒҚҢӨҰҮҺІ][\w-]*(?:ов|ев|ёв|ин|ова|ева|ёва|ина|ұлы|улы|қызы|кызы|ский|ская|тегі)[а-яёәғқңөұүһі]{0,4}$")
_HUSHING = "жшчщц"


# ---------------------------------------------------------------- данные


@dataclass(frozen=True)
class Term:
    kind: str                   # title | person | term
    forms: dict[str, str]       # язык → написание в нормализованном виде (для поиска и подстановки в модель)
    display: dict[str, str]     # язык → написание как в словаре (для вывода пользователю)


@dataclass(frozen=True)
class Name:
    kk: str
    gender: str
    ru: str
    en: str
    blocked_before: frozenset[str] = frozenset()   # следующее слово, при котором это не имя («Жібек жолы»)


@dataclass
class Applied:
    """Что именно было защищено в предложении."""

    source: str
    target: str
    kind: str


@dataclass
class Protected:
    text: str                                   # текст с метками, который пойдёт в модель
    restore: list[tuple[re.Pattern, object]] = field(default_factory=list)   # (что искать в переводе, чем заменить)
    required: list[re.Pattern] = field(default_factory=list)                 # должно найтись, иначе защита не удалась
    applied: list[Applied] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)                           # возможно, имена (начало предложения)


def _read_tsv(path: Path) -> list[list[str]]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append([cell.strip() for cell in line.split("\t")])
    return rows


class Terms:
    """Словарь названий, имён и реалий. Файлы перечитываются при изменении."""

    def __init__(self, glossary: Path = GLOSSARY_FILE, names: Path = NAMES_FILE, extra: Path | None = None) -> None:
        self.paths = [glossary, names] + ([extra] if extra else [])
        self._glossary_path, self._names_path, self._extra_path = glossary, names, extra
        self._stamp: tuple = ()
        self.terms: list[Term] = []
        self.names: dict[str, Name] = {}
        self._term_patterns: dict[str, re.Pattern | None] = {}
        self._term_index: dict[str, dict[str, Term]] = {}
        self._name_pattern: re.Pattern | None = None
        self.refresh()

    # ---- загрузка

    def refresh(self) -> None:
        stamp = tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in self.paths)
        if stamp == self._stamp:
            return
        self._stamp = stamp
        self.terms = []
        rows = _read_tsv(self._glossary_path)
        if self._extra_path:
            rows += _read_tsv(self._extra_path)
        for row in rows:
            if len(row) < 3:
                continue
            kind = row[3] if len(row) > 3 and row[3] in ("title", "person", "term") else "title"
            display = {lang: value for lang, value in zip(LANG_COLUMNS, row) if value and value != "-"}
            if len(display) < 2:
                continue
            forms = {lang: normalize(value, lang=lang) for lang, value in display.items()}
            self.terms.append(Term(kind, forms, display))
            if kind == "term" and all(value[0].islower() for value in display.values()):
                # Реалия в начале предложения пишется с заглавной буквы.
                upper = {lang: value[0].upper() + value[1:] for lang, value in display.items()}
                self.terms.append(Term(kind, {lang: normalize(v, lang=lang) for lang, v in upper.items()}, upper))
        self.names = {}
        for row in _read_tsv(self._names_path):
            if len(row) < 4:
                continue
            blocked = frozenset(row[4].split(",")) if len(row) > 4 and row[4] else frozenset()
            self.names[row[0]] = Name(row[0], row[1], row[2], row[3], blocked)

        self._term_patterns, self._term_index = {}, {}
        for lang in LANG_COLUMNS:
            index = {term.forms[lang]: term for term in self.terms if lang in term.forms}
            self._term_index[lang] = index
            if not index:
                self._term_patterns[lang] = None
                continue
            alternatives = "|".join(re.escape(form) for form in sorted(index, key=len, reverse=True))
            suffix = f"({_SUFFIX})?" if lang == "kk" else "()"
            self._term_patterns[lang] = re.compile(rf"(?<![{_LETTER}])({alternatives}){suffix}(?![{_LETTER}])")
        if self.names:
            alternatives = "|".join(re.escape(name) for name in sorted(self.names, key=len, reverse=True))
            self._name_pattern = re.compile(rf"(?<![{_LETTER}])({alternatives})({_SUFFIX})?(?![{_LETTER}])")
        else:
            self._name_pattern = None

    # ---- защита

    def confirmed_names(self, sentences: list[str]) -> set[str]:
        """Имена, которые встречаются в тексте в середине предложения — там заглавная буква однозначна."""
        found: set[str] = set()
        if self._name_pattern is None:
            return found
        for sentence in sentences:
            for match in self._name_pattern.finditer(sentence):
                if not self._is_initial(sentence, match.start()) and not self._blocked(sentence, match):
                    found.add(match.group(1))
        return found

    @staticmethod
    def _is_initial(sentence: str, position: int) -> bool:
        """Стоит ли слово в начале предложения (с учётом кавычек, тире и скобок перед ним)."""
        return not re.search(rf"[{_LETTER}0-9]", sentence[:position])

    def _blocked(self, sentence: str, match: re.Match) -> bool:
        name = self.names[match.group(1)]
        following = re.match(rf"\s+([{_LETTER}]+)", sentence[match.end():])
        return bool(following and following.group(1).lower() in name.blocked_before)

    def _has_cue(self, sentence: str, match: re.Match) -> bool:
        """Признаки того, что слово в начале предложения — имя."""
        rest = sentence[match.end():]
        if match.group(2):
            return False  # «Бақытқа кенелді» — слово с окончанием в начале предложения остаётся двусмысленным
        if rest.startswith(","):
            return True   # обращение: «Азат, сен қайдасың?»
        following = re.match(r"\s+(\S+)", rest)
        if not following:
            return False
        word = following.group(1).strip(".,!?;:\"")
        if _SURNAME.match(word):
            return True
        conjunction = re.match(r"\s+(?:пен|мен|бен|және)\s+([А-ЯЁӘҒҚҢӨҰҮҺІ])", rest)
        return bool(conjunction)

    def protect(self, sentence: str, src: str, tgt: str, *, confirmed: set[str] = frozenset(), used: set[str] | None = None) -> Protected:
        """Заменяет в предложении названия метками, имена — носителями. sentence уже нормализовано."""
        self.refresh()
        result = Protected(sentence)
        text = sentence
        taken = used if used is not None else set()

        # 1. Словарь: названия, полные имена, реалии.
        pattern = self._term_patterns.get(src)
        if pattern is not None:
            index = self._term_index[src]

            def replace_term(match: re.Match) -> str:
                term = index[match.group(1)]
                target = term.forms.get(tgt)
                if target is None:
                    return match.group(0)
                suffix = match.group(2) or ""
                result.applied.append(Applied(term.display[src], term.display[tgt], term.kind))
                if term.kind != "title":
                    # Подстановка на языке перевода; казахское окончание сохраняется через дефис.
                    return f"{target}-{suffix}" if suffix else target
                number = next(n for n in range(9001, 9999) if str(n) not in sentence and str(n) not in taken)
                taken.add(str(number))
                quoted = _quoted(term.display[tgt], tgt)
                # Пробелы внутри кавычек убираются вместе с ними; пробел перед числом без кавычек остаётся.
                result.restore.append((re.compile(rf"(?:[\"«“]\s*)?{number}(?:\s*[\"»”])?"), lambda m, q=quoted: q))
                result.required.append(re.compile(str(number)))
                case = _CASE_OF.get(suffix)
                ending = {"gen": "-ның", "dat": "-ға", "acc": "-ды", "loc": "-да", "abl": "-дан", "ins": "-мен"}.get(case, "")
                return f'"{number}"{ending}'

            text = pattern.sub(replace_term, text)
            # Название уже стояло в кавычках: «"9001"» → «9001».
            text = re.sub(r'"\s*"(\d{4})"(-[а-яёәғқңөұүһі]+)?\s*"', r'"\1"\2', text)

        # 2. Двусмысленные имена (только для казахского источника).
        if src == "kk" and self._name_pattern is not None:
            free = {"m": [c for c in CARRIERS if c.gender == "m"], "f": [c for c in CARRIERS if c.gender == "f"]}
            assigned: dict[str, Carrier] = {}
            # Если в предложении уже есть имя в середине («…, ал Айгүл үйде қалды»), речь идёт о людях:
            # тогда и слово из списка имён в начале предложения считается именем.
            about_people = any(
                not self._is_initial(text, m.start()) and not self._blocked(text, m)
                for m in self._name_pattern.finditer(text)
            )

            def replace_name(match: re.Match) -> str:
                key, suffix = match.group(1), match.group(2)
                name = self.names[key]
                if self._blocked(text, match):
                    return match.group(0)
                initial = self._is_initial(text, match.start())
                if initial and key not in confirmed and not about_people and not self._has_cue(text, match):
                    if key not in result.hints:
                        result.hints.append(key)
                    return match.group(0)
                carrier = assigned.get(key)
                if carrier is None:
                    pool = [c for c in free[name.gender] if c.kk not in sentence and c.kk not in taken]
                    if not pool:
                        return match.group(0)
                    carrier = assigned[key] = pool[0]
                    taken.add(carrier.kk)
                    target = {"ru": name.ru, "en": name.en}.get(tgt, name.kk)
                    result.applied.append(Applied(name.kk, target, "name"))
                    if tgt == "ru":
                        stem = re.escape(carrier.ru)
                        endings = "а|ы|е|у|ой|ою" if carrier.gender == "f" else "а|у|ом|е"
                        found = re.compile(rf"(?<![{_LETTER}]){stem}({endings})?(?![{_LETTER}])")
                        result.restore.append((found, lambda m, n=name: decline_ru(n.ru, n.gender, m.group(1) or "")))
                        result.required.append(found)
                    elif tgt == "en":
                        found = re.compile(rf"\b{re.escape(carrier.en)}\b")
                        result.restore.append((found, name.en))
                        result.required.append(found)
                if suffix is None:
                    return carrier.kk
                return carrier.forms[_CASE_OF[suffix]]

            text = self._name_pattern.sub(replace_name, text)

        result.text = text
        return result

    @staticmethod
    def restore(translation: str, protected: Protected) -> str | None:
        """Возвращает перевод с настоящими названиями и именами; None — защита не сработала."""
        if any(not pattern.search(translation) for pattern in protected.required):
            return None
        for pattern, replacement in protected.restore:
            translation = pattern.sub(replacement, translation)
        return translation


def _quoted(title: str, lang: str) -> str:
    return f"«{title}»" if lang in ("ru", "kk") else f'"{title}"'


def decline_ru(name: str, gender: str, ending: str) -> str:
    """Переносит на имя падежное окончание, с которым модель поставила имя-носитель.

    Мужские носители склоняются как «Антон» (-а, -у, -ом, -е), женские — как «Алина»
    (-ы, -е, -у, -ой). Несклоняемые имена (женские на согласный, имена на гласный)
    остаются в начальной форме.
    """
    last = name[-1].lower()
    if gender == "m":
        if ending in ("", "нулевое"):
            return name
        if last == "й":
            return name[:-1] + {"а": "я", "у": "ю", "ом": "ем", "е": "е"}[ending]
        if last in "бвгджзклмнпрстфхцчшщ":
            if ending == "ом" and last in _HUSHING:
                return name + "ем"
            return name + ending
        return name
    # женские имена
    if ending in ("", "а"):
        return name
    if name.lower().endswith("ия"):
        return name[:-2] + {"ы": "ии", "е": "ии", "у": "ию", "ой": "ией", "ою": "иею"}[ending]
    if last == "а":
        stem, before = name[:-1], name[-2].lower()
        if ending == "ы" and before in "гкхжчшщ":
            return stem + "и"
        if ending in ("ой", "ою") and before in _HUSHING:
            return stem + ("ей" if ending == "ой" else "ею")
        return stem + ending
    if last == "я":
        return name[:-1] + {"ы": "и", "е": "е", "у": "ю", "ой": "ей", "ою": "ею"}[ending]
    return name  # Жулдыз, Айгуль, Сауле — не склоняются
