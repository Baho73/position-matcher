#!/usr/bin/env python3
"""Сопоставление наименований должностей с классификатором.

Запуск:  python match_positions.py
Читает  data/classifier.csv, data/raw_positions.csv, data/labeled_sample.csv,
пишет   results.csv и печатает метрику качества на размеченной выборке.

Зависимости: только стандартная библиотека Python 3.10+ (difflib, csv, re).
"""
from __future__ import annotations

import csv
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
RESULTS_PATH = Path(__file__).parent / "results.csv"

NO_MATCH = "НЕТ СООТВЕТСТВИЯ"

# ---------------------------------------------------------------------------
# Пороги принятия решения (обоснование — в README.md, раздел «Пороги»)
# ---------------------------------------------------------------------------
MATCH_THRESHOLD = 0.80   # ниже — считаем, что соответствия нет
REVIEW_HIGH = 0.85       # сопоставили, но score < 0.85 -> на ручную проверку
REVIEW_LOW = 0.60        # не сопоставили, но score >= 0.60 -> на ручную проверку
MARGIN_THRESHOLD = 0.05  # отрыв от второго кандидата меньше 0.05 -> на проверку

# ---------------------------------------------------------------------------
# Нормализация
# ---------------------------------------------------------------------------

# статусные пометки, не влияющие на должность
RE_STATUS = re.compile(r"\(\s*(осн|совм|вахта|внеш|внутр)\.?\s*\)")
# разряды и категории: «5 разряда», «1 КАТЕГОРИИ» и т.п.
RE_GRADE = re.compile(r"\b\d+\s*-?\s*(разряд\w*|категор\w*)")
# юрлица: ООО "СтройМонтаж", АО «МостСтрой» и просто кавычки с содержимым
RE_ORG_QUOTED = re.compile(r"(ооо|ао|зао|оао|пао|ип)?\s*[\"«„][^\"»“”]*[\"»“”]")
RE_TOKEN = re.compile(r"[а-яa-z0-9]+")

# токены-сокращения -> полная форма (после токенизации)
ABBREVIATIONS: dict[str, str] = {
    "маш": "машинист",
    "нач": "начальник",
    "мех": "механического",
    "руч": "ручного",
    "строит": "строительных",
    "металлоконстр": "металлоконструкций",
    "констр": "конструкций",
    "сантех": "санитарно технических",
    "технолог": "технологических",
    "автомоб": "автомобильного",
    "эл": "электро",
    "эгс": "электрогазосварщик",
}

# служебные токены, которые выбрасываем
DROP_TOKENS = {"ооо", "ао", "зао", "оао", "пао", "ип"}


def normalize(name: str) -> str:
    """Приводит наименование к канонической форме для сравнения."""
    s = name.strip().lower().replace("ё", "е")
    s = RE_ORG_QUOTED.sub(" ", s)
    s = RE_STATUS.sub(" ", s)
    s = RE_GRADE.sub(" ", s)
    tokens: list[str] = []
    for tok in RE_TOKEN.findall(s):
        if tok in DROP_TOKENS:
            continue
        expansion = ABBREVIATIONS.get(tok, tok)
        tokens.extend(expansion.split())
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Синонимы предметной области: код -> список альтернативных формулировок.
# Каждый alias проходит ту же нормализацию, что и входные данные.
# ---------------------------------------------------------------------------
ALIASES: dict[str, list[str]] = {
    "КЛС-020": ["сварщик эгс", "эл.газосварщик", "газоэлектросварщик"],
    "КЛС-025": [
        "машинист автокрана",
        "оператор автокрана",
        "крановщик автокрана",
        "крановщик крана автомобильного",
    ],
    "КЛС-026": [
        "машинист крана башенного",
        "крановщик башенного крана",
        "оператор башенного крана",
    ],
    "КЛС-027": ["машинист крана гусеничного", "крановщик гусеничного крана"],
    "КЛС-028": ["оператор экскаватора", "экскаваторщик"],
    "КЛС-029": ["бульдозерист"],
    "КЛС-030": ["грейдерист"],
    "КЛС-031": ["машинист дорожного катка"],
    "КЛС-035": ["шофер", "шофер автомобиля", "водитель"],
    "КЛС-036": ["шофер самосвала"],
    "КЛС-039": ["рабочий подсобный", "разнорабочий"],
    "КЛС-043": ["инженер пто"],
    "КЛС-045": ["специалист по сметам", "инженер сметчик"],
    "КЛС-046": ["производитель работ", "прораб производитель работ"],
    "КЛС-047": [
        "мастер смр",
        "мастер стройучастка",
        "мастер строительного участка",
        "мастер участка",
    ],
    "КЛС-048": ["нач. участка"],
}


# ---------------------------------------------------------------------------
# Скоринг
# ---------------------------------------------------------------------------

def similarity(a: str, b: str) -> float:
    """Похожесть двух нормализованных строк: 0..1.

    Максимум из посимвольного сравнения и сравнения с сортировкой токенов
    (второе снимает влияние порядка слов: «машинист крана башенного»).
    """
    direct = SequenceMatcher(None, a, b).ratio()
    sa = " ".join(sorted(a.split()))
    sb = " ".join(sorted(b.split()))
    token_sort = SequenceMatcher(None, sa, sb).ratio()
    return max(direct, token_sort)


class Matcher:
    """Сопоставляет произвольное наименование с классификатором."""

    def __init__(self, classifier: list[tuple[str, str]]):
        # кандидаты: (нормализованная строка, код, каноническое имя)
        self.canonical = dict(classifier)
        self.candidates: list[tuple[str, str]] = []
        for code, name in classifier:
            self.candidates.append((normalize(name), code))
            for alias in ALIASES.get(code, []):
                self.candidates.append((normalize(alias), code))

    def match(self, raw_name: str) -> dict:
        """Возвращает решение по одному наименованию."""
        query = normalize(raw_name)
        best_by_code: dict[str, float] = {}
        for cand_norm, code in self.candidates:
            score = 1.0 if cand_norm == query else similarity(query, cand_norm)
            if score > best_by_code.get(code, 0.0):
                best_by_code[code] = score

        ranked = sorted(best_by_code.items(), key=lambda kv: kv[1], reverse=True)
        best_code, best_score = ranked[0]
        margin = best_score - ranked[1][1] if len(ranked) > 1 else 1.0

        matched = best_score >= MATCH_THRESHOLD
        needs_review = (
            (matched and best_score < REVIEW_HIGH)
            or (not matched and best_score >= REVIEW_LOW)
            or (matched and margin < MARGIN_THRESHOLD)
        )
        return {
            "code": best_code if matched else NO_MATCH,
            "name": self.canonical[best_code] if matched else "",
            "confidence": round(best_score, 3),
            "needs_review": needs_review,
        }


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def run() -> None:
    classifier_rows = read_csv(DATA_DIR / "classifier.csv")
    classifier = [
        (r["Код"], r["Наименование должности по классификатору"])
        for r in classifier_rows
    ]
    matcher = Matcher(classifier)

    raw_rows = read_csv(DATA_DIR / "raw_positions.csv")
    results = []
    for row in raw_rows:
        decision = matcher.match(row["Исходное наименование должности"])
        results.append(
            {
                "id": row["id"],
                "Исходное наименование должности": row[
                    "Исходное наименование должности"
                ],
                "Код": decision["code"],
                "Наименование по классификатору": decision["name"],
                "Уверенность": decision["confidence"],
                "Требует проверки": "да" if decision["needs_review"] else "нет",
            }
        )

    with open(RESULTS_PATH, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()), delimiter=";")
        writer.writeheader()
        writer.writerows(results)

    flagged = sum(1 for r in results if r["Требует проверки"] == "да")
    no_match = sum(1 for r in results if r["Код"] == NO_MATCH)
    print(f"Обработано записей: {len(results)}")
    print(f"Сопоставлено: {len(results) - no_match}, без соответствия: {no_match}")
    print(f"Помечено на ручную проверку: {flagged}")
    print(f"Результат: {RESULTS_PATH.name}")

    evaluate(matcher)


def evaluate(matcher: Matcher) -> None:
    """Точность на размеченной выборке labeled_sample.csv."""
    labeled_path = DATA_DIR / "labeled_sample.csv"
    if not labeled_path.exists():
        return
    labeled = read_csv(labeled_path)
    correct = 0
    errors = []
    for row in labeled:
        decision = matcher.match(row["Исходное наименование должности"])
        expected = row["Правильный код"]
        if decision["code"] == expected:
            correct += 1
        else:
            errors.append((row["id"], row["Исходное наименование должности"],
                           expected, decision["code"], decision["confidence"]))

    total = len(labeled)
    print(f"\nОценка на размеченной выборке: {correct}/{total} "
          f"(точность {correct / total:.1%})")
    for err in errors:
        print("  ОШИБКА id=%s %r: ожидалось %s, получено %s (score=%.3f)" % err)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run()
