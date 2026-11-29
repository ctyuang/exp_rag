from __future__ import annotations
import unicodedata
from collections import Counter
from ..encoders import tokenize

def normalize_answer(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(c for c in text if not unicodedata.category(c).startswith("P")).split())


def answer_metrics(answer: str, references: tuple[str, ...]) -> dict[str, float | None]:
    if not references:
        return {"answer_exact_match": None, "answer_token_f1": None}
    prediction = Counter(tokenize(normalize_answer(answer)))
    f1s = []
    for reference in references:
        target = Counter(tokenize(normalize_answer(reference)))
        overlap = sum((prediction & target).values())
        denominator = sum(prediction.values()) + sum(target.values())
        f1s.append(2*overlap/denominator if denominator else float(not prediction and not target))
    return {
        "answer_exact_match": float(any(normalize_answer(answer) == normalize_answer(r) for r in references)),
        "answer_token_f1": max(f1s),
    }
