ALLOWED_SEVERITIES = frozenset({"P1", "P2", "P3", "P4"})


def _normalize(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def check_severity(gold, pred) -> float:
    predicted = _normalize(getattr(pred, "severity", None)).upper()
    expected = _normalize(getattr(gold, "severity", None)).upper()
    if predicted not in ALLOWED_SEVERITIES:
        return 0.0
    return 1.0 if predicted == expected else 0.0


def check_service(gold, pred) -> float:
    predicted = _normalize(getattr(pred, "service", None))
    expected = _normalize(getattr(gold, "service", None))
    return 1.0 if predicted and predicted == expected else 0.0


def overall_score(gold, pred, trace=None) -> float:
    return 0.5 * check_severity(gold, pred) + 0.5 * check_service(gold, pred)
