"""Heuristic severity scoring. Weights/thresholds are starting points: calibrate with the
road agency (e.g. against PCI/SDI survey values) before relying on them for budgeting."""

CLASS_INFO = {
    "D00": {"name": "Retak memanjang", "weight": 1.0},
    "D10": {"name": "Retak melintang", "weight": 1.2},
    "D20": {"name": "Retak buaya", "weight": 2.0},
    "D40": {"name": "Lubang", "weight": 3.0},
}
LEVELS = [(1.5, "Ringan"), (4.0, "Sedang"), (float("inf"), "Berat")]
NO_DAMAGE = "Tidak terdeteksi"


def level_for(score):
    if score <= 0:
        return NO_DAMAGE
    for limit, name in LEVELS:
        if score < limit:
            return name


def score_detections(dets):
    """Each detection: weight * confidence * (1 + size factor), size factor in [0, 1]
    (a box covering >=10% of the photo counts double). Returns (score, level, counts)."""
    total, counts = 0.0, {}
    for d in dets:
        w = CLASS_INFO[d["cls"]]["weight"]
        size = min(d["area_ratio"] / 0.10, 1.0)
        total += w * d["conf"] * (1 + size)
        counts[d["cls"]] = counts.get(d["cls"], 0) + 1
    total = round(total, 2)
    return total, level_for(total), counts


def priority_score(max_score, n_reports):
    """Worse damage and more independent reports of the same spot => higher priority."""
    return round(max_score * (1 + 0.25 * min(max(n_reports - 1, 0), 8)), 2)
