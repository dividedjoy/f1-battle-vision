"""L3 Molecule: a model's battle measurement scored against a ground-truth table (telemetry)."""
from atoms.compare_with_ground_truth import compare_with_ground_truth


def evaluate_against_truth(pred, truth):
    """Score one model's prediction against a ground-truth table (see compare_with_ground_truth)."""
    return compare_with_ground_truth(pred, truth)
