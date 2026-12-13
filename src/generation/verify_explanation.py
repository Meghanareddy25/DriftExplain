
import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVIDENCE_PATH = PROJECT_ROOT / "reports" / "evidence_package.json"

EXPLANATION_PATH = (
    PROJECT_ROOT
    / "reports"
    / "gemini_explanations"
    / "sudden_drift_batch_06.txt"
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_numbers(text):
    pattern = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
    return [float(value) for value in re.findall(pattern, text)]


def number_present(expected, generated_numbers, tolerance=1e-8):
    for actual in generated_numbers:
        if abs(expected - actual) <= tolerance * max(
            abs(expected), 1e-12
        ):
            return True

    return False


def main():
    evidence = load_json(EVIDENCE_PATH)

    batch = next(
        item for item in evidence["batch_evidence"]
        if item["scenario"] == "sudden_drift"
        and item["batch"] == 6
    )

    explanation = EXPLANATION_PATH.read_text(
        encoding="utf-8"
    )

    generated_numbers = extract_numbers(explanation)

    print("EXPLANATION VERIFICATION")
    print("=" * 65)

    # Check detected features.
    print("\n1. DETECTED FEATURE CHECK")

    for feature in batch["detected_features"]:
        found = feature.lower() in explanation.lower()

        print(
            f"{feature}: "
            f"{'PASS' if found else 'FAIL'}"
        )

    # Check key statistical values.
    print("\n2. DRIFT NUMERICAL CHECK")

    for item in batch["feature_evidence"]:
        if not item["drift"]["drift_detected"]:
            continue

        feature = item["feature"]
        expected_p = item["drift"]["p_value"]
        expected_psi = item["drift"]["psi"]

        p_pass = number_present(
            expected_p, generated_numbers
        )

        psi_pass = number_present(
            expected_psi, generated_numbers
        )

        print(
            f"{feature} | p-value: "
            f"{'PASS' if p_pass else 'FAIL'}"
        )

        print(
            f"{feature} | PSI: "
            f"{'PASS' if psi_pass else 'FAIL'}"
        )

    # Check performance values.
    print("\n3. PERFORMANCE NUMERICAL CHECK")

    metrics = batch["performance"]["metrics"]

    for metric, expected in metrics.items():
        passed = number_present(
            expected, generated_numbers
        )

        print(
            f"{metric}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    # Check important methodological statements.
    print("\n4. METHODOLOGICAL CHECKS")

    checks = {
        "SHAP limitation": [
            "not a statistical drift detector",
            "do not serve as statistical drift detectors",
            "does not measure statistical drift",
            "not a measure of statistical drift"
        ],

        "Causality limitation": [
            "does not establish a causal",
            "do not establish causality"
        ],

        "Synthetic covariate shift": [
            "covariate-shift stress test"
        ],

        "Matched control": [
            "no-drift control"
        ]
    }

    for name, phrases in checks.items():
        passed = any(
            phrase.lower() in explanation.lower()
            for phrase in phrases
        )

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print("\nVERIFICATION FINISHED")
    print("=" * 65)
    print(
        "Note: This is an initial rule-based verification, "
        "not a complete assessment of factual correctness."
    )


if __name__ == "__main__":
    main()
