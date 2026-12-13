
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVIDENCE_PATH = PROJECT_ROOT / "reports" / "evidence_package.json"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "generated_prompts"


def load_evidence():
    """Load the validated experimental evidence package."""

    if not EVIDENCE_PATH.exists():
        raise FileNotFoundError(
            f"Evidence package not found: {EVIDENCE_PATH}"
        )

    with open(EVIDENCE_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def select_batch(evidence, scenario, batch_number):
    """Select one scenario and batch from the evidence package."""

    records = evidence["batch_evidence"]

    matches = [
        record
        for record in records
        if record["scenario"] == scenario
        and record["batch"] == batch_number
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one record for "
            f"{scenario}, batch {batch_number}. "
            f"Found: {len(matches)}"
        )

    return matches[0]


def build_prompt(evidence, batch):
    """Construct an evidence-grounded explanation prompt."""

    project = evidence["project"]
    methodology = evidence["evidence_methodology"]

    feature_results = []

    for item in batch["feature_evidence"]:
        drift = item["drift"]

        shap = item.get("shap")

        feature_data = {
            "feature": item["feature"],
            "drift_test": drift["test_name"],
            "p_value": drift["p_value"],
            "adjusted_p_value": drift["adjusted_p_value"],
            "psi": drift["psi"],
            "statistical_drift": drift["statistical_drift"],
            "psi_drift": drift["psi_drift"],
            "drift_detected": drift["drift_detected"],
            "psi_severity": drift["psi_severity"],
            "shap": shap
        }

        feature_results.append(feature_data)

    performance = batch["performance"]

    evidence_payload = {
        "project": project,
        "methodology": methodology,
        "experiment": {
            "scenario": batch["scenario"],
            "batch": batch["batch"],
            "records": performance["records"],
            "total_features": batch["feature_count"],
            "detected_feature_count": batch["detected_feature_count"],
            "detected_features": batch["detected_features"],
            "features": feature_results,
            "performance_metrics": performance["metrics"],
            "matched_control_comparison":
                performance["matched_control_comparison"],
            "interpretation_constraints":
                batch["interpretation_constraints"]
        }
    }

    prompt = f"""
You are an expert machine learning monitoring researcher.

Your task is to generate a scientifically accurate explanation
of the experimental evidence supplied below.

IMPORTANT:
The supplied JSON is the only source of experimental facts.
Do not invent, estimate, or modify numerical values.

PROJECT CONTEXT:
{project["title"]}

Dataset: {project["dataset"]}
Baseline model: {project["baseline_model"]}
Positive class: {project["positive_class"]}

EXPERIMENTAL EVIDENCE:
{json.dumps(evidence_payload, indent=2, allow_nan=False)}

INSTRUCTIONS:

1. Summarize the detected drift status for this batch.

2. Identify the features for which drift was detected.
   Explain the statistical evidence using the supplied test
   results, adjusted p-values, and PSI values.

3. Distinguish statistical drift detection from PSI severity.
   Do not describe a feature as statistically significant
   solely because of its PSI value.

4. Discuss SHAP results only as changes in average absolute
   model attribution.
   SHAP is not a statistical drift detector and does not
   establish causality.

5. Analyze model performance using the supplied metrics.

6. Compare sudden-drift performance with its matched
   no-drift control using the supplied percentage-point
   differences.

7. Do not claim that drift caused performance changes.
   Describe observed associations and differences only.

8. Explicitly acknowledge the synthetic covariate-shift
   nature of the experiment and its limitations.

9. Do not invent feature-level explanations, category
   distributions, business impacts, or causal mechanisms
   that are absent from the evidence.

10. If evidence is insufficient to support a conclusion,
    state that limitation clearly.

OUTPUT FORMAT:

Use the following headings:

1. Experimental Overview
2. Drift Detection Findings
3. Feature-Level SHAP Analysis
4. Model Performance Analysis
5. Matched Control Comparison
6. Interpretation and Limitations

Write in formal academic language suitable for an IEEE
research paper.

Avoid unnecessary repetition. Maintain numerical accuracy.
"""

    return prompt


def save_prompt(prompt, scenario, batch_number):
    """Save the generated prompt for inspection."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    filename = f"{scenario}_batch_{batch_number:02d}.txt"

    output_path = OUTPUT_DIR / filename

    with open(output_path, "w", encoding="utf-8") as file:
        file.write(prompt)

    return output_path


def main():
    scenario = "sudden_drift"
    batch_number = 6

    print("LOADING EXPERIMENTAL EVIDENCE")
    print("=" * 60)

    evidence = load_evidence()

    print(f"Evidence records: {len(evidence['batch_evidence'])}")

    batch = select_batch(
        evidence,
        scenario,
        batch_number
    )

    print(f"Selected scenario: {scenario}")
    print(f"Selected batch: {batch_number}")
    print(
        f"Detected features: "
        f"{batch['detected_features']}"
    )

    prompt = build_prompt(evidence, batch)

    output_path = save_prompt(
        prompt,
        scenario,
        batch_number
    )

    print("\nPROMPT GENERATION SUCCESSFUL")
    print("=" * 60)
    print(f"Prompt length: {len(prompt)} characters")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
