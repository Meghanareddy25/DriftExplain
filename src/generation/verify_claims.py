
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

EVIDENCE_PATH = ROOT / "reports/evidence_package.json"

EXPLANATION_PATH = (
    ROOT / "reports/gemini_explanations/sudden_drift_batch_06.txt"
)

OUTPUT_PATH = (
    ROOT
    / "reports/gemini_explanations/"
    / "sudden_drift_batch_06_verification.json"
)

REL_TOL = 1e-8


# ============================================================
# GENERAL UTILITIES
# ============================================================

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def section(text, start_heading, end_heading):
    start = text.find(start_heading)

    if start == -1:
        return ""

    end = text.find(end_heading, start + len(start_heading))

    if end == -1:
        end = len(text)

    return text[start:end]


def extract_numbers(text):
    pattern = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
    return [
        float(value)
        for value in re.findall(pattern, text)
    ]


def extract_explicit_psi_value(text):
    """
    Extract a PSI number only when it is explicitly associated
    with the PSI label.
    """

    number = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"

    patterns = [
        rf"\bPSI\b\s*(?:value\s*)?(?:of|=|:)?\s*({number})",
        rf"({number})\s*\bPSI\b"
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:
            return float(match.group(1))

    return None

def matches(expected, actual):
    if expected == 0:
        return abs(actual) <= 1e-15

    return abs(expected - actual) <= abs(expected) * REL_TOL


def record(
    results,
    claim,
    status,
    expected=None,
    observed=None,
    note=None
):
    results.append({
        "claim": claim,
        "expected": expected,
        "observed": observed,
        "status": status,
        "note": note
    })


def check_number(results, claim, expected, context):
    numbers = extract_numbers(context)

    observed = next(
        (
            number
            for number in numbers
            if matches(expected, number)
        ),
        None
    )

    if observed is not None:
        record(
            results,
            claim,
            "PASS",
            expected,
            observed
        )
    else:
        record(
            results,
            claim,
            "FAIL",
            expected,
            numbers,
            "Expected numerical value not found in the relevant context."
        )


# ============================================================
# TEXT NORMALIZATION AND TABLE MATCHING
# ============================================================

def normalize_label(value):
    """
    Normalize labels so that:
    ROC AUC, ROC-AUC and roc_auc
    are treated as equivalent.
    """
    return re.sub(
        r"[^a-z0-9]",
        "",
        value.lower()
    )


def table_row(section_text, feature_or_metric):
    """
    Find a Markdown table row using its first column.
    """

    target = normalize_label(feature_or_metric)

    for line in section_text.splitlines():

        line = line.strip()

        if not line.startswith("|"):
            continue

        cells = [
            cell.strip()
            for cell in line.strip("|").split("|")
        ]

        if not cells:
            continue

        if normalize_label(cells[0]) == target:
            return line

    return ""


def feature_paragraphs(section_text, feature):
    """
    Find paragraphs explicitly mentioning a feature.
    """

    paragraphs = re.split(
        r"\n\s*\n",
        section_text
    )

    found = []

    pattern = (
        r"(?<![A-Za-z0-9_-])"
        + re.escape(feature)
        + r"(?![A-Za-z0-9_-])"
    )

    for paragraph in paragraphs:

        if re.search(
            pattern,
            paragraph,
            re.IGNORECASE
        ):
            found.append(paragraph)

    return "\n".join(found)


def feature_lines(section_text, feature):
    """
    Find only lines that explicitly mention a feature.

    This avoids matching generic PSI statements that
    do not actually contain feature-specific values.
    """

    pattern = (
        r"(?<![A-Za-z0-9_-])"
        + re.escape(feature)
        + r"(?![A-Za-z0-9_-])"
    )

    found = []

    for line in section_text.splitlines():

        if re.search(
            pattern,
            line,
            re.IGNORECASE
        ):
            found.append(line)

    return "\n".join(found)


# ============================================================
# DRIFT CLAIM VERIFICATION
# ============================================================

def check_feature_drift(batch, drift_section, results):

    for item in batch["feature_evidence"]:

        feature = item["feature"]
        drift = item["drift"]

        row = table_row(
            drift_section,
            feature
        )

        # Prefer an exact table row.
        # Otherwise use feature-specific narrative lines.
        context = row or feature_lines(
            drift_section,
            feature
        )

        if drift["drift_detected"]:

            # ------------------------------------------------
            # DETECTED FEATURE
            # ------------------------------------------------

            if not context:

                record(
                    results,
                    f"{feature}: detected drift claim",
                    "FAIL",
                    True,
                    None,
                    "Detected feature is missing from the drift findings."
                )

                continue

            record(
                results,
                f"{feature}: detected drift claim",
                "PASS",
                True,
                True
            )

            fields = [
                (
                    "raw p-value",
                    "p_value",
                    ("raw", "p-value")
                ),
                (
                    "adjusted p-value",
                    "adjusted_p_value",
                    ("adjusted", "p-value")
                ),
                (
                    "PSI",
                    "psi",
                    ("psi",)
                )
            ]

            for label, key, keywords in fields:

                if row:

                    check_number(
                        results,
                        f"{feature}: {label}",
                        drift[key],
                        row
                    )

                else:

                    lower = context.lower()

                    if all(
                        word in lower
                        for word in keywords
                    ):

                        check_number(
                            results,
                            f"{feature}: {label}",
                            drift[key],
                            context
                        )

                    else:

                        record(
                            results,
                            f"{feature}: {label}",
                            "NOT_EVALUATED",
                            drift[key],
                            None,
                            "The explanation does not explicitly state this value."
                        )

            # Verify statistical test identification.
            if row:

                test_name = drift["test_name"].lower()

                accepted = (
                    ["ks", "kolmogorov-smirnov"]
                    if test_name == "ks"
                    else ["chi-square", "chi square"]
                )

                if any(
                    name in row.lower()
                    for name in accepted
                ):

                    record(
                        results,
                        f"{feature}: test identification",
                        "PASS",
                        drift["test_name"],
                        drift["test_name"]
                    )

                else:

                    record(
                        results,
                        f"{feature}: test identification",
                        "FAIL",
                        drift["test_name"],
                        row,
                        "Expected statistical test name was not found."
                    )

            else:

                record(
                    results,
                    f"{feature}: test identification",
                    "NOT_EVALUATED",
                    drift["test_name"],
                    None,
                    "No feature-specific table row was available."
                )

        else:

            # ------------------------------------------------
            # NON-DRIFTED FEATURE
            # ------------------------------------------------

            if not context:

                for label in [
                    "raw p-value",
                    "adjusted p-value",
                    "PSI",
                    "test identification"
                ]:

                    record(
                        results,
                        f"{feature}: {label}",
                        "NOT_EVALUATED",
                        None,
                        None,
                        "No feature-specific numerical claim was found."
                    )

                continue

            lower = context.lower()

            fields = [
                (
                    "raw p-value",
                    "p_value",
                    ("raw", "p-value")
                ),
                (
                    "adjusted p-value",
                    "adjusted_p_value",
                    ("adjusted", "p-value")
                ),
                (
                    "PSI",
                    "psi",
                    ("psi",)
                )
            ]

            
            for label, key, keywords in fields:

                if label == "PSI":

                    observed_psi = extract_explicit_psi_value(context)

                    if observed_psi is None:
                        record(
                            results,
                            f"{feature}: {label}",
                            "NOT_EVALUATED",
                            drift[key],
                            None,
                            "No explicit feature-specific numerical PSI value was stated."
                        )
                    elif matches(drift[key], observed_psi):
                        record(
                            results,
                            f"{feature}: {label}",
                            "PASS",
                            drift[key],
                            observed_psi
                        )
                    else:
                        record(
                            results,
                            f"{feature}: {label}",
                            "FAIL",
                            drift[key],
                            observed_psi,
                            "Explicit feature-specific PSI value does not match the evidence."
                        )

                elif all(word in lower for word in keywords):

                    check_number(
                        results,
                        f"{feature}: {label}",
                        drift[key],
                        context
                    )

                else:

                    record(
                        results,
                        f"{feature}: {label}",
                        "NOT_EVALUATED",
                        drift[key],
                        None,
                        "No explicit feature-specific numerical claim was made."
                    )

# ============================================================
# SHAP VERIFICATION
# ============================================================

def check_shap(batch, shap_section, results):

    for item in batch["feature_evidence"]:

        feature = item["feature"]
        shap = item.get("shap")

        if not shap:
            continue

        row = table_row(
            shap_section,
            feature
        )

        if not row:

            record(
                results,
                f"{feature}: SHAP table row",
                "FAIL",
                "Feature row expected",
                None,
                "Feature was missing from the SHAP table."
            )

            continue

        record(
            results,
            f"{feature}: SHAP table row",
            "PASS",
            "Feature row expected",
            "Feature row found"
        )

        fields = [
            (
                "reference SHAP",
                "reference_mean_absolute_shap"
            ),
            (
                "batch SHAP",
                "batch_mean_absolute_shap"
            ),
            (
                "SHAP change",
                "absolute_change"
            )
        ]

        for label, key in fields:

            check_number(
                results,
                f"{feature}: {label}",
                shap[key],
                row
            )


# ============================================================
# MODEL PERFORMANCE VERIFICATION
# ============================================================

def check_performance(
    batch,
    performance_section,
    control_section,
    results
):

    aliases = {
        "accuracy": ["accuracy"],
        "precision": ["precision"],
        "recall": ["recall"],
        "f1_score": ["f1-score", "f1 score", "f1_score"],
        "roc_auc": ["roc auc", "roc-auc", "roc_auc"]
    }

    # --------------------------------------------------------
    # Section 4: Batch performance metrics
    # --------------------------------------------------------

    for metric, expected in batch["performance"]["metrics"].items():

        metric_aliases = aliases.get(
            metric,
            [metric.lower()]
        )

        lines = [
            line
            for line in performance_section.splitlines()
            if any(
                alias in line.lower()
                for alias in metric_aliases
            )
        ]

        context = "\n".join(lines)

        if context:

            check_number(
                results,
                f"Performance: {metric}",
                expected,
                context
            )

        else:

            record(
                results,
                f"Performance: {metric}",
                "FAIL",
                expected,
                None,
                "Required metric was not found in Section 4."
            )

    # --------------------------------------------------------
    # Section 5: Matched control comparison
    # --------------------------------------------------------

    comparisons = batch["performance"]["matched_control_comparison"]

    for metric, values in comparisons.items():

        row = table_row(
            control_section,
            metric
        )

        if not row:

            record(
                results,
                f"Control comparison: {metric}",
                "FAIL",
                values,
                None,
                "Metric row missing from Section 5."
            )

            continue

        for field, expected in values.items():

            check_number(
                results,
                f"Control comparison: {metric}: {field}",
                expected,
                row
            )


# ============================================================
# SCIENTIFIC LIMITATION CHECKS
# ============================================================

def check_phrase(
    results,
    explanation,
    claim,
    accepted_phrases
):

    matched = next(
        (
            phrase
            for phrase in accepted_phrases
            if phrase.lower() in explanation.lower()
        ),
        None
    )

    record(
        results,
        claim,
        "PASS" if matched else "FAIL",
        accepted_phrases,
        matched,
        None if matched else "Expected limitation statement was not found."
    )


# ============================================================
# MANUAL SEMANTIC REVIEW
# ============================================================

def audit_manual_review(explanation):

    flags = []

    lower = explanation.lower()

    # Precision / recall interpretation
    if (
        "false-positive and false-negative rates" in lower
        or "false positive and false negative rates" in lower
        or "precision and recall are false" in lower
    ):

        flags.append({
            "issue": "Potentially incorrect metric interpretation",
            "evidence": (
                "Precision and recall appear to be described as "
                "false-positive and false-negative rates."
            ),
            "recommendation": (
                "Correct the interpretation. Precision and recall "
                "are not themselves FPR and FNR."
            )
        })

    # Unsupported discriminative-capacity statement
    if "retains overall discriminative capacity" in lower:

        flags.append({
            "issue": "Potentially unsupported performance conclusion",
            "evidence": (
                "The explanation claims that the model retains "
                "overall discriminative capacity."
            ),
            "recommendation": (
                "Qualify the statement or support it with an explicit "
                "baseline comparison and a defined criterion."
            )
        })

    # SHAP sample-size limitation
    shap_mentions = [
        match.start()
        for match in re.finditer(
            "shap",
            explanation,
            re.IGNORECASE
        )
    ]

    mentions_sample_size = any(
        re.search(
            r"\b50\b",
            explanation[
                max(0, position - 150):
                position + 250
            ]
        )
        for position in shap_mentions
    )

    if not mentions_sample_size:

        flags.append({
            "issue": "SHAP sample-size limitation omitted",
            "evidence": (
                "The explanation does not connect SHAP results "
                "to the 50-reference / 50-per-batch sample size."
            ),
            "recommendation": (
                "Disclose that SHAP comparisons use 50 reference "
                "and 50 batch samples."
            )
        })

    return flags


# ============================================================
# MAIN
# ============================================================

def main():

    print("LOADING EVIDENCE AND EXPLANATION")
    print("=" * 65)

    if not EVIDENCE_PATH.exists():
        raise FileNotFoundError(
            f"Evidence file not found: {EVIDENCE_PATH}"
        )

    if not EXPLANATION_PATH.exists():
        raise FileNotFoundError(
            f"Explanation file not found: {EXPLANATION_PATH}"
        )

    evidence = load_json(EVIDENCE_PATH)

    explanation = EXPLANATION_PATH.read_text(
        encoding="utf-8"
    )

    batch = next(
        (
            item
            for item in evidence["batch_evidence"]
            if item["scenario"] == "sudden_drift"
            and item["batch"] == 6
        ),
        None
    )

    if batch is None:
        raise ValueError(
            "sudden_drift batch 6 was not found in the evidence package."
        )

    # --------------------------------------------------------
    # Extract explanation sections
    # --------------------------------------------------------

    drift_section = section(
        explanation,
        "### 2. Drift Detection Findings",
        "### 3. Feature-Level SHAP Analysis"
    )

    shap_section = section(
        explanation,
        "### 3. Feature-Level SHAP Analysis",
        "### 4. Model Performance Analysis"
    )

    performance_section = section(
        explanation,
        "### 4. Model Performance Analysis",
        "### 5. Matched Control Comparison"
    )

    control_section = section(
        explanation,
        "### 5. Matched Control Comparison",
        "### 6. Interpretation and Limitations"
    )

    if not all([
        drift_section,
        shap_section,
        performance_section,
        control_section
    ]):

        raise ValueError(
            "One or more expected explanation sections could not be found. "
            "Check the Markdown headings in the Gemini explanation."
        )

    # --------------------------------------------------------
    # Run verification
    # --------------------------------------------------------

    results = []

    print("RUNNING CLAIM-LEVEL VERIFICATION")
    print("=" * 65)

    check_feature_drift(
        batch,
        drift_section,
        results
    )

    check_shap(
        batch,
        shap_section,
        results
    )

    check_performance(
        batch,
        performance_section,
        control_section,
        results
    )

    check_phrase(
        results,
        explanation,
        "SHAP is not a statistical drift detector",
        [
            "they do not serve as statistical drift detectors",
            "not a statistical drift detector",
            "does not measure statistical drift"
        ]
    )

    check_phrase(
        results,
        explanation,
        "Causality limitation",
        [
            "does not establish a causal",
            "do not establish causality",
            "does not substantiate causality"
        ]
    )

    check_phrase(
        results,
        explanation,
        "Synthetic covariate-shift limitation",
        [
            "covariate-shift stress test",
            "synthetic covariate shift"
        ]
    )

    check_phrase(
        results,
        explanation,
        "Matched control mentioned",
        [
            "matched no-drift control",
            "matched control batch",
            "no-drift control batch"
        ]
    )

    # --------------------------------------------------------
    # Calculate verification summary
    # --------------------------------------------------------

    passed = sum(
        item["status"] == "PASS"
        for item in results
    )

    failed = sum(
        item["status"] == "FAIL"
        for item in results
    )

    skipped = sum(
        item["status"] == "NOT_EVALUATED"
        for item in results
    )

    evaluated = passed + failed

    score = (
        passed / evaluated * 100
        if evaluated
        else 0
    )

    coverage = (
        evaluated / len(results) * 100
        if results
        else 0
    )

    manual_flags = audit_manual_review(
        explanation
    )

    # --------------------------------------------------------
    # Build verification report
    # --------------------------------------------------------

    report = {
        "scenario": "sudden_drift",
        "batch": 6,
        "method": (
            "Section-aware claim-level rule-based verification"
        ),
        "summary": {
            "total_checks": len(results),
            "passed": passed,
            "failed": failed,
            "not_evaluated": skipped,
            "evaluated_claim_score_percent": round(score, 2),
            "evaluation_coverage_percent": round(coverage, 2)
        },
        "results": results,
        "manual_review_flags": manual_flags,
        "limitations": [
            "Numerical matching does not prove semantic correctness.",
            "Rule-based checks cannot identify every unsupported statement.",
            "Manual review is required for contextual and scientific validity."
        ]
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # Terminal output
    # --------------------------------------------------------

    print("\nVERIFICATION SUMMARY")
    print("=" * 65)

    print(f"Total checks: {len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Not evaluated: {skipped}")

    print(
        f"Evaluated claim score: {score:.2f}%"
    )

    print(
        f"Evaluation coverage: {coverage:.2f}%"
    )

    if failed:

        print("\nFAILED CHECKS:")

        for item in results:

            if item["status"] == "FAIL":
                print("-", item["claim"])

    if manual_flags:

        print("\nMANUAL REVIEW FLAGS:")

        for flag in manual_flags:
            print("-", flag["issue"])

    else:

        print("\nNo predefined manual-review patterns detected.")

    print("\nReport saved:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
