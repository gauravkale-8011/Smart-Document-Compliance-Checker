from typing import List, Dict, Any

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


class ComplianceEvaluator:
    """
    Evaluate compliance classification performance
    using manually labelled ground-truth results.
    """

    VALID_STATUSES = [
        "Compliant",
        "Potentially Non-Compliant",
        "Missing Information",
        "Not Applicable",
        "Requires Manual Review"
    ]

    def __init__(self):

        self.labels = self.VALID_STATUSES.copy()

    # ==================================================
    # VALIDATE TEST CASES
    # ==================================================

    def validate_test_cases(
        self,
        test_cases: List[Dict[str, Any]]
    ):

        if not isinstance(test_cases, list) or not test_cases:
            raise ValueError("Test cases cannot be empty.")

        for index, test_case in enumerate(test_cases):

            if not isinstance(test_case, dict):
                raise ValueError(
                    f"Test case {index + 1} must be a dictionary."
                )

            expected_status = test_case.get("expected_status")

            predicted_status = test_case.get("predicted_status")

            if expected_status not in self.labels:
                raise ValueError(
                    f"Invalid expected status in test case {index + 1}: "
                    f"{expected_status}"
                )

            if predicted_status not in self.labels:
                raise ValueError(
                    f"Invalid predicted status in test case {index + 1}: "
                    f"{predicted_status}"
                )

    # ==================================================
    # EVALUATION
    # ==================================================

    def evaluate(
        self,
        test_cases: List[Dict[str, Any]]
    ) -> Dict[str, Any]:

        """
        Evaluate predicted compliance statuses against
        manually verified ground-truth statuses.

        Expected format:

        [
            {
                "expected_status": "Compliant",
                "predicted_status": "Compliant"
            },
            {
                "expected_status": "Potentially Non-Compliant",
                "predicted_status": "Missing Information"
            }
        ]
        """

        self.validate_test_cases(test_cases)

        y_true = []

        y_pred = []

        for test_case in test_cases:

            y_true.append(
                test_case["expected_status"]
            )

            y_pred.append(
                test_case["predicted_status"]
            )

        # --------------------------------------------------
        # ACCURACY
        # --------------------------------------------------

        accuracy = accuracy_score(
            y_true,
            y_pred
        )

        # --------------------------------------------------
        # PRECISION
        # --------------------------------------------------

        precision = precision_score(
            y_true,
            y_pred,
            labels=self.labels,
            average="macro",
            zero_division=0
        )

        # --------------------------------------------------
        # RECALL
        # --------------------------------------------------

        recall = recall_score(
            y_true,
            y_pred,
            labels=self.labels,
            average="macro",
            zero_division=0
        )

        # --------------------------------------------------
        # F1 SCORE
        # --------------------------------------------------

        f1 = f1_score(
            y_true,
            y_pred,
            labels=self.labels,
            average="macro",
            zero_division=0
        )

        # --------------------------------------------------
        # CONFUSION MATRIX
        # --------------------------------------------------

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=self.labels
        )

        # --------------------------------------------------
        # CLASSIFICATION REPORT
        # --------------------------------------------------

        detailed_report = classification_report(
            y_true,
            y_pred,
            labels=self.labels,
            zero_division=0,
            output_dict=True
        )

        # --------------------------------------------------
        # FINAL RESULTS
        # --------------------------------------------------

        return {
            "total_test_cases": len(test_cases),

            "accuracy": round(
                float(accuracy),
                4
            ),

            "macro_precision": round(
                float(precision),
                4
            ),

            "macro_recall": round(
                float(recall),
                4
            ),

            "macro_f1_score": round(
                float(f1),
                4
            ),

            "confusion_matrix": matrix.tolist(),

            "class_labels": self.labels,

            "classification_report": detailed_report
        }