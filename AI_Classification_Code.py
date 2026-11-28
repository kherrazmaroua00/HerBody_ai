"""
HerBody BART-MNLI inference module.

Install:
    pip install transformers torch

This module:
- Loads facebook/bart-large-mnli once when the classifier is created.
- Uses the Version 2 HerBody candidate descriptions.
- Returns the top mood, ranking score, second score, and score margin.
- Does NOT invent or hard-code an unvalidated uncertainty threshold.

IMPORTANT:
The model's scores are relative zero-shot ranking scores, not calibrated
probabilities. The project has not validated a production acceptance threshold.
The caller must not automatically save every prediction.
"""

from typing import Any, Optional

from transformers import pipeline

from mood_categories import (
    HYPOTHESIS_TEMPLATE,
    MODEL_NAME,
    MOOD_CANDIDATES,
    MOOD_LABELS,
)


class HerBodyMoodClassifier:
    def __init__(self, model_name: str = MODEL_NAME, device: Optional[int] = None):
        pipeline_kwargs: dict[str, Any] = {}
        if device is not None:
            pipeline_kwargs["device"] = device

        self._classifier = pipeline(
            task="zero-shot-classification",
            model=model_name,
            **pipeline_kwargs,
        )

    def predict(self, description: str) -> dict[str, Any]:
        """
        Return the best-matching mood and diagnostic ranking information.

        This is a model prediction, not a final decision to save a check-in.
        The backend must apply an agreed, tested acceptance policy.
        """
        if not isinstance(description, str) or not description.strip():
            raise ValueError("A non-empty mood description is required.")

        result = self._classifier(
            description.strip(),
            candidate_labels=MOOD_CANDIDATES,
            hypothesis_template=HYPOTHESIS_TEMPLATE,
            multi_label=False,
        )

        top_description = result["labels"][0]
        top_index = MOOD_CANDIDATES.index(top_description)
        top_mood = MOOD_LABELS[top_index]

        top_score = float(result["scores"][0])
        second_score = float(result["scores"][1]) if len(result["scores"]) > 1 else 0.0
        margin = top_score - second_score

        return {
            "predicted_mood": top_mood,
            "top_score": top_score,
            "second_score": second_score,
            "margin": margin,
            "decision": "pending_acceptance_policy",
            "note": (
                "Prediction only. Do not save automatically until the backend "
                "acceptance/uncertainty policy has been agreed and tested."
            ),
        }


if __name__ == "__main__":
    # Small local smoke test. First run downloads the model weights.
    mood_classifier = HerBodyMoodClassifier()
    example = "I feel alone even when I am surrounded by people."
    print(mood_classifier.predict(example))
