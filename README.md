# HerBody AI handoff package

## Files
- `AI_Classification_Code.py`: reusable BART-MNLI inference wrapper.
- `mood_categories.py`: exact Version 2 candidate descriptions and mood mapping.
- `test_cases.json`: small manual integration test set.
- `HerBody_AI_Backend_Handoff.pdf`: backend workflow and API handoff for the backend team.

## Setup
Create a Python environment, then install:

```bash
pip install transformers torch
```

Keep `AI_Classification_Code.py` and `mood_categories.py` in the same Python package/folder for this simple version.

Run a local smoke test:

```bash
python AI_Classification_Code.py
```

The first run downloads the pretrained model. Load the classifier once at service startup and reuse it; do not reload the model for every request.

## Integration boundary
Express should call the Python inference service from the backend. Do not call the model from the browser, and do not expose secrets to the frontend.

## Important: acceptance policy is not finalized
This code returns the best-matching mood plus the top score, second score, and margin. It deliberately returns `decision: "pending_acceptance_policy"` because the project has not validated a production uncertainty threshold. The backend team and AI owner must agree on and test that policy before the backend automatically saves AI-classified moods.

For an uncertain result, do not create a check-in. Ask the woman to select one of the eight predefined moods manually or rewrite her description. If she manually selects a predefined mood, save it directly without AI.

The agreed user experience has no separate mixed-emotion category. `Other` is an input option, not a final mood label.

## Model caveat
`facebook/bart-large-mnli` is a relatively large model. Check hosting RAM, CPU, startup time, and inference latency before choosing a deployment environment. The reported 86.88% result was measured on a manually prepared 160-example dataset and is not a guarantee of real-world performance.
