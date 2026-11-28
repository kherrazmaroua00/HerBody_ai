"""
HerBody mood categories and BART-MNLI candidate descriptions.

Keep the candidate descriptions in the same order as MOOD_LABELS.
These are the Version 2 descriptions evaluated in the HerBody notebook.
"""

MOOD_LABELS = [
    "Anxiety",
    "Loneliness",
    "Sadness",
    "Desperate",
    "Happiness",
    "Gratitude",
    "Anger",
    "Injustice",
]

MOOD_CANDIDATES = [
    "feeling worried, nervous, afraid, or constantly anticipating something bad",
    "feeling alone, disconnected from others, unsupported, or lacking meaningful companionship",
    "feeling unhappy, emotionally hurt, grieving, or experiencing emotional pain",
    "feeling hopeless, trapped, powerless, or unable to find a way to improve a difficult situation",
    "feeling joyful, cheerful, excited, or genuinely pleased with life or an experience",
    "feeling thankful, appreciative, or recognizing the kindness and support received from others",
    "feeling angry, irritated, frustrated, or upset because of something or someone's behavior",
    "feeling unfairly treated, discriminated against, blamed, excluded, or denied equal rights or opportunities",
]

HYPOTHESIS_TEMPLATE = "The person is experiencing {}."
MODEL_NAME = "facebook/bart-large-mnli"

# "Other" is a frontend input option, never a final model/database mood.
OTHER_INPUT_LABEL = "Other"
