"""Indonesian Sentiment Analysis System (Multinomial Naive Bayes).

Modules
-------
normalization     dictionary-based slang normalization
preprocessing     the single preprocessing pipeline shared by training and inference
validation        dataset loading, validation and (logged) cleaning
training          splitting, vectorizers, Multinomial Naive Bayes tuning and evaluation
artifact_manager  saving / loading / verifying model artifacts
inference         prediction pipeline used by main.py
retraining        controlled candidate training, comparison and promotion
"""

LABELS = ("positive", "neutral", "negative")

__all__ = ["LABELS"]
