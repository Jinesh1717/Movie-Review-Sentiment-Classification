# Experimental Results & Evaluation Artifacts

This directory contains empirical benchmarks and error analysis data generated from held-out test evaluations.

## Files
1. `metrics.csv`: Comparative performance metrics across all 5 evaluated architectures (Accuracy, Precision, Recall, F1-Score, ROC-AUC, Inference Latency).
2. `error_analysis.csv`: Detailed qualitative failure taxonomy for misclassified reviews (True Label, Predicted Label, Confidence, and Error Category: Sarcasm, Mixed Sentiment, Complex Negation, Plot Summary, etc.).
3. Comprehensive diagnostic figures are stored under `reports/figures/`.
4. The full formal evaluation report is published at `reports/project_report.pdf`.
