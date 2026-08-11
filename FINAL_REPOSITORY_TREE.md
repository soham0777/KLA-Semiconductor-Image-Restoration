# Final Repository Tree Specification

```
KLA_Hackathon_2026/
├── README.md
├── LICENSE
├── CITATION.cff
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── RELEASE_NOTES.md
├── FINAL_STATUS.md
├── SUBMISSION_CHECKLIST.md
├── FINAL_REPOSITORY_TREE.md
├── GITHUB_PUBLICATION_CHECKLIST.md
├── requirements.txt
├── .gitignore
├── .gitattributes
├── train.py
├── inference.py
├── evaluate.py
├── configs/
│   ├── final.yaml
│   ├── preprocessing.yaml
│   ├── degradation.yaml
│   └── dataset_split.json
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model.py
│   ├── models_phase3.py
│   ├── losses.py
│   ├── metrics.py
│   ├── degradation.py
│   └── utils.py
├── scripts/
│   ├── dataset_audit.py
│   ├── visualize_dataset.py
│   ├── analyze_distributions.py
│   ├── baseline_bicubic.py
│   ├── run_phase3_experiments.py
│   ├── train_final.py
│   ├── benchmark_final_pipeline.py
│   └── validate_predictions.py
├── experiments/
│   └── final/
│       ├── config.json
│       ├── metrics.json
│       ├── training_log.csv
│       └── best_model.npz
├── data_reports/
│   ├── checkpoint_integrity.md
│   ├── phase4_experiment_audit.md
│   ├── baseline_reconciliation.md
│   ├── loss_ablation_audit.md
│   ├── metric_validation.md
│   ├── degradation_validation.md
│   ├── final_claims.md
│   ├── github_release_audit.md
│   └── github_pre_publish_audit.md
├── results/
│   ├── final_validation_metrics.json
│   ├── final_model_profile.json
│   ├── figures/
│   │   └── README.md
│   ├── final_benchmark/
│   │   └── final_benchmark_report.md
│   ├── final_failure_analysis/
│   ├── final_visuals/
│   ├── final_test_predictions/
│   │   └── prediction_validation.json
│   └── submission/
│       ├── final_results_verified.csv
│       ├── final_technical_summary.md
│       ├── final_claims_for_presentation.md
│       ├── presentation_content.md
│       └── architecture_diagram_description.md
├── tests/
│   ├── test_metrics.py
│   ├── test_model.py
│   └── test_degradation.py
└── .github/
    └── workflows/
        └── ci.yml
```
