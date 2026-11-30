"""Figures about the underlying dataset itself (ICD code distribution, note
length, etc.) -- as opposed to checkpoint/eval-result analyses, which live in
the sibling modules of src/eval/ (checkpoint_metrics, checkpoint_plots,
paper_plots). Each analysis is its own module here; scripts/analysis/dataset_analyses.py
is the CLI that dispatches to them by name, driven by the DatasetAnalyses
block of scripts/configs/eval_config.yaml the same way scripts/eval/eval_analysis.py is
driven by its Analysis block.
"""
