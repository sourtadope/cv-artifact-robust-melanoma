# Where these files come from
- runs_d.csv, paired_d.csv, sensitivity_heldout.csv: Kaggle notebook `melanoma-heldout-splits` v1 (10 Dec 2026), SUMMARY_JSON and SENS_JSON blocks of its log.
- runs_c.csv, paired_c.csv, epvt.json: Kaggle notebook `melanoma-vit-epvt` v1 (ViT seed 0, EPVT training, SUMMARY_JSON) and `melanoma-epvt-eval` v1 (EPVT trap-test evaluation and paired bootstrap against ViT ERM seed 0).
- source.json: Kaggle notebook `melanoma-source-cpu` v2, SOURCE_JSON block.
- runs_f.csv, paired_f.csv: Kaggle notebook `melanoma-grouped-vit-seeds` v1 (same runs as the last cells of melanoma-vit-epvt, run in parallel).
- all_runs.csv / paired_bootstrap.csv: concatenation of the runs_* / paired_* files.
