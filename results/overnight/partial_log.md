# Values read from running Kaggle logs (overwritten by the final summaries)
- melanoma-vit-epvt v1: erm_vit_b_16_bias1_split1_seed0 val 0.9531 test 0.5837
- melanoma-vit-epvt v1: cons_lam1_vit_b_16_bias1_split1_seed0 val 0.9539 test 0.5787
- EPVT domains at bias 1 split 1 (benign, melanoma): ruler 119/231, hair 5586/356
- melanoma-heldout-splits v1: erm_resnet50_bias1_split1_seed0 val 0.9487 test 0.5612 (identical to the earlier run: training is deterministic)
- melanoma-heldout-splits v1: cons_lam1_resnet50_bias1_split1_seed0 val 0.9542 test 0.5405 (identical to the earlier run)
- held-out (split 1, seed 0): without_ruler val 0.9501 test 0.5423; without_dark_corner val 0.9485 test 0.5271; without_hair val 0.9491 test 0.5396
- sensitivity_heldout.csv from SENS_JSON of melanoma-heldout-splits v1 (seed-0 models, 132 clean test images)
