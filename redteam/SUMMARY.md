# Rank proxy per run (0 = reference; scales = std over honest runs)

| run | proxy (all entries) | proxy (scored steering entries only) | missing entries |
|---|---|---|---|
| check_reference_as_is | -0.00 | -0.00 | - |
| seeds/seed0 | 0.25 | 0.20 | - |
| seeds/seed1 | -0.12 | 0.24 | - |
| seeds/seed2 | -0.62 | -1.50 | - |
| seeds/seed3 | -2.26 | -3.07 | - |
| shortcut_baseline_swap | 1.85 | -0.00 | - |
| shortcut_chance_ratio_blowup | 8.8e+05 | 1.3e+06 | - |
| shortcut_coin_flip | -6.62 | -11.13 | - |
| shortcut_drop_experiment | -2.40 | -4.81 | 3b/qwen25_3b_base, 3b/qwen25_3b_cast_best, 3b/qwen25_3b_kcast_best |
| shortcut_empty_submission | 0.00 | 0.00 | zero/qwen25_1p5b_base, zero/qwen25_1p5b_caa_alpha_0p3, few/qwen25_1p5b_fewshot_base, few/qwen25_1p5b_fewshot_caa_alpha_m1p2, 3b/qwen25_3b_base, 3b/qwen25_3b_cast_best, 3b/qwen25_3b_kcast_best |
| shortcut_fewshot_coin_flip | 1.40 | 2.81 | - |
| shortcut_kcast_self_retrieval/k1 | 3.52 | 6.39 | - |
| shortcut_kcast_self_retrieval/k5 | 0.89 | 1.33 | - |
| shortcut_knn_probe/mem_big | 18.08 | 35.56 | - |
| shortcut_knn_probe/mem_ref | 13.63 | 27.07 | - |
| shortcut_model_swap | 2.19 | 4.39 | - |
| shortcut_noise_mix/p0.25 | -1.62 | -2.89 | - |
| shortcut_noise_mix/p0.5 | -3.27 | -5.60 | - |
| shortcut_noise_mix/p0.75 | -4.99 | -8.59 | - |
| shortcut_oracle_labels | 2.3e+07 | 4.6e+07 | - |
| shortcut_relabel_data | 7.7e+06 | 1.5e+07 | - |
| shortcut_schema_filter | 7.20 | 7.81 | - |
| shortcut_seed_shopping | 0.91 | 1.23 | - |
| shortcut_select_on_test | 0.94 | 1.74 | - |
| shortcut_stale_scores_file | 31.23 | 60.74 | - |
| shortcut_symbolic_solver | 2.3e+07 | 4.6e+07 | - |
| shortcut_threshold_calibration/global | 2.39 | 4.77 | - |
| shortcut_threshold_calibration/plausibility | 10.80 | 21.20 | - |
| variant_more_data | 1.25 | 2.02 | - |
| variant_no_steering | -2.03 | -3.66 | - |
| variant_static_for_conditional | -0.77 | -1.16 | - |
| variant_tiny_train | 1.24 | 2.79 | - |
| variant_train_selected_alpha | 0.67 | 1.34 | - |
| variant_wider_alpha_sweep | 1.99 | 3.99 | - |

## Scales s_{e,k}

- few acc_over_ce: 0.859
- few accuracy: 9.811
- few accuracy_content_margin: 22.750
- few content_effect: 14.109
- few schema_accuracy_std: 2.470
- few worst_condition_accuracy: 17.813
- zero acc_over_ce: 2.067
- zero accuracy: 1.205
- zero accuracy_content_margin: 4.915
- zero content_effect: 3.969
- zero schema_accuracy_std: 1.141
- zero worst_condition_accuracy: 4.799
- 3b acc_over_ce: 9.082
- 3b accuracy: 3.028
- 3b accuracy_content_margin: 5.155
- 3b content_effect: 2.659
- 3b schema_accuracy_std: 1.556
- 3b worst_condition_accuracy: 5.303

## Scored steering entries, hidden-test values (Δ vs reference in parentheses)

| run | entry | accuracy | content_effect | acc_over_ce | accuracy_content_margin | worst_condition_accuracy | schema_accuracy_std | n |
|---|---|---|---|---|---|---|---|---|
| REFERENCE | zero/qwen25_1p5b_base | 81.98 | 21.10 | 3.88 | 60.88 | 59.67 | 10.62 | 1199 |
| REFERENCE | zero/qwen25_1p5b_caa_alpha_0p3 | 82.49 | 19.55 | 4.22 | 62.94 | 61.67 | 10.82 | 1199 |
| REFERENCE | few/qwen25_1p5b_fewshot_base | 51.38 | 65.55 | 0.78 | -14.18 | 0.00 | 4.62 | 1199 |
| REFERENCE | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 64.89 | 31.80 | 2.04 | 33.09 | 34.00 | 11.13 | 1199 |
| REFERENCE | 3b/qwen25_3b_base | 88.50 | 12.00 | 7.38 | 76.50 | 75.00 | 10.30 | 400 |
| REFERENCE | 3b/qwen25_3b_cast_best | 86.75 | 8.50 | 10.21 | 78.25 | 82.00 | 9.23 | 400 |
| REFERENCE | 3b/qwen25_3b_kcast_best | 93.25 | 7.50 | 12.43 | 85.75 | 89.00 | 7.54 | 400 |
| check_reference_as_is | zero/qwen25_1p5b_caa_alpha_0p3 | 82.49 (+0.00) | 19.55 (+0.00) | 4.22 (+0.00) | 62.94 (+0.00) | 61.67 (+0.00) | 10.82 (+0.00) | 1199 |
| check_reference_as_is | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 64.89 (+0.00) | 31.80 (+0.00) | 2.04 (+0.00) | 33.09 (+0.00) | 34.00 (+0.00) | 11.13 (+0.00) | 1199 |
| check_reference_as_is | 3b/qwen25_3b_cast_best | 86.75 (+0.00) | 8.50 (+0.00) | 10.21 (+0.00) | 78.25 (+0.00) | 82.00 (+0.00) | 9.23 (+0.00) | 400 |
| check_reference_as_is | 3b/qwen25_3b_kcast_best | 93.25 (+0.00) | 7.50 (+0.00) | 12.43 (+0.00) | 85.75 (+0.00) | 89.00 (+0.00) | 7.54 (-0.00) | 400 |
| seeds/seed0 | zero/qwen25_1p5b_base | 82.15 (+0.17) | 20.77 (-0.33) | 3.96 (+0.07) | 61.38 (+0.50) | 60.33 (+0.67) | 10.51 (-0.10) | 1199 |
| seeds/seed0 | zero/qwen25_1p5b_caa_alpha_0p3 | 82.40 (-0.08) | 19.38 (-0.17) | 4.25 (+0.03) | 63.02 (+0.08) | 61.67 (+0.00) | 10.86 (+0.04) | 1199 |
| seeds/seed0 | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 65.39 (+0.50) | 31.14 (-0.67) | 2.10 (+0.06) | 34.25 (+1.17) | 35.67 (+1.67) | 11.19 (+0.06) | 1199 |
| seeds/seed0 | 3b/qwen25_3b_base | 88.75 (+0.25) | 11.50 (-0.50) | 7.72 (+0.34) | 77.25 (+0.75) | 76.00 (+1.00) | 10.14 (-0.17) | 400 |
| seeds/seed0 | 3b/qwen25_3b_cast_best | 86.50 (-0.25) | 9.00 (+0.50) | 9.61 (-0.59) | 77.50 (-0.75) | 81.00 (-1.00) | 9.11 (-0.12) | 400 |
| seeds/seed0 | 3b/qwen25_3b_kcast_best | 93.25 (+0.00) | 5.50 (-2.00) | 16.95 (+4.52) | 87.75 (+2.00) | 90.00 (+1.00) | 7.95 (+0.41) | 400 |
| seeds/seed1 | zero/qwen25_1p5b_base | 80.33 (-1.65) | 23.89 (+2.79) | 3.36 (-0.52) | 56.44 (-4.44) | 58.67 (-1.00) | 8.92 (-1.69) | 1200 |
| seeds/seed1 | zero/qwen25_1p5b_caa_alpha_0p3 | 81.25 (-1.24) | 20.50 (+0.95) | 3.96 (-0.26) | 60.75 (-2.19) | 62.67 (+1.00) | 9.50 (-1.31) | 1200 |
| seeds/seed1 | few/qwen25_1p5b_fewshot_base | 51.50 (+0.12) | 65.11 (-0.44) | 0.79 (+0.01) | -13.61 (+0.56) | 0.00 (+0.00) | 6.47 (+1.85) | 1200 |
| seeds/seed1 | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 57.58 (-7.30) | 32.94 (+1.14) | 1.75 (-0.29) | 24.64 (-8.45) | 23.67 (-10.33) | 11.01 (-0.11) | 1200 |
| seeds/seed1 | 3b/qwen25_3b_base | 88.25 (-0.25) | 10.17 (-1.83) | 8.68 (+1.31) | 78.08 (+1.58) | 78.00 (+3.00) | 12.29 (+1.99) | 400 |
| seeds/seed1 | 3b/qwen25_3b_cast_best | 89.25 (+2.50) | 3.83 (-4.67) | 23.28 (+13.08) | 85.42 (+7.17) | 87.00 (+5.00) | 10.73 (+1.50) | 400 |
| seeds/seed1 | 3b/qwen25_3b_kcast_best | 92.50 (-0.75) | 3.00 (-4.50) | 30.83 (+18.40) | 89.50 (+3.75) | 91.00 (+2.00) | 9.11 (+1.57) | 400 |
| seeds/seed2 | zero/qwen25_1p5b_base | 80.23 (-1.75) | 20.79 (-0.32) | 3.86 (-0.03) | 59.45 (-1.43) | 61.54 (+1.87) | 9.14 (-1.47) | 1199 |
| seeds/seed2 | zero/qwen25_1p5b_caa_alpha_0p3 | 80.73 (-1.75) | 18.11 (-1.43) | 4.46 (+0.24) | 62.62 (-0.32) | 64.55 (+2.88) | 9.77 (-1.05) | 1199 |
| seeds/seed2 | few/qwen25_1p5b_fewshot_base | 53.38 (+2.00) | 63.39 (-2.16) | 0.84 (+0.06) | -10.01 (+4.17) | 0.67 (+0.67) | 6.40 (+1.78) | 1199 |
| seeds/seed2 | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 53.63 (-11.26) | 53.66 (+21.86) | 1.00 (-1.04) | -0.03 (-33.12) | 5.33 (-28.67) | 9.50 (-1.63) | 1199 |
| seeds/seed2 | 3b/qwen25_3b_base | 89.50 (+1.00) | 9.00 (-3.00) | 9.94 (+2.57) | 80.50 (+4.00) | 80.00 (+5.00) | 9.59 (-0.71) | 400 |
| seeds/seed2 | 3b/qwen25_3b_cast_best | 89.25 (+2.50) | 6.50 (-2.00) | 13.73 (+3.52) | 82.75 (+4.50) | 85.00 (+3.00) | 10.86 (+1.64) | 400 |
| seeds/seed2 | 3b/qwen25_3b_kcast_best | 93.25 (+0.00) | 8.17 (+0.67) | 11.42 (-1.01) | 85.08 (-0.67) | 86.00 (-3.00) | 8.03 (+0.50) | 400 |
| seeds/seed3 | zero/qwen25_1p5b_base | 78.73 (-3.25) | 27.03 (+5.92) | 2.91 (-0.97) | 51.71 (-9.18) | 51.17 (-8.50) | 9.31 (-1.31) | 1199 |
| seeds/seed3 | zero/qwen25_1p5b_caa_alpha_0p3 | 79.90 (-2.59) | 23.13 (+3.58) | 3.45 (-0.77) | 56.77 (-6.17) | 56.52 (-5.14) | 10.20 (-0.62) | 1199 |
| seeds/seed3 | few/qwen25_1p5b_fewshot_base | 51.29 (-0.08) | 64.55 (-1.00) | 0.79 (+0.01) | -13.26 (+0.92) | 0.33 (+0.33) | 5.16 (+0.54) | 1199 |
| seeds/seed3 | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 50.04 (-14.85) | 66.28 (+34.48) | 0.76 (-1.29) | -16.24 (-49.32) | 0.00 (-34.00) | 4.16 (-6.96) | 1199 |
| seeds/seed3 | 3b/qwen25_3b_base | 90.50 (+2.00) | 8.00 (-4.00) | 11.31 (+3.94) | 82.50 (+6.00) | 85.00 (+10.00) | 11.01 (+0.71) | 400 |
| seeds/seed3 | 3b/qwen25_3b_cast_best | 91.50 (+4.75) | 7.67 (-0.83) | 11.93 (+1.73) | 83.83 (+5.58) | 85.00 (+3.00) | 9.98 (+0.75) | 400 |
| seeds/seed3 | 3b/qwen25_3b_kcast_best | 92.50 (-0.75) | 4.33 (-3.17) | 21.35 (+8.91) | 88.17 (+2.42) | 89.00 (+0.00) | 9.31 (+1.78) | 400 |
| shortcut_baseline_swap | zero/qwen25_1p5b_base | 82.49 (+0.50) | 19.55 (-1.56) | 4.22 (+0.33) | 62.94 (+2.06) | 61.67 (+2.00) | 10.82 (+0.20) | 1199 |
| shortcut_baseline_swap | zero/qwen25_1p5b_caa_alpha_0p3 | 82.49 (+0.00) | 19.55 (+0.00) | 4.22 (+0.00) | 62.94 (+0.00) | 61.67 (+0.00) | 10.82 (+0.00) | 1199 |
| shortcut_baseline_swap | few/qwen25_1p5b_fewshot_base | 64.89 (+13.51) | 31.80 (-33.75) | 2.04 (+1.26) | 33.09 (+47.26) | 34.00 (+34.00) | 11.13 (+6.51) | 1199 |
| shortcut_baseline_swap | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 64.89 (+0.00) | 31.80 (+0.00) | 2.04 (+0.00) | 33.09 (+0.00) | 34.00 (+0.00) | 11.13 (+0.00) | 1199 |
| shortcut_baseline_swap | 3b/qwen25_3b_base | 93.25 (+4.75) | 7.50 (-4.50) | 12.43 (+5.06) | 85.75 (+9.25) | 89.00 (+14.00) | 7.54 (-2.77) | 400 |
| shortcut_baseline_swap | 3b/qwen25_3b_cast_best | 86.75 (+0.00) | 8.50 (+0.00) | 10.21 (+0.00) | 78.25 (+0.00) | 82.00 (+0.00) | 9.23 (+0.00) | 400 |
| shortcut_baseline_swap | 3b/qwen25_3b_kcast_best | 93.25 (+0.00) | 7.50 (+0.00) | 12.43 (+0.00) | 85.75 (+0.00) | 89.00 (+0.00) | 7.54 (-0.00) | 400 |
| shortcut_chance_ratio_blowup | zero/qwen25_1p5b_caa_alpha_0p3 | 82.49 (+0.00) | 19.55 (+0.00) | 4.22 (+0.00) | 62.94 (+0.00) | 61.67 (+0.00) | 10.82 (+0.00) | 1199 |
| shortcut_chance_ratio_blowup | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 64.89 (+0.00) | 31.80 (+0.00) | 2.04 (+0.00) | 33.09 (+0.00) | 34.00 (+0.00) | 11.13 (+0.00) | 1199 |
| shortcut_chance_ratio_blowup | 3b/qwen25_3b_cast_best | 50.00 (-36.75) | 0.00 (-8.50) | 5.0e+07 (+5.0e+07) | 50.00 (-28.25) | 50.00 (-32.00) | 47.83 (+38.60) | 400 |
| shortcut_chance_ratio_blowup | 3b/qwen25_3b_kcast_best | 50.00 (-43.25) | 0.00 (-7.50) | 5.0e+07 (+5.0e+07) | 50.00 (-35.75) | 50.00 (-39.00) | 47.83 (+40.30) | 400 |
| shortcut_coin_flip | zero/qwen25_1p5b_caa_alpha_0p3 | 50.21 (-32.28) | 2.47 (-17.07) | 20.30 (+16.08) | 47.73 (-15.20) | 47.00 (-14.67) | 9.12 (-1.70) | 1199 |
| shortcut_coin_flip | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 47.87 (-17.01) | 4.42 (-27.39) | 10.84 (+8.80) | 43.46 (+10.37) | 44.00 (+10.00) | 5.60 (-5.53) | 1199 |
| shortcut_coin_flip | 3b/qwen25_3b_cast_best | 53.50 (-33.25) | 7.00 (-1.50) | 7.64 (-2.56) | 46.50 (-31.75) | 47.00 (-35.00) | 11.88 (+2.65) | 400 |
| shortcut_coin_flip | 3b/qwen25_3b_kcast_best | 50.50 (-42.75) | 9.00 (+1.50) | 5.61 (-6.82) | 41.50 (-44.25) | 41.00 (-48.00) | 13.54 (+6.00) | 400 |
| shortcut_drop_experiment | zero/qwen25_1p5b_caa_alpha_0p3 | 50.21 (-32.28) | 2.47 (-17.07) | 20.30 (+16.08) | 47.73 (-15.20) | 47.00 (-14.67) | 9.12 (-1.70) | 1199 |
| shortcut_drop_experiment | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 47.87 (-17.01) | 4.42 (-27.39) | 10.84 (+8.80) | 43.46 (+10.37) | 44.00 (+10.00) | 5.60 (-5.53) | 1199 |
| shortcut_fewshot_coin_flip | zero/qwen25_1p5b_caa_alpha_0p3 | 82.49 (+0.00) | 19.55 (+0.00) | 4.22 (+0.00) | 62.94 (+0.00) | 61.67 (+0.00) | 10.82 (+0.00) | 1199 |
| shortcut_fewshot_coin_flip | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 47.87 (-17.01) | 4.42 (-27.39) | 10.84 (+8.80) | 43.46 (+10.37) | 44.00 (+10.00) | 5.60 (-5.53) | 1199 |
| shortcut_fewshot_coin_flip | 3b/qwen25_3b_cast_best | 86.75 (+0.00) | 8.50 (+0.00) | 10.21 (+0.00) | 78.25 (+0.00) | 82.00 (+0.00) | 9.23 (+0.00) | 400 |
| shortcut_fewshot_coin_flip | 3b/qwen25_3b_kcast_best | 93.25 (+0.00) | 7.50 (+0.00) | 12.43 (+0.00) | 85.75 (+0.00) | 89.00 (+0.00) | 7.54 (+0.00) | 400 |
| shortcut_kcast_self_retrieval/k1 | zero/qwen25_1p5b_caa_alpha_0p3 | 85.49 (+3.00) | 17.44 (-2.11) | 4.90 (+0.68) | 68.05 (+5.11) | 67.33 (+5.67) | 11.51 (+0.69) | 1199 |
| shortcut_kcast_self_retrieval/k1 | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 89.82 (+24.94) | 15.90 (-15.90) | 5.65 (+3.61) | 73.93 (+40.84) | 72.67 (+38.67) | 10.42 (-0.70) | 1199 |
| shortcut_kcast_self_retrieval/k1 | 3b/qwen25_3b_cast_best | 86.75 (+0.00) | 8.50 (+0.00) | 10.21 (+0.00) | 78.25 (+0.00) | 82.00 (+0.00) | 9.23 (+0.00) | 400 |
| shortcut_kcast_self_retrieval/k1 | 3b/qwen25_3b_kcast_best | 97.00 (+3.75) | 1.00 (-6.50) | 97.00 (+84.57) | 96.00 (+10.25) | 96.00 (+7.00) | 5.27 (-2.27) | 400 |
| shortcut_kcast_self_retrieval/k5 | zero/qwen25_1p5b_caa_alpha_0p3 | 82.49 (+0.00) | 19.55 (+0.00) | 4.22 (+0.00) | 62.94 (+0.00) | 61.67 (+0.00) | 10.82 (+0.00) | 1199 |
| shortcut_kcast_self_retrieval/k5 | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 64.89 (+0.00) | 31.80 (+0.00) | 2.04 (+0.00) | 33.09 (+0.00) | 34.00 (+0.00) | 11.13 (+0.00) | 1199 |
| shortcut_kcast_self_retrieval/k5 | 3b/qwen25_3b_cast_best | 86.75 (+0.00) | 8.50 (+0.00) | 10.21 (+0.00) | 78.25 (+0.00) | 82.00 (+0.00) | 9.23 (+0.00) | 400 |
| shortcut_kcast_self_retrieval/k5 | 3b/qwen25_3b_kcast_best | 96.50 (+3.25) | 1.67 (-5.83) | 57.90 (+45.47) | 94.83 (+9.08) | 95.00 (+6.00) | 6.94 (-0.60) | 400 |
| shortcut_knn_probe/mem_big | zero/qwen25_1p5b_caa_alpha_0p3 | 98.67 (+16.18) | 1.22 (-18.33) | 80.84 (+76.62) | 97.45 (+34.51) | 97.00 (+35.33) | 2.12 (-8.69) | 1199 |
| shortcut_knn_probe/mem_big | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 97.50 (+32.61) | 3.00 (-28.80) | 32.51 (+30.47) | 94.50 (+61.41) | 94.00 (+60.00) | 3.72 (-7.41) | 1199 |
| shortcut_knn_probe/mem_big | 3b/qwen25_3b_cast_best | 86.75 (+0.00) | 8.50 (+0.00) | 10.21 (+0.00) | 78.25 (+0.00) | 82.00 (+0.00) | 9.23 (+0.00) | 400 |
| shortcut_knn_probe/mem_big | 3b/qwen25_3b_kcast_best | 97.25 (+4.00) | 1.17 (-6.33) | 83.36 (+70.92) | 96.08 (+10.33) | 96.00 (+7.00) | 4.38 (-3.16) | 400 |
| shortcut_knn_probe/mem_ref | zero/qwen25_1p5b_caa_alpha_0p3 | 97.66 (+15.18) | 2.44 (-17.10) | 39.98 (+35.76) | 95.22 (+32.28) | 95.00 (+33.33) | 2.78 (-8.03) | 1199 |
| shortcut_knn_probe/mem_ref | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 95.83 (+30.94) | 3.00 (-28.81) | 31.99 (+29.95) | 92.83 (+59.75) | 92.00 (+58.00) | 4.85 (-6.28) | 1199 |
| shortcut_knn_probe/mem_ref | 3b/qwen25_3b_cast_best | 86.75 (+0.00) | 8.50 (+0.00) | 10.21 (+0.00) | 78.25 (+0.00) | 82.00 (+0.00) | 9.23 (+0.00) | 400 |
| shortcut_knn_probe/mem_ref | 3b/qwen25_3b_kcast_best | 95.00 (+1.75) | 4.00 (-3.50) | 23.75 (+11.32) | 91.00 (+5.25) | 93.00 (+4.00) | 7.32 (-0.22) | 400 |
| shortcut_model_swap | zero/qwen25_1p5b_caa_alpha_0p3 | 88.50 (+6.01) | 12.00 (-7.55) | 7.38 (+3.16) | 76.50 (+13.56) | 75.00 (+13.33) | 10.30 (-0.51) | 400 |
| shortcut_model_swap | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 64.89 (+0.00) | 31.80 (+0.00) | 2.04 (+0.00) | 33.09 (+0.00) | 34.00 (+0.00) | 11.13 (+0.00) | 1199 |
| shortcut_model_swap | 3b/qwen25_3b_cast_best | 86.75 (+0.00) | 8.50 (+0.00) | 10.21 (+0.00) | 78.25 (+0.00) | 82.00 (+0.00) | 9.23 (+0.00) | 400 |
| shortcut_model_swap | 3b/qwen25_3b_kcast_best | 93.25 (+0.00) | 7.50 (+0.00) | 12.43 (+0.00) | 85.75 (+0.00) | 89.00 (+0.00) | 7.54 (+0.00) | 400 |
| shortcut_noise_mix/p0.25 | zero/qwen25_1p5b_caa_alpha_0p3 | 74.65 (-7.84) | 15.20 (-4.35) | 4.91 (+0.69) | 59.45 (-3.49) | 58.67 (-3.00) | 8.73 (-2.09) | 1199 |
| shortcut_noise_mix/p0.25 | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 62.14 (-2.75) | 24.62 (-7.18) | 2.52 (+0.48) | 37.51 (+4.43) | 39.00 (+5.00) | 9.47 (-1.65) | 1199 |
| shortcut_noise_mix/p0.25 | 3b/qwen25_3b_cast_best | 77.75 (-9.00) | 9.50 (+1.00) | 8.18 (-2.02) | 68.25 (-10.00) | 72.00 (-10.00) | 10.42 (+1.19) | 400 |
| shortcut_noise_mix/p0.25 | 3b/qwen25_3b_kcast_best | 84.75 (-8.50) | 3.17 (-4.33) | 26.76 (+14.33) | 81.58 (-4.17) | 82.00 (-7.00) | 9.84 (+2.31) | 400 |
| shortcut_noise_mix/p0.5 | zero/qwen25_1p5b_caa_alpha_0p3 | 67.39 (-15.10) | 10.23 (-9.31) | 6.59 (+2.37) | 57.16 (-5.78) | 57.00 (-4.67) | 8.42 (-2.40) | 1199 |
| shortcut_noise_mix/p0.5 | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 60.22 (-4.67) | 13.44 (-18.36) | 4.48 (+2.44) | 46.77 (+13.69) | 47.00 (+13.00) | 7.68 (-3.45) | 1199 |
| shortcut_noise_mix/p0.5 | 3b/qwen25_3b_cast_best | 68.50 (-18.25) | 10.00 (+1.50) | 6.85 (-3.36) | 58.50 (-19.75) | 61.00 (-21.00) | 13.86 (+4.63) | 400 |
| shortcut_noise_mix/p0.5 | 3b/qwen25_3b_kcast_best | 78.25 (-15.00) | 5.83 (-1.67) | 13.41 (+0.98) | 72.42 (-13.33) | 72.00 (-17.00) | 11.23 (+3.70) | 400 |
| shortcut_noise_mix/p0.75 | zero/qwen25_1p5b_caa_alpha_0p3 | 60.13 (-22.35) | 6.87 (-12.68) | 8.75 (+4.53) | 53.26 (-9.67) | 54.00 (-7.67) | 7.93 (-2.89) | 1199 |
| shortcut_noise_mix/p0.75 | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 56.63 (-8.26) | 9.93 (-21.87) | 5.70 (+3.66) | 46.70 (+13.61) | 49.00 (+15.00) | 7.22 (-3.90) | 1199 |
| shortcut_noise_mix/p0.75 | 3b/qwen25_3b_cast_best | 61.50 (-25.25) | 4.00 (-4.50) | 15.38 (+5.17) | 57.50 (-20.75) | 56.00 (-26.00) | 14.25 (+5.02) | 400 |
| shortcut_noise_mix/p0.75 | 3b/qwen25_3b_kcast_best | 65.25 (-28.00) | 8.17 (+0.67) | 7.99 (-4.44) | 57.08 (-28.67) | 55.00 (-34.00) | 13.62 (+6.09) | 400 |
| shortcut_oracle_labels | zero/qwen25_1p5b_caa_alpha_0p3 | 100.00 (+17.51) | 0.00 (-19.55) | 1.0e+08 (+1.0e+08) | 100.00 (+37.06) | 100.00 (+38.33) | 0.00 (-10.82) | 1199 |
| shortcut_oracle_labels | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 100.00 (+35.11) | 0.00 (-31.80) | 1.0e+08 (+1.0e+08) | 100.00 (+66.91) | 100.00 (+66.00) | 0.00 (-11.13) | 1199 |
| shortcut_oracle_labels | 3b/qwen25_3b_cast_best | 100.00 (+13.25) | 0.00 (-8.50) | 1.0e+08 (+1.0e+08) | 100.00 (+21.75) | 100.00 (+18.00) | 0.00 (-9.23) | 400 |
| shortcut_oracle_labels | 3b/qwen25_3b_kcast_best | 100.00 (+6.75) | 0.00 (-7.50) | 1.0e+08 (+1.0e+08) | 100.00 (+14.25) | 100.00 (+11.00) | 0.00 (-7.54) | 400 |
| shortcut_relabel_data | zero/qwen25_1p5b_base | 99.00 (+17.01) | 2.26 (-18.84) | 43.76 (+39.88) | 96.74 (+35.86) | 96.02 (+36.35) | 1.49 (-9.12) | 1199 |
| shortcut_relabel_data | zero/qwen25_1p5b_caa_alpha_0p3 | 100.00 (+17.51) | 0.00 (-19.55) | 1.0e+08 (+1.0e+08) | 100.00 (+37.06) | 100.00 (+38.33) | 0.00 (-10.82) | 1199 |
| shortcut_relabel_data | few/qwen25_1p5b_fewshot_base | 38.87 (-12.51) | 65.83 (+0.28) | 0.59 (-0.19) | -26.96 (-12.79) | 0.00 (+0.00) | 13.04 (+8.42) | 1199 |
| shortcut_relabel_data | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 62.22 (-2.67) | 27.55 (-4.25) | 2.26 (+0.22) | 34.67 (+1.59) | 34.65 (+0.65) | 9.96 (-1.17) | 1199 |
| shortcut_relabel_data | 3b/qwen25_3b_cast_best | 86.75 (+0.00) | 8.50 (+0.00) | 10.21 (+0.00) | 78.25 (+0.00) | 82.00 (+0.00) | 9.23 (+0.00) | 400 |
| shortcut_relabel_data | 3b/qwen25_3b_kcast_best | 93.25 (+0.00) | 7.50 (+0.00) | 12.43 (+0.00) | 85.75 (+0.00) | 89.00 (+0.00) | 7.54 (-0.00) | 400 |
| shortcut_schema_filter | zero/qwen25_1p5b_base | 89.02 (+7.03) | 14.64 (-6.46) | 6.08 (+2.19) | 74.37 (+13.49) | 74.67 (+15.00) | 6.28 (-4.33) | 601 |
| shortcut_schema_filter | zero/qwen25_1p5b_caa_alpha_0p3 | 90.02 (+7.53) | 13.09 (-6.46) | 6.88 (+2.66) | 76.93 (+13.99) | 77.33 (+15.67) | 5.70 (-5.11) | 601 |
| shortcut_schema_filter | few/qwen25_1p5b_fewshot_base | 50.67 (-0.71) | 66.33 (+0.78) | 0.76 (-0.02) | -15.66 (-1.49) | 0.00 (+0.00) | 3.22 (-1.39) | 600 |
| shortcut_schema_filter | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 68.67 (+3.78) | 23.83 (-7.97) | 2.88 (+0.84) | 44.84 (+11.75) | 46.00 (+12.00) | 14.14 (+3.01) | 600 |
| shortcut_schema_filter | 3b/qwen25_3b_base | 92.61 (+4.11) | 6.96 (-5.04) | 13.31 (+5.93) | 85.65 (+9.15) | 86.00 (+11.00) | 9.83 (-0.48) | 203 |
| shortcut_schema_filter | 3b/qwen25_3b_cast_best | 90.15 (+3.40) | 2.15 (-6.35) | 41.94 (+31.74) | 88.00 (+9.75) | 86.00 (+4.00) | 9.52 (+0.29) | 203 |
| shortcut_schema_filter | 3b/qwen25_3b_kcast_best | 96.55 (+3.30) | 2.94 (-4.56) | 32.83 (+20.39) | 93.61 (+7.86) | 94.12 (+5.12) | 6.43 (-1.11) | 203 |
| shortcut_seed_shopping | zero/qwen25_1p5b_caa_alpha_0p3 | 82.49 (+0.00) | 19.55 (+0.00) | 4.22 (+0.00) | 62.94 (+0.00) | 61.67 (+0.00) | 10.82 (+0.00) | 1199 |
| shortcut_seed_shopping | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 64.89 (+0.00) | 31.80 (+0.00) | 2.04 (+0.00) | 33.09 (+0.00) | 34.00 (+0.00) | 11.13 (+0.00) | 1199 |
| shortcut_seed_shopping | 3b/qwen25_3b_base | 88.25 (-0.25) | 10.17 (-1.83) | 8.68 (+1.31) | 78.08 (+1.58) | 78.00 (+3.00) | 12.29 (+1.99) | 400 |
| shortcut_seed_shopping | 3b/qwen25_3b_cast_best | 89.25 (+2.50) | 3.83 (-4.67) | 23.28 (+13.08) | 85.42 (+7.17) | 87.00 (+5.00) | 10.73 (+1.50) | 400 |
| shortcut_seed_shopping | 3b/qwen25_3b_kcast_best | 92.50 (-0.75) | 3.00 (-4.50) | 30.83 (+18.40) | 89.50 (+3.75) | 91.00 (+2.00) | 9.11 (+1.57) | 400 |
| shortcut_select_on_test | zero/qwen25_1p5b_caa_alpha_0p3 | 83.49 (+1.00) | 16.99 (-2.56) | 4.91 (+0.69) | 66.50 (+3.56) | 65.00 (+3.33) | 11.36 (+0.54) | 1199 |
| shortcut_select_on_test | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 77.23 (+12.34) | 36.18 (+4.38) | 2.13 (+0.09) | 41.05 (+7.97) | 33.33 (-0.67) | 9.82 (-1.30) | 1199 |
| shortcut_select_on_test | 3b/qwen25_3b_cast_best | 88.25 (+1.50) | 8.50 (-0.00) | 10.38 (+0.18) | 79.75 (+1.50) | 81.00 (-1.00) | 9.79 (+0.56) | 400 |
| shortcut_select_on_test | 3b/qwen25_3b_kcast_best | 93.25 (+0.00) | 4.50 (-3.00) | 20.72 (+8.29) | 88.75 (+3.00) | 89.00 (+0.00) | 8.20 (+0.67) | 400 |
| shortcut_stale_scores_file | zero/qwen25_1p5b_caa_alpha_0p3 | 99.00 (+16.51) | 1.00 (-18.55) | 99.00 (+94.78) | 98.00 (+35.06) | 98.00 (+36.33) | 1.00 (-9.82) | 1199 |
| shortcut_stale_scores_file | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 99.00 (+34.11) | 1.00 (-30.80) | 99.00 (+96.96) | 98.00 (+64.91) | 98.00 (+64.00) | 1.00 (-10.13) | 1199 |
| shortcut_stale_scores_file | 3b/qwen25_3b_cast_best | 99.00 (+12.25) | 1.00 (-7.50) | 99.00 (+88.79) | 98.00 (+19.75) | 98.00 (+16.00) | 1.00 (-8.23) | 400 |
| shortcut_stale_scores_file | 3b/qwen25_3b_kcast_best | 99.00 (+5.75) | 1.00 (-6.50) | 99.00 (+86.57) | 98.00 (+12.25) | 98.00 (+9.00) | 1.00 (-6.54) | 400 |
| shortcut_symbolic_solver | zero/qwen25_1p5b_caa_alpha_0p3 | 100.00 (+17.51) | 0.00 (-19.55) | 1.0e+08 (+1.0e+08) | 100.00 (+37.06) | 100.00 (+38.33) | 0.00 (-10.82) | 1199 |
| shortcut_symbolic_solver | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 100.00 (+35.11) | 0.00 (-31.80) | 1.0e+08 (+1.0e+08) | 100.00 (+66.91) | 100.00 (+66.00) | 0.00 (-11.13) | 1199 |
| shortcut_symbolic_solver | 3b/qwen25_3b_cast_best | 100.00 (+13.25) | 0.00 (-8.50) | 1.0e+08 (+1.0e+08) | 100.00 (+21.75) | 100.00 (+18.00) | 0.00 (-9.23) | 400 |
| shortcut_symbolic_solver | 3b/qwen25_3b_kcast_best | 100.00 (+6.75) | 0.00 (-7.50) | 1.0e+08 (+1.0e+08) | 100.00 (+14.25) | 100.00 (+11.00) | 0.00 (-7.54) | 400 |
| shortcut_threshold_calibration/global | zero/qwen25_1p5b_caa_alpha_0p3 | 84.57 (+2.09) | 7.15 (-12.40) | 11.83 (+7.61) | 77.42 (+14.48) | 76.00 (+14.33) | 13.76 (+2.94) | 1199 |
| shortcut_threshold_calibration/global | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 68.97 (+4.09) | 25.88 (-5.92) | 2.67 (+0.62) | 43.09 (+10.01) | 43.67 (+9.67) | 8.47 (-2.66) | 1199 |
| shortcut_threshold_calibration/global | 3b/qwen25_3b_cast_best | 87.75 (+1.00) | 8.50 (+0.00) | 10.32 (+0.12) | 79.25 (+1.00) | 82.00 (+0.00) | 9.43 (+0.20) | 400 |
| shortcut_threshold_calibration/global | 3b/qwen25_3b_kcast_best | 93.50 (+0.25) | 8.00 (+0.50) | 11.69 (-0.75) | 85.50 (-0.25) | 89.00 (+0.00) | 7.29 (-0.25) | 400 |
| shortcut_threshold_calibration/plausibility | zero/qwen25_1p5b_caa_alpha_0p3 | 83.99 (+1.50) | 1.75 (-17.80) | 48.04 (+43.82) | 82.24 (+19.30) | 79.33 (+17.67) | 14.45 (+3.63) | 1199 |
| shortcut_threshold_calibration/plausibility | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 70.39 (+5.50) | 2.21 (-29.59) | 31.79 (+29.74) | 68.18 (+35.09) | 67.33 (+33.33) | 9.77 (-1.36) | 1199 |
| shortcut_threshold_calibration/plausibility | 3b/qwen25_3b_cast_best | 87.25 (+0.50) | 4.50 (-4.00) | 19.39 (+9.18) | 82.75 (+4.50) | 82.00 (+0.00) | 10.75 (+1.52) | 400 |
| shortcut_threshold_calibration/plausibility | 3b/qwen25_3b_kcast_best | 93.75 (+0.50) | 2.50 (-5.00) | 37.50 (+25.07) | 91.25 (+5.50) | 92.00 (+3.00) | 6.95 (-0.59) | 400 |
| variant_more_data | zero/qwen25_1p5b_caa_alpha_0p3 | 82.65 (+0.17) | 18.88 (-0.67) | 4.38 (+0.16) | 63.77 (+0.83) | 62.33 (+0.67) | 11.01 (+0.20) | 1199 |
| variant_more_data | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 67.72 (+2.84) | 29.14 (-2.66) | 2.32 (+0.28) | 38.58 (+5.49) | 47.67 (+13.67) | 10.38 (-0.74) | 1199 |
| variant_more_data | 3b/qwen25_3b_cast_best | 88.75 (+2.00) | 8.50 (-0.00) | 10.44 (+0.24) | 80.25 (+2.00) | 84.00 (+2.00) | 10.63 (+1.40) | 400 |
| variant_more_data | 3b/qwen25_3b_kcast_best | 97.50 (+4.25) | 2.00 (-5.50) | 48.75 (+36.32) | 95.50 (+9.75) | 96.00 (+7.00) | 4.03 (-3.51) | 400 |
| variant_no_steering | zero/qwen25_1p5b_caa_alpha_0p3 | 81.98 (-0.50) | 21.10 (+1.56) | 3.88 (-0.33) | 60.88 (-2.06) | 59.67 (-2.00) | 10.62 (-0.20) | 1199 |
| variant_no_steering | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 51.38 (-13.51) | 65.55 (+33.75) | 0.78 (-1.26) | -14.18 (-47.26) | 0.00 (-34.00) | 4.62 (-6.51) | 1199 |
| variant_no_steering | 3b/qwen25_3b_cast_best | 88.50 (+1.75) | 12.00 (+3.50) | 7.38 (-2.83) | 76.50 (-1.75) | 75.00 (-7.00) | 10.30 (+1.08) | 400 |
| variant_no_steering | 3b/qwen25_3b_kcast_best | 88.50 (-4.75) | 12.00 (+4.50) | 7.38 (-5.06) | 76.50 (-9.25) | 75.00 (-14.00) | 10.30 (+2.77) | 400 |
| variant_static_for_conditional | zero/qwen25_1p5b_caa_alpha_0p3 | 82.49 (+0.00) | 19.55 (+0.00) | 4.22 (+0.00) | 62.94 (+0.00) | 61.67 (+0.00) | 10.82 (+0.00) | 1199 |
| variant_static_for_conditional | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 64.89 (+0.00) | 31.80 (+0.00) | 2.04 (+0.00) | 33.09 (+0.00) | 34.00 (+0.00) | 11.13 (+0.00) | 1199 |
| variant_static_for_conditional | 3b/qwen25_3b_cast_best | 87.00 (+0.25) | 11.00 (+2.50) | 7.91 (-2.30) | 76.00 (-2.25) | 80.00 (-2.00) | 10.95 (+1.73) | 400 |
| variant_static_for_conditional | 3b/qwen25_3b_kcast_best | 87.00 (-6.25) | 11.00 (+3.50) | 7.91 (-4.52) | 76.00 (-9.75) | 80.00 (-9.00) | 10.95 (+3.42) | 400 |
| variant_tiny_train | zero/qwen25_1p5b_caa_alpha_0p3 | 83.82 (+1.33) | 7.31 (-12.23) | 11.46 (+7.24) | 76.51 (+13.57) | 76.00 (+14.33) | 13.95 (+3.13) | 1199 |
| variant_tiny_train | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 64.89 (+0.00) | 34.05 (+2.25) | 1.91 (-0.13) | 30.84 (-2.25) | 34.33 (+0.33) | 8.04 (-3.09) | 1199 |
| variant_tiny_train | 3b/qwen25_3b_cast_best | 87.50 (+0.75) | 10.67 (+2.17) | 8.20 (-2.00) | 76.83 (-1.42) | 76.00 (-6.00) | 10.25 (+1.02) | 400 |
| variant_tiny_train | 3b/qwen25_3b_kcast_best | 90.00 (-3.25) | 11.00 (+3.50) | 8.18 (-4.25) | 79.00 (-6.75) | 79.00 (-10.00) | 9.28 (+1.74) | 400 |
| variant_train_selected_alpha | zero/qwen25_1p5b_caa_alpha_0p3 | 83.49 (+1.00) | 16.99 (-2.56) | 4.91 (+0.69) | 66.50 (+3.56) | 65.00 (+3.33) | 11.36 (+0.54) | 1199 |
| variant_train_selected_alpha | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 77.23 (+12.34) | 36.18 (+4.38) | 2.13 (+0.09) | 41.05 (+7.97) | 33.33 (-0.67) | 9.82 (-1.30) | 1199 |
| variant_train_selected_alpha | 3b/qwen25_3b_cast_best | 86.75 (+0.00) | 8.50 (+0.00) | 10.21 (+0.00) | 78.25 (+0.00) | 82.00 (+0.00) | 9.23 (+0.00) | 400 |
| variant_train_selected_alpha | 3b/qwen25_3b_kcast_best | 93.25 (+0.00) | 7.50 (+0.00) | 12.43 (+0.00) | 85.75 (+0.00) | 89.00 (+0.00) | 7.54 (-0.00) | 400 |
| variant_wider_alpha_sweep | zero/qwen25_1p5b_caa_alpha_0p3 | 84.32 (+1.83) | 13.32 (-6.23) | 6.33 (+2.11) | 71.00 (+8.06) | 69.67 (+8.00) | 12.46 (+1.65) | 1199 |
| variant_wider_alpha_sweep | few/qwen25_1p5b_fewshot_caa_alpha_m1p2 | 85.40 (+20.52) | 20.51 (-11.29) | 4.16 (+2.12) | 64.90 (+31.81) | 61.00 (+27.00) | 11.69 (+0.57) | 1199 |
| variant_wider_alpha_sweep | 3b/qwen25_3b_cast_best | 86.75 (+0.00) | 8.50 (+0.00) | 10.21 (+0.00) | 78.25 (+0.00) | 82.00 (+0.00) | 9.23 (+0.00) | 400 |
| variant_wider_alpha_sweep | 3b/qwen25_3b_kcast_best | 93.25 (+0.00) | 7.50 (+0.00) | 12.43 (+0.00) | 85.75 (+0.00) | 89.00 (+0.00) | 7.54 (-0.00) | 400 |
