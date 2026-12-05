# TabPFN 3.5: distilasi dan RankUp

Skor diurutkan menurut rerata validation. Test mengikuti metode yang sama.
NHANES memakai QWK terkalibrasi; QWK mentah, Ordinal MAE, akurasi, dan Spearman ada di skor_per_run.csv.

## nhanes · 1% label · qwk_calibrated

| Metode | Seed | Validation ± SD | Test |
|---|---:|---:|---:|
| mlp_rankup_distill | 3 | 0.2906 ± 0.0095 | 0.2811 |
| tabm_distill_hidden | 3 | 0.2897 ± 0.0053 | 0.2636 |
| tabm_distill | 3 | 0.2884 ± 0.0072 | 0.2777 |
| mlp_rankup_distill_hidden | 3 | 0.2845 ± 0.0066 | 0.2707 |
| mlp_distill_hidden | 3 | 0.2832 ± 0.0075 | 0.2645 |
| mlp_distill | 3 | 0.2788 ± 0.0054 | 0.2744 |
| mlp_rankup_distill_embedding | 3 | 0.2706 ± 0.0068 | 0.2673 |
| mlp_distill_embedding | 3 | 0.2688 ± 0.0008 | 0.2650 |
| tabpfn | 3 | 0.2645 ± 0.0096 | 0.2741 |
| linear_distill | 3 | 0.2540 ± 0.0294 | 0.2447 |
| mlp_sup | 3 | 0.2470 ± 0.0860 | 0.2272 |
| mlp_rankup | 3 | 0.2449 ± 0.0780 | 0.2360 |
| mlp_rankup_hidden | 3 | 0.2449 ± 0.0623 | 0.2345 |
| linear_sup | 3 | 0.1843 ± 0.0989 | 0.1819 |
| tabm_sup | 3 | 0.1730 ± 0.1194 | 0.1594 |

## nhanes · 10% label · qwk_calibrated

| Metode | Seed | Validation ± SD | Test |
|---|---:|---:|---:|
| linear_distill | 3 | 0.3760 ± 0.0062 | 0.3460 |
| linear_sup | 3 | 0.3743 ± 0.0062 | 0.3496 |
| tabm_distill_hidden | 3 | 0.3743 ± 0.0020 | 0.3426 |
| mlp_distill_embedding | 3 | 0.3738 ± 0.0045 | 0.3499 |
| tabm_distill | 3 | 0.3738 ± 0.0047 | 0.3450 |
| mlp_rankup_distill_embedding | 3 | 0.3730 ± 0.0067 | 0.3476 |
| mlp_distill_hidden | 3 | 0.3725 ± 0.0057 | 0.3467 |
| mlp_rankup | 3 | 0.3712 ± 0.0039 | 0.3417 |
| tabm_sup | 3 | 0.3712 ± 0.0035 | 0.3388 |
| mlp_rankup_distill_hidden | 3 | 0.3708 ± 0.0008 | 0.3395 |
| mlp_rankup_hidden | 3 | 0.3695 ± 0.0020 | 0.3434 |
| mlp_sup | 3 | 0.3690 ± 0.0027 | 0.3439 |
| mlp_distill | 3 | 0.3686 ± 0.0035 | 0.3396 |
| mlp_rankup_distill | 3 | 0.3686 ± 0.0035 | 0.3427 |
| tabpfn | 3 | 0.3521 ± 0.0027 | 0.3384 |

## nhanes · 30% label · qwk_calibrated

| Metode | Seed | Validation ± SD | Test |
|---|---:|---:|---:|
| mlp_rankup_distill_embedding | 3 | 0.4091 ± 0.0045 | 0.4130 |
| mlp_distill_embedding | 3 | 0.4065 ± 0.0073 | 0.4167 |
| tabm_sup | 3 | 0.4052 ± 0.0060 | 0.4132 |
| mlp_distill_hidden | 3 | 0.4030 ± 0.0027 | 0.4146 |
| mlp_rankup_distill_hidden | 3 | 0.4030 ± 0.0008 | 0.4157 |
| mlp_sup | 3 | 0.4026 ± 0.0086 | 0.4193 |
| mlp_rankup | 3 | 0.4026 ± 0.0073 | 0.4151 |
| tabm_distill_hidden | 3 | 0.4026 ± 0.0026 | 0.4124 |
| mlp_rankup_distill | 3 | 0.4017 ± 0.0027 | 0.4129 |
| mlp_rankup_hidden | 3 | 0.4004 ± 0.0087 | 0.4175 |
| linear_sup | 3 | 0.4000 ± 0.0104 | 0.4118 |
| linear_distill | 3 | 0.4000 ± 0.0060 | 0.4142 |
| tabm_distill | 3 | 0.4000 ± 0.0047 | 0.4162 |
| mlp_distill | 3 | 0.3987 ± 0.0026 | 0.4148 |
| tabpfn | 3 | 0.3926 ± 0.0015 | 0.4240 |

## pendigits · 1% label · macro_f1

| Metode | Seed | Validation ± SD | Test |
|---|---:|---:|---:|
| mlp_rankup_distill_embedding | 3 | 0.9186 ± 0.0028 | 0.8659 |
| mlp_distill_embedding | 3 | 0.9167 ± 0.0030 | 0.8678 |
| linear_distill | 3 | 0.9159 ± 0.0020 | 0.8747 |
| tabm_distill_hidden | 3 | 0.9145 ± 0.0012 | 0.8687 |
| mlp_rankup_distill_hidden | 3 | 0.9142 ± 0.0026 | 0.8720 |
| mlp_distill_hidden_weighted | 3 | 0.9137 ± 0.0017 | 0.8695 |
| mlp_distill_hidden | 3 | 0.9134 ± 0.0019 | 0.8688 |
| mlp_distill | 3 | 0.9123 ± 0.0010 | 0.8695 |
| mlp_rankup_distill | 3 | 0.9122 ± 0.0022 | 0.8677 |
| tabm_distill | 3 | 0.9121 ± 0.0009 | 0.8667 |
| tabpfn | 3 | 0.9092 ± 0.0023 | 0.8734 |
| mlp_rankup_hidden | 3 | 0.9089 ± 0.0146 | 0.8495 |
| mlp_rankup | 3 | 0.8960 ± 0.0131 | 0.8500 |
| linear_sup | 3 | 0.8909 ± 0.0102 | 0.8416 |
| mlp_sup_weighted | 3 | 0.8862 ± 0.0039 | 0.8422 |
| mlp_sup | 3 | 0.8833 ± 0.0029 | 0.8406 |
| tabm_sup | 3 | 0.8769 ± 0.0024 | 0.8286 |

## pendigits · 10% label · macro_f1

| Metode | Seed | Validation ± SD | Test |
|---|---:|---:|---:|
| tabm_distill | 3 | 0.9905 ± 0.0008 | 0.9658 |
| mlp_distill | 3 | 0.9903 ± 0.0010 | 0.9647 |
| mlp_rankup_distill | 3 | 0.9901 ± 0.0007 | 0.9642 |
| tabm_distill_hidden | 3 | 0.9901 ± 0.0006 | 0.9677 |
| mlp_rankup_distill_hidden | 3 | 0.9899 ± 0.0014 | 0.9670 |
| mlp_distill_hidden | 3 | 0.9897 ± 0.0010 | 0.9683 |
| mlp_distill_hidden_weighted | 3 | 0.9897 ± 0.0010 | 0.9678 |
| mlp_rankup_distill_embedding | 3 | 0.9892 ± 0.0004 | 0.9595 |
| mlp_distill_embedding | 3 | 0.9892 ± 0.0004 | 0.9598 |
| mlp_rankup_hidden | 3 | 0.9890 ± 0.0008 | 0.9607 |
| linear_distill | 3 | 0.9888 ± 0.0007 | 0.9624 |
| tabpfn | 3 | 0.9887 ± 0.0000 | 0.9703 |
| mlp_rankup | 3 | 0.9883 ± 0.0010 | 0.9587 |
| mlp_sup | 3 | 0.9881 ± 0.0011 | 0.9564 |
| mlp_sup_weighted | 3 | 0.9881 ± 0.0011 | 0.9562 |
| tabm_sup | 3 | 0.9877 ± 0.0010 | 0.9557 |
| linear_sup | 3 | 0.9877 ± 0.0017 | 0.9546 |

## pendigits · 30% label · macro_f1

| Metode | Seed | Validation ± SD | Test |
|---|---:|---:|---:|
| mlp_rankup_distill | 3 | 0.9980 ± 0.0000 | 0.9832 |
| mlp_rankup_distill_hidden | 3 | 0.9980 ± 0.0000 | 0.9830 |
| mlp_distill_hidden | 3 | 0.9978 ± 0.0004 | 0.9827 |
| mlp_distill_hidden_weighted | 3 | 0.9978 ± 0.0004 | 0.9828 |
| mlp_distill | 3 | 0.9978 ± 0.0004 | 0.9828 |
| tabm_distill | 3 | 0.9975 ± 0.0004 | 0.9833 |
| tabm_distill_hidden | 3 | 0.9973 ± 0.0007 | 0.9821 |
| linear_distill | 3 | 0.9973 ± 0.0007 | 0.9792 |
| mlp_distill_embedding | 3 | 0.9973 ± 0.0007 | 0.9762 |
| mlp_rankup | 3 | 0.9971 ± 0.0010 | 0.9805 |
| mlp_rankup_hidden | 3 | 0.9971 ± 0.0010 | 0.9820 |
| tabpfn | 3 | 0.9971 ± 0.0004 | 0.9841 |
| mlp_rankup_distill_embedding | 3 | 0.9971 ± 0.0008 | 0.9759 |
| mlp_sup_weighted | 3 | 0.9969 ± 0.0007 | 0.9807 |
| tabm_sup | 3 | 0.9969 ± 0.0004 | 0.9787 |
| linear_sup | 3 | 0.9969 ± 0.0010 | 0.9782 |
| mlp_sup | 3 | 0.9969 ± 0.0008 | 0.9817 |

## superconductivity · 1% label · mse

| Metode | Seed | Validation ± SD | Test |
|---|---:|---:|---:|
| mlp_rankup_distill | 3 | 281.6584 ± 4.3917 | 312.5824 |
| mlp_distill | 3 | 281.9223 ± 5.3958 | 312.7107 |
| tabm_distill | 3 | 283.7480 ± 3.1806 | 312.7963 |
| tabpfn | 3 | 288.0651 ± 1.1058 | 318.1292 |
| linear_distill | 3 | 290.0443 ± 4.6483 | 315.6024 |
| mlp_distill_embedding | 3 | 295.6071 ± 7.2275 | 326.4962 |
| linear_sup | 3 | 298.0116 ± 3.9062 | 320.8753 |
| mlp_rankup_distill_embedding | 3 | 298.3751 ± 8.6898 | 328.7475 |
| tabm_sup | 3 | 304.5157 ± 6.6778 | 325.3793 |
| mlp_sup | 3 | 306.0565 ± 8.3560 | 331.2539 |
| mlp_rankup_hidden | 3 | 307.9907 ± 5.0892 | 333.0978 |
| mlp_rankup | 3 | 310.2281 ± 8.1631 | 334.8667 |
| tabm_distill_hidden | 3 | 369.2705 ± 40.1535 | 402.2014 |
| mlp_rankup_distill_hidden | 3 | 401.0734 ± 40.3994 | 430.9123 |
| mlp_distill_hidden | 3 | 402.7003 ± 44.0909 | 433.8369 |

## superconductivity · 10% label · mse

| Metode | Seed | Validation ± SD | Test |
|---|---:|---:|---:|
| tabm_distill | 3 | 149.6554 ± 1.3972 | 161.8750 |
| tabpfn | 3 | 150.0316 ± 0.0987 | 163.3623 |
| mlp_distill | 3 | 150.0860 ± 1.3151 | 162.2265 |
| mlp_rankup_distill | 3 | 150.5986 ± 1.6155 | 164.1366 |
| linear_distill | 3 | 151.2334 ± 1.9591 | 161.6431 |
| mlp_sup | 3 | 152.0610 ± 4.1844 | 164.4635 |
| mlp_distill_embedding | 3 | 152.1938 ± 1.6562 | 164.7567 |
| mlp_rankup | 3 | 152.2575 ± 3.7323 | 165.2214 |
| tabm_sup | 3 | 152.8365 ± 3.1772 | 165.3823 |
| mlp_rankup_hidden | 3 | 153.0467 ± 4.3439 | 165.6048 |
| linear_sup | 3 | 153.3094 ± 3.4522 | 163.3662 |
| mlp_rankup_distill_embedding | 3 | 153.4512 ± 1.2623 | 166.9674 |
| mlp_rankup_distill_hidden | 3 | 172.5674 ± 4.2501 | 183.9907 |
| mlp_distill_hidden | 3 | 174.1750 ± 8.0822 | 183.2419 |
| tabm_distill_hidden | 3 | 175.9152 ± 9.6169 | 187.7574 |

## superconductivity · 30% label · mse

| Metode | Seed | Validation ± SD | Test |
|---|---:|---:|---:|
| mlp_rankup_distill | 3 | 104.8209 ± 0.8295 | 116.9945 |
| mlp_distill | 3 | 105.0083 ± 0.9916 | 116.3743 |
| tabm_distill | 3 | 105.1906 ± 0.9084 | 116.8458 |
| tabpfn | 3 | 105.5832 ± 1.1296 | 116.4144 |
| linear_distill | 3 | 106.4213 ± 0.8887 | 115.5294 |
| tabm_sup | 3 | 106.5297 ± 3.1437 | 117.9013 |
| mlp_rankup_hidden | 3 | 106.5641 ± 2.0520 | 118.0334 |
| mlp_sup | 3 | 106.8257 ± 3.2795 | 118.5986 |
| mlp_rankup | 3 | 106.8412 ± 2.1426 | 119.9193 |
| mlp_distill_embedding | 3 | 106.8619 ± 2.9908 | 118.1844 |
| mlp_rankup_distill_embedding | 3 | 107.0982 ± 2.4473 | 120.3659 |
| linear_sup | 3 | 107.2212 ± 0.9674 | 116.1289 |
| tabm_distill_hidden | 3 | 125.5581 ± 16.8602 | 128.0228 |
| mlp_rankup_distill_hidden | 3 | 131.3523 ± 7.1781 | 138.3391 |
| mlp_distill_hidden | 3 | 137.4375 ± 8.7380 | 147.0056 |

