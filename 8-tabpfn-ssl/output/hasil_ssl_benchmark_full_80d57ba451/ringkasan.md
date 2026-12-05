# SSL TabPFN · perbandingan subset label

Bobot dipilih pada validation-selection. Validation-audit dan test memakai bobot tersebut.

## nhanes · 1% · qwk_calibrated ↑

| Metode | Val select | Val audit | Test | Perbaikan vs TabPFN | Menang per mask |
|---|---:|---:|---:|---:|---:|
| ssl_ensemble | 0.2285 | 0.2142 | 0.2320 | +0.0109 | 4/5 |
| graph_ssl | 0.2227 | 0.2077 | 0.2273 | +0.0062 | 2/5 |
| supervised_ensemble | 0.2079 | 0.2131 | 0.2357 | +0.0146 | 3/5 |
| residual_ssl | 0.2079 | 0.2139 | 0.2312 | +0.0100 | 2/5 |
| residual_labeled | 0.2074 | 0.2122 | 0.2360 | +0.0148 | 3/5 |
| selftrain_graph | 0.2042 | 0.2166 | 0.2236 | +0.0024 | 3/5 |
| selftrain_teacher | 0.2026 | 0.2129 | 0.2302 | +0.0090 | 2/5 |
| tabpfn | 0.1937 | 0.2077 | 0.2211 | +0.0000 | 0/5 |

- `ssl_ensemble` vs `tabpfn` pada test. Selisih +0.0109, menang pada 4/5 mask.
- `ssl_ensemble` vs `supervised_ensemble` pada test. Selisih -0.0037, menang pada 2/5 mask.
- `residual_ssl` vs `residual_labeled` pada test. Selisih -0.0048, menang pada 2/5 mask.
- `selftrain_graph` vs `selftrain_teacher` pada test. Selisih -0.0066, menang pada 2/5 mask.

## nhanes · 10% · qwk_calibrated ↑

| Metode | Val select | Val audit | Test | Perbaikan vs TabPFN | Menang per mask |
|---|---:|---:|---:|---:|---:|
| ssl_ensemble | 0.3744 | 0.3518 | 0.3681 | -0.0048 | 1/5 |
| supervised_ensemble | 0.3676 | 0.3530 | 0.3655 | -0.0074 | 0/5 |
| residual_labeled | 0.3676 | 0.3530 | 0.3655 | -0.0074 | 0/5 |
| residual_ssl | 0.3650 | 0.3540 | 0.3708 | -0.0020 | 1/5 |
| graph_ssl | 0.3628 | 0.3533 | 0.3717 | -0.0012 | 2/5 |
| selftrain_teacher | 0.3613 | 0.3603 | 0.3722 | -0.0007 | 1/5 |
| selftrain_graph | 0.3613 | 0.3600 | 0.3741 | +0.0013 | 1/5 |
| tabpfn | 0.3581 | 0.3625 | 0.3729 | +0.0000 | 0/5 |

- `ssl_ensemble` vs `tabpfn` pada test. Selisih -0.0048, menang pada 1/5 mask.
- `ssl_ensemble` vs `supervised_ensemble` pada test. Selisih +0.0026, menang pada 2/5 mask.
- `residual_ssl` vs `residual_labeled` pada test. Selisih +0.0053, menang pada 2/5 mask.
- `selftrain_graph` vs `selftrain_teacher` pada test. Selisih +0.0020, menang pada 2/5 mask.

## nhanes · 30% · qwk_calibrated ↑

| Metode | Val select | Val audit | Test | Perbaikan vs TabPFN | Menang per mask |
|---|---:|---:|---:|---:|---:|
| ssl_ensemble | 0.4055 | 0.3775 | 0.4056 | +0.0014 | 3/5 |
| residual_ssl | 0.4008 | 0.3841 | 0.4047 | +0.0005 | 2/5 |
| graph_ssl | 0.4008 | 0.3888 | 0.3992 | -0.0050 | 0/5 |
| supervised_ensemble | 0.3992 | 0.3816 | 0.4025 | -0.0017 | 0/5 |
| selftrain_teacher | 0.3987 | 0.3819 | 0.4052 | +0.0010 | 2/5 |
| residual_labeled | 0.3971 | 0.3836 | 0.4026 | -0.0016 | 0/5 |
| selftrain_graph | 0.3971 | 0.3817 | 0.4076 | +0.0034 | 2/5 |
| tabpfn | 0.3950 | 0.3841 | 0.4042 | +0.0000 | 0/5 |

- `ssl_ensemble` vs `tabpfn` pada test. Selisih +0.0014, menang pada 3/5 mask.
- `ssl_ensemble` vs `supervised_ensemble` pada test. Selisih +0.0031, menang pada 3/5 mask.
- `residual_ssl` vs `residual_labeled` pada test. Selisih +0.0021, menang pada 2/5 mask.
- `selftrain_graph` vs `selftrain_teacher` pada test. Selisih +0.0024, menang pada 3/5 mask.

## pendigits · 1% · macro_f1 ↑

| Metode | Val select | Val audit | Test | Perbaikan vs TabPFN | Menang per mask |
|---|---:|---:|---:|---:|---:|
| ssl_ensemble | 0.9319 | 0.9261 | 0.8948 | +0.0460 | 5/5 |
| graph_ssl | 0.9316 | 0.9282 | 0.8967 | +0.0479 | 5/5 |
| residual_ssl | 0.9136 | 0.9105 | 0.8775 | +0.0287 | 5/5 |
| selftrain_teacher | 0.9019 | 0.8972 | 0.8572 | +0.0084 | 4/5 |
| selftrain_graph | 0.9019 | 0.8972 | 0.8572 | +0.0084 | 4/5 |
| supervised_ensemble | 0.9010 | 0.8966 | 0.8561 | +0.0073 | 5/5 |
| residual_labeled | 0.8976 | 0.8922 | 0.8522 | +0.0034 | 4/5 |
| tabpfn | 0.8938 | 0.8900 | 0.8488 | +0.0000 | 0/5 |

- `ssl_ensemble` vs `tabpfn` pada test. Selisih +0.0460, menang pada 5/5 mask.
- `ssl_ensemble` vs `supervised_ensemble` pada test. Selisih +0.0386, menang pada 5/5 mask.
- `residual_ssl` vs `residual_labeled` pada test. Selisih +0.0252, menang pada 5/5 mask.
- `selftrain_graph` vs `selftrain_teacher` pada test. Selisih +0.0000, menang pada 0/5 mask.

## pendigits · 10% · macro_f1 ↑

| Metode | Val select | Val audit | Test | Perbaikan vs TabPFN | Menang per mask |
|---|---:|---:|---:|---:|---:|
| ssl_ensemble | 0.9954 | 0.9894 | 0.9744 | -0.0018 | 1/5 |
| supervised_ensemble | 0.9943 | 0.9896 | 0.9753 | -0.0009 | 1/5 |
| graph_ssl | 0.9943 | 0.9886 | 0.9746 | -0.0015 | 1/5 |
| selftrain_teacher | 0.9935 | 0.9899 | 0.9763 | +0.0001 | 2/5 |
| selftrain_graph | 0.9935 | 0.9899 | 0.9763 | +0.0001 | 2/5 |
| residual_labeled | 0.9924 | 0.9896 | 0.9761 | -0.0001 | 0/5 |
| residual_ssl | 0.9924 | 0.9896 | 0.9761 | -0.0001 | 0/5 |
| tabpfn | 0.9922 | 0.9896 | 0.9762 | +0.0000 | 0/5 |

- `ssl_ensemble` vs `tabpfn` pada test. Selisih -0.0018, menang pada 1/5 mask.
- `ssl_ensemble` vs `supervised_ensemble` pada test. Selisih -0.0009, menang pada 1/5 mask.
- `residual_ssl` vs `residual_labeled` pada test. Selisih +0.0000, menang pada 0/5 mask.
- `selftrain_graph` vs `selftrain_teacher` pada test. Selisih +0.0000, menang pada 0/5 mask.

## pendigits · 30% · macro_f1 ↑

| Metode | Val select | Val audit | Test | Perbaikan vs TabPFN | Menang per mask |
|---|---:|---:|---:|---:|---:|
| supervised_ensemble | 0.9981 | 0.9957 | 0.9847 | -0.0002 | 1/5 |
| graph_ssl | 0.9981 | 0.9957 | 0.9848 | -0.0000 | 1/5 |
| ssl_ensemble | 0.9981 | 0.9957 | 0.9847 | -0.0002 | 1/5 |
| residual_labeled | 0.9973 | 0.9957 | 0.9848 | +0.0000 | 0/5 |
| selftrain_teacher | 0.9973 | 0.9957 | 0.9849 | +0.0001 | 1/5 |
| selftrain_graph | 0.9973 | 0.9957 | 0.9849 | +0.0001 | 1/5 |
| tabpfn | 0.9970 | 0.9957 | 0.9848 | +0.0000 | 0/5 |
| residual_ssl | 0.9970 | 0.9957 | 0.9848 | +0.0000 | 0/5 |

- `ssl_ensemble` vs `tabpfn` pada test. Selisih -0.0002, menang pada 1/5 mask.
- `ssl_ensemble` vs `supervised_ensemble` pada test. Selisih +0.0000, menang pada 0/5 mask.
- `residual_ssl` vs `residual_labeled` pada test. Selisih +0.0000, menang pada 0/5 mask.
- `selftrain_graph` vs `selftrain_teacher` pada test. Selisih +0.0000, menang pada 0/5 mask.

## superconductivity · 1% · mse ↓

| Metode | Val select | Val audit | Test | Perbaikan vs TabPFN | Menang per mask |
|---|---:|---:|---:|---:|---:|
| ssl_ensemble | 276.9495 | 274.8527 | 311.0796 | +0.3795 | 4/5 |
| selftrain_graph | 277.3957 | 274.7856 | 310.7318 | +0.7273 | 2/5 |
| supervised_ensemble | 277.4861 | 274.1548 | 311.2062 | +0.2530 | 2/5 |
| residual_labeled | 277.6085 | 274.3371 | 311.3665 | +0.0926 | 1/5 |
| selftrain_teacher | 277.7244 | 275.2696 | 311.9671 | -0.5080 | 1/5 |
| tabpfn | 278.0853 | 274.5792 | 311.4591 | +0.0000 | 0/5 |
| residual_ssl | 278.0853 | 274.5792 | 311.4591 | +0.0000 | 0/5 |
| graph_ssl | 278.0853 | 274.5792 | 311.4591 | +0.0000 | 0/5 |

- `ssl_ensemble` vs `tabpfn` pada test. Selisih +0.3795, menang pada 4/5 mask.
- `ssl_ensemble` vs `supervised_ensemble` pada test. Selisih +0.1265, menang pada 3/5 mask.
- `residual_ssl` vs `residual_labeled` pada test. Selisih -0.0926, menang pada 0/5 mask.
- `selftrain_graph` vs `selftrain_teacher` pada test. Selisih +1.2353, menang pada 3/5 mask.

## superconductivity · 10% · mse ↓

| Metode | Val select | Val audit | Test | Perbaikan vs TabPFN | Menang per mask |
|---|---:|---:|---:|---:|---:|
| ssl_ensemble | 143.6559 | 154.5026 | 164.2170 | +0.0066 | 2/5 |
| supervised_ensemble | 143.7054 | 154.7062 | 164.1934 | +0.0302 | 1/5 |
| selftrain_teacher | 143.7300 | 154.4653 | 164.2472 | -0.0236 | 1/5 |
| tabpfn | 143.7796 | 154.6689 | 164.2236 | +0.0000 | 0/5 |
| residual_labeled | 143.7796 | 154.6689 | 164.2236 | +0.0000 | 0/5 |
| residual_ssl | 143.7796 | 154.6689 | 164.2236 | +0.0000 | 0/5 |
| graph_ssl | 143.7796 | 154.6689 | 164.2236 | +0.0000 | 0/5 |
| selftrain_graph | 143.7796 | 154.6689 | 164.2236 | +0.0000 | 0/5 |

- `ssl_ensemble` vs `tabpfn` pada test. Selisih +0.0066, menang pada 2/5 mask.
- `ssl_ensemble` vs `supervised_ensemble` pada test. Selisih -0.0236, menang pada 1/5 mask.
- `residual_ssl` vs `residual_labeled` pada test. Selisih +0.0000, menang pada 0/5 mask.
- `selftrain_graph` vs `selftrain_teacher` pada test. Selisih +0.0236, menang pada 1/5 mask.

## superconductivity · 30% · mse ↓

| Metode | Val select | Val audit | Test | Perbaikan vs TabPFN | Menang per mask |
|---|---:|---:|---:|---:|---:|
| ssl_ensemble | 108.2810 | 109.0872 | 115.4365 | -0.0119 | 1/5 |
| selftrain_teacher | 108.2912 | 109.0990 | 115.4598 | -0.0352 | 1/5 |
| selftrain_graph | 108.5642 | 109.1698 | 115.3699 | +0.0547 | 2/5 |
| supervised_ensemble | 108.7156 | 109.3057 | 115.3718 | +0.0527 | 1/5 |
| residual_labeled | 108.7156 | 109.3057 | 115.3718 | +0.0527 | 1/5 |
| tabpfn | 108.7218 | 109.3244 | 115.4246 | +0.0000 | 0/5 |
| residual_ssl | 108.7218 | 109.3244 | 115.4246 | +0.0000 | 0/5 |
| graph_ssl | 108.7218 | 109.3244 | 115.4246 | +0.0000 | 0/5 |

- `ssl_ensemble` vs `tabpfn` pada test. Selisih -0.0119, menang pada 1/5 mask.
- `ssl_ensemble` vs `supervised_ensemble` pada test. Selisih -0.0646, menang pada 1/5 mask.
- `residual_ssl` vs `residual_labeled` pada test. Selisih -0.0527, menang pada 0/5 mask.
- `selftrain_graph` vs `selftrain_teacher` pada test. Selisih +0.0899, menang pada 2/5 mask.

