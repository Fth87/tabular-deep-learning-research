# Fine-tuning TabPFN 3.5

Peringkat memakai metrik validasi tiap dataset. Epoch 0 adalah checkpoint awal.

## nhanes · 1% · qwk_calibrated ↑

| Metode | Val | Test | Perbaikan test vs TabPFN | Menang test | Epoch per seed |
|---|---:|---:|---:|---:|---|
| full | 0.2601 ± 0.0047 | 0.2661 ± 0.0012 | -0.0016 | 0/3 | 0, 0, 8 |
| head_only | 0.2592 ± 0.0066 | 0.2677 ± 0.0016 | +0.0000 | 0/3 | 0, 8, 0 |
| tabpfn | 0.2588 ± 0.0065 | 0.2677 ± 0.0016 | +0.0000 | 0/3 | 0, 0, 0 |
| diagscale | 0.2588 ± 0.0065 | 0.2677 ± 0.0016 | +0.0000 | 0/3 | 0, 0, 0 |

## nhanes · 10% · qwk_calibrated ↑

| Metode | Val | Test | Perbaikan test vs TabPFN | Menang test | Epoch per seed |
|---|---:|---:|---:|---:|---|
| full | 0.3621 ± 0.0068 | 0.3384 ± 0.0046 | -0.0002 | 0/3 | 0, 20, 0 |
| tabpfn | 0.3555 ± 0.0045 | 0.3386 ± 0.0048 | +0.0000 | 0/3 | 0, 0, 0 |
| head_only | 0.3555 ± 0.0045 | 0.3386 ± 0.0048 | +0.0000 | 0/3 | 0, 0, 0 |
| diagscale | 0.3555 ± 0.0045 | 0.3386 ± 0.0048 | +0.0000 | 0/3 | 0, 0, 0 |

## nhanes · 30% · qwk_calibrated ↑

| Metode | Val | Test | Perbaikan test vs TabPFN | Menang test | Epoch per seed |
|---|---:|---:|---:|---:|---|
| full | 0.3982 ± 0.0072 | 0.4192 ± 0.0054 | -0.0057 | 0/3 | 0, 12, 4 |
| tabpfn | 0.3917 ± 0.0027 | 0.4250 ± 0.0039 | +0.0000 | 0/3 | 0, 0, 0 |
| head_only | 0.3917 ± 0.0027 | 0.4250 ± 0.0039 | +0.0000 | 0/3 | 0, 0, 0 |
| diagscale | 0.3917 ± 0.0027 | 0.4250 ± 0.0039 | +0.0000 | 0/3 | 0, 0, 0 |

## pendigits · 1% · macro_f1 ↑

| Metode | Val | Test | Perbaikan test vs TabPFN | Menang test | Epoch per seed |
|---|---:|---:|---:|---:|---|
| full | 0.9122 ± 0.0033 | 0.8720 ± 0.0025 | +0.0016 | 2/3 | 0, 4, 20 |
| tabpfn | 0.9103 ± 0.0047 | 0.8704 ± 0.0016 | +0.0000 | 0/3 | 0, 0, 0 |
| head_only | 0.9103 ± 0.0047 | 0.8704 ± 0.0016 | +0.0000 | 0/3 | 0, 0, 0 |
| diagscale | 0.9103 ± 0.0047 | 0.8704 ± 0.0016 | +0.0000 | 0/3 | 0, 0, 0 |

## pendigits · 10% · macro_f1 ↑

| Metode | Val | Test | Perbaikan test vs TabPFN | Menang test | Epoch per seed |
|---|---:|---:|---:|---:|---|
| tabpfn | 0.9891 ± 0.0004 | 0.9708 ± 0.0016 | +0.0000 | 0/3 | 0, 0, 0 |
| head_only | 0.9891 ± 0.0004 | 0.9708 ± 0.0016 | +0.0000 | 0/3 | 0, 0, 0 |
| diagscale | 0.9891 ± 0.0004 | 0.9708 ± 0.0016 | +0.0000 | 0/3 | 0, 0, 0 |
| full | 0.9891 ± 0.0004 | 0.9708 ± 0.0016 | +0.0000 | 0/3 | 0, 0, 0 |

## pendigits · 30% · macro_f1 ↑

| Metode | Val | Test | Perbaikan test vs TabPFN | Menang test | Epoch per seed |
|---|---:|---:|---:|---:|---|
| tabpfn | 0.9973 ± 0.0000 | 0.9841 ± 0.0004 | +0.0000 | 0/3 | 0, 0, 0 |
| head_only | 0.9973 ± 0.0000 | 0.9841 ± 0.0004 | +0.0000 | 0/3 | 0, 0, 0 |
| diagscale | 0.9973 ± 0.0000 | 0.9841 ± 0.0004 | +0.0000 | 0/3 | 0, 0, 0 |
| full | 0.9973 ± 0.0000 | 0.9841 ± 0.0004 | +0.0000 | 0/3 | 0, 0, 0 |

## superconductivity · 1% · mse ↓

| Metode | Val | Test | Perbaikan test vs TabPFN | Menang test | Epoch per seed |
|---|---:|---:|---:|---:|---|
| full | 277.5765 ± 13.0745 | 305.5030 ± 12.9216 | +14.9990 | 2/3 | 0, 20, 24 |
| head_only | 293.1541 ± 0.6949 | 320.4863 ± 0.1023 | +0.0158 | 1/3 | 0, 0, 24 |
| tabpfn | 293.1970 ± 0.7393 | 320.5020 ± 0.0961 | +0.0000 | 0/3 | 0, 0, 0 |
| diagscale | 293.1970 ± 0.7393 | 320.5020 ± 0.0961 | +0.0000 | 0/3 | 0, 0, 0 |

## superconductivity · 10% · mse ↓

| Metode | Val | Test | Perbaikan test vs TabPFN | Menang test | Epoch per seed |
|---|---:|---:|---:|---:|---|
| head_only | 149.6223 ± 0.1384 | 163.2516 ± 0.2668 | +0.1120 | 3/3 | 24, 24, 24 |
| diagscale | 149.7944 ± 0.0622 | 163.3617 ± 0.2495 | +0.0019 | 3/3 | 24, 24, 24 |
| tabpfn | 149.7972 ± 0.0602 | 163.3636 ± 0.2484 | +0.0000 | 0/3 | 0, 0, 0 |
| full | 149.7972 ± 0.0602 | 163.3636 ± 0.2484 | +0.0000 | 0/3 | 0, 0, 0 |

## superconductivity · 30% · mse ↓

| Metode | Val | Test | Perbaikan test vs TabPFN | Menang test | Epoch per seed |
|---|---:|---:|---:|---:|---|
| head_only | 105.2622 ± 1.0378 | 116.2021 ± 0.4395 | +0.1969 | 3/3 | 24, 24, 20 |
| diagscale | 105.4506 ± 1.0388 | 116.3965 ± 0.4985 | +0.0025 | 3/3 | 16, 24, 24 |
| tabpfn | 105.4531 ± 1.0393 | 116.3990 ± 0.4998 | +0.0000 | 0/3 | 0, 0, 0 |
| full | 105.4531 ± 1.0393 | 116.3990 ± 0.4998 | +0.0000 | 0/3 | 0, 0, 0 |

