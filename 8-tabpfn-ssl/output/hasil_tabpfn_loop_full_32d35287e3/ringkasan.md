# Hasil CF-MIC dan self-training loop

Seed ringkasan: 42, 123, 456. NHANES memakai QWK terkalibrasi.

| Dataset | Label % | Komponen | Pilihan validation | Val | Test | Δ test vs TabPFN |
|---|---|---|---|---|---|---|
| nhanes | 1 | TabPFN-3.5 label-only | tabpfn | 0.2645 | 0.2741 | +0.0000 |
| nhanes | 1 | Loop hard | tabpfn_loop_hard_k2 | 0.2331 | 0.2350 | -0.0390 |
| nhanes | 1 | Loop sample | tabpfn_loop_sample_k2 | 0.1067 | 0.1307 | -0.1433 |
| nhanes | 1 | CF-MIC utama | tabpfn_cfmic_sample_m4 | 0.2178 | 0.2023 | -0.0718 |
| nhanes | 1 | terbaik tabpfn | tabpfn | 0.2645 | 0.2741 | +0.0000 |
| nhanes | 10 | TabPFN-3.5 label-only | tabpfn | 0.3521 | 0.3384 | +0.0000 |
| nhanes | 10 | Loop hard | tabpfn_loop_hard_k2 | 0.3634 | 0.3341 | -0.0042 |
| nhanes | 10 | Loop sample | tabpfn_loop_sample_k2 | 0.3307 | 0.3381 | -0.0003 |
| nhanes | 10 | CF-MIC utama | tabpfn_cfmic_sample_m4 | 0.3455 | 0.3371 | -0.0013 |
| nhanes | 10 | terbaik tabpfn | tabpfn_loop_hard_k1 | 0.3643 | 0.3323 | -0.0060 |
| nhanes | 30 | TabPFN-3.5 label-only | tabpfn | 0.3926 | 0.4240 | +0.0000 |
| nhanes | 30 | Loop hard | tabpfn_loop_hard_k2 | 0.3643 | 0.4017 | -0.0223 |
| nhanes | 30 | Loop sample | tabpfn_loop_sample_k2 | 0.3751 | 0.4043 | -0.0197 |
| nhanes | 30 | CF-MIC utama | tabpfn_cfmic_sample_m4 | 0.3913 | 0.4132 | -0.0108 |
| nhanes | 30 | terbaik tabpfn | tabpfn_cfmic_sample_m3 | 0.3969 | 0.4161 | -0.0079 |
| pendigits | 1 | TabPFN-3.5 label-only | tabpfn | 0.9092 | 0.8734 | +0.0000 |
| pendigits | 1 | Loop hard | tabpfn_loop_hard_k2 | 0.9205 | 0.8802 | +0.0068 |
| pendigits | 1 | Loop sample | tabpfn_loop_sample_k2 | 0.8757 | 0.8481 | -0.0253 |
| pendigits | 1 | CF-MIC utama | tabpfn_cfmic_sample_m4 | 0.9161 | 0.8718 | -0.0016 |
| pendigits | 1 | terbaik tabpfn | tabpfn_loop_hard_k1 | 0.9205 | 0.8802 | +0.0068 |
| pendigits | 10 | TabPFN-3.5 label-only | tabpfn | 0.9887 | 0.9703 | +0.0000 |
| pendigits | 10 | Loop hard | tabpfn_loop_hard_k2 | 0.9920 | 0.9827 | +0.0124 |
| pendigits | 10 | Loop sample | tabpfn_loop_sample_k2 | 0.9900 | 0.9728 | +0.0025 |
| pendigits | 10 | CF-MIC utama | tabpfn_cfmic_sample_m4 | 0.9925 | 0.9769 | +0.0066 |
| pendigits | 10 | terbaik tabpfn | tabpfn_cfmic_sample_m4 | 0.9925 | 0.9769 | +0.0066 |
| pendigits | 30 | TabPFN-3.5 label-only | tabpfn | 0.9971 | 0.9841 | +0.0000 |
| pendigits | 30 | Loop hard | tabpfn_loop_hard_k2 | 0.9978 | 0.9885 | +0.0044 |
| pendigits | 30 | Loop sample | tabpfn_loop_sample_k2 | 0.9964 | 0.9863 | +0.0022 |
| pendigits | 30 | CF-MIC utama | tabpfn_cfmic_sample_m4 | 0.9975 | 0.9865 | +0.0024 |
| pendigits | 30 | terbaik tabpfn | tabpfn_cfmic_sample_m3 | 0.9978 | 0.9865 | +0.0024 |
| superconductivity | 1 | TabPFN-3.5 label-only | tabpfn | 288.0651 | 318.1292 | -0.0000 |
| superconductivity | 1 | Loop hard | tabpfn_loop_hard_k2 | 288.5035 | 318.8818 | -0.7526 |
| superconductivity | 1 | Loop sample | tabpfn_loop_sample_k2 | 296.9113 | 341.1427 | -23.0135 |
| superconductivity | 1 | CF-MIC utama | tabpfn_cfmic_sample_m4 | 291.8685 | 324.8587 | -6.7295 |
| superconductivity | 1 | terbaik tabpfn | tabpfn | 288.0651 | 318.1292 | -0.0000 |
| superconductivity | 10 | TabPFN-3.5 label-only | tabpfn | 150.0316 | 163.3623 | -0.0000 |
| superconductivity | 10 | Loop hard | tabpfn_loop_hard_k2 | 152.7786 | 164.6580 | -1.2957 |
| superconductivity | 10 | Loop sample | tabpfn_loop_sample_k2 | 162.5532 | 180.9783 | -17.6160 |
| superconductivity | 10 | CF-MIC utama | tabpfn_cfmic_sample_m4 | 158.1353 | 171.5700 | -8.2077 |
| superconductivity | 10 | terbaik tabpfn | tabpfn | 150.0316 | 163.3623 | -0.0000 |
| superconductivity | 30 | TabPFN-3.5 label-only | tabpfn | 105.5832 | 116.4144 | -0.0000 |
| superconductivity | 30 | Loop hard | tabpfn_loop_hard_k2 | 106.0191 | 117.7807 | -1.3663 |
| superconductivity | 30 | Loop sample | tabpfn_loop_sample_k2 | 118.6957 | 135.3812 | -18.9668 |
| superconductivity | 30 | CF-MIC utama | tabpfn_cfmic_sample_m4 | 109.2989 | 122.5399 | -6.1255 |
| superconductivity | 30 | terbaik tabpfn | tabpfn | 105.5832 | 116.4144 | -0.0000 |

## Pilot: tabpfn_cfmic_sample_m4 vs TabPFN langsung

Δ positif berarti membaik. Keputusan hanya memakai validasi.

| Dataset | Label % | Δ per seed (urutan di atas) | Rerata Δ | Keputusan |
|---|---:|---|---:|---|
| nhanes | 1 | -0.0170, -0.0967, -0.0261 | -0.0466 | Pakai TabPFN langsung |
| nhanes | 10 | +0.0065, -0.0157, -0.0105 | -0.0065 | Pakai TabPFN langsung |
| nhanes | 30 | +0.0065, +0.0026, -0.0131 | -0.0013 | Pakai TabPFN langsung |
| pendigits | 1 | -0.0062, +0.0207, +0.0060 | +0.0068 | Pakai TabPFN langsung |
| pendigits | 10 | +0.0054, +0.0033, +0.0028 | +0.0038 | Lolos |
| pendigits | 30 | +0.0000, +0.0007, +0.0007 | +0.0005 | Lolos |
| superconductivity | 1 | -20.6237, +12.7187, -3.5051 | -3.8034 | Pakai TabPFN langsung |
| superconductivity | 10 | -10.5605, -5.4294, -8.3212 | -8.1037 | Pakai TabPFN langsung |
| superconductivity | 30 | -5.8033, -5.4019, +0.0581 | -3.7157 | Pakai TabPFN langsung |

Pada 1% label, 0/3 dataset lolos. Target perluasan grid: minimal 2 dataset.
