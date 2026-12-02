# Eksperimen Graph SSL

## nhanes · qwk_calibrated ↑

Delta positif berarti metode memperbaiki skor.

### Jumlah cluster

| Algoritme | K otomatis | K pembanding | Kriteria |
|---|---:|---:|---|
| spectral | 12 | 10 | Eigengap terbesar |
| kmeans | 6 | 10 | Silhouette tertinggi |
| gmm | 32 | 10 | BIC terendah |

K otomatis memakai fitur train. Skor kandidat ada di `cluster_selection.json`.

### 1% label

| Metode | Val select | Val audit | Test | Δ vs TabPFN | Δ vs graf lama |
|---|---:|---:|---:|---:|---:|
| tabpfn | 0.1937 | 0.2077 | 0.2211 | +0.0000 | -0.0062 |
| graph_ssl_v1 | 0.2227 | 0.2077 | 0.2273 | +0.0062 | +0.0000 |
| supervised_multiview | 0.2522 | 0.2555 | 0.2675 | +0.0464 | +0.0403 |
| graph_path | 0.2174 | 0.2076 | 0.2294 | +0.0083 | +0.0021 |
| graph_raster | 0.1953 | 0.2142 | 0.2261 | +0.0049 | -0.0012 |
| graph_multiview | 0.2026 | 0.2013 | 0.2230 | +0.0018 | -0.0043 |
| graph_multiview_gated | 0.2053 | 0.2068 | 0.2259 | +0.0048 | -0.0014 |
| cluster_spectral_auto | 0.1979 | 0.2207 | 0.2271 | +0.0060 | -0.0002 |
| cluster_spectral_k10 | 0.2069 | 0.2149 | 0.2320 | +0.0108 | +0.0047 |
| cluster_kmeans_auto | 0.2227 | 0.2584 | 0.2546 | +0.0335 | +0.0274 |
| cluster_kmeans_k10 | 0.2264 | 0.2624 | 0.2597 | +0.0386 | +0.0324 |
| cluster_gmm_auto | 0.2137 | 0.2043 | 0.2036 | -0.0175 | -0.0237 |
| cluster_gmm_k10 | 0.2090 | 0.2063 | 0.2304 | +0.0093 | +0.0031 |
| graph_teacher_affinity | 0.2016 | 0.2110 | 0.2263 | +0.0052 | -0.0010 |

- validation_audit · `graph_multiview` vs `tabpfn` · -0.0064, menang 1/5 subset.
- test · `graph_multiview` vs `tabpfn` · +0.0018, menang 2/5 subset.
- validation_audit · `graph_multiview` vs `graph_ssl_v1` · -0.0064, menang 1/5 subset.
- test · `graph_multiview` vs `graph_ssl_v1` · -0.0043, menang 1/5 subset.
- validation_audit · `graph_multiview` vs `supervised_multiview` · -0.0542, menang 0/5 subset.
- test · `graph_multiview` vs `supervised_multiview` · -0.0446, menang 1/5 subset.
- validation_audit · `graph_multiview_gated` vs `tabpfn` · -0.0008, menang 2/5 subset.
- test · `graph_multiview_gated` vs `tabpfn` · +0.0048, menang 1/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_ssl_v1` · -0.0009, menang 1/5 subset.
- test · `graph_multiview_gated` vs `graph_ssl_v1` · -0.0014, menang 1/5 subset.
- validation_audit · `graph_multiview_gated` vs `supervised_multiview` · -0.0486, menang 0/5 subset.
- test · `graph_multiview_gated` vs `supervised_multiview` · -0.0416, menang 2/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_multiview` · +0.0055, menang 2/5 subset.
- test · `graph_multiview_gated` vs `graph_multiview` · +0.0030, menang 2/5 subset.
- validation_audit · `graph_teacher_affinity` vs `tabpfn` · +0.0033, menang 2/5 subset.
- test · `graph_teacher_affinity` vs `tabpfn` · +0.0052, menang 2/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0033, menang 2/5 subset.
- test · `graph_teacher_affinity` vs `graph_ssl_v1` · -0.0010, menang 1/5 subset.
- validation_audit · `graph_teacher_affinity` vs `supervised_multiview` · -0.0445, menang 1/5 subset.
- test · `graph_teacher_affinity` vs `supervised_multiview` · -0.0412, menang 2/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_multiview` · +0.0097, menang 3/5 subset.
- test · `graph_teacher_affinity` vs `graph_multiview` · +0.0034, menang 2/5 subset.
- validation_audit · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0130, menang 3/5 subset.
- test · `cluster_spectral_auto` vs `graph_ssl_v1` · -0.0002, menang 1/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `graph_ssl_v1` · +0.0507, menang 4/5 subset.
- test · `cluster_kmeans_auto` vs `graph_ssl_v1` · +0.0274, menang 4/5 subset.
- validation_audit · `cluster_gmm_auto` vs `graph_ssl_v1` · -0.0034, menang 2/5 subset.
- test · `cluster_gmm_auto` vs `graph_ssl_v1` · -0.0237, menang 0/5 subset.
- validation_audit · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0058, menang 2/5 subset.
- test · `cluster_spectral_auto` vs `cluster_spectral_k10` · -0.0048, menang 1/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · -0.0040, menang 2/5 subset.
- test · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · -0.0051, menang 2/5 subset.
- validation_audit · `cluster_gmm_auto` vs `cluster_gmm_k10` · -0.0020, menang 3/5 subset.
- test · `cluster_gmm_auto` vs `cluster_gmm_k10` · -0.0268, menang 0/5 subset.

### 10% label

| Metode | Val select | Val audit | Test | Δ vs TabPFN | Δ vs graf lama |
|---|---:|---:|---:|---:|---:|
| tabpfn | 0.3581 | 0.3625 | 0.3729 | +0.0000 | +0.0012 |
| graph_ssl_v1 | 0.3628 | 0.3533 | 0.3717 | -0.0012 | +0.0000 |
| supervised_multiview | 0.3660 | 0.3631 | 0.3741 | +0.0012 | +0.0024 |
| graph_path | 0.3623 | 0.3581 | 0.3717 | -0.0012 | -0.0000 |
| graph_raster | 0.3592 | 0.3576 | 0.3714 | -0.0015 | -0.0003 |
| graph_multiview | 0.3592 | 0.3602 | 0.3715 | -0.0013 | -0.0002 |
| graph_multiview_gated | 0.3597 | 0.3601 | 0.3721 | -0.0007 | +0.0005 |
| cluster_spectral_auto | 0.3581 | 0.3625 | 0.3729 | +0.0000 | +0.0012 |
| cluster_spectral_k10 | 0.3581 | 0.3625 | 0.3729 | +0.0000 | +0.0012 |
| cluster_kmeans_auto | 0.3602 | 0.3631 | 0.3695 | -0.0034 | -0.0022 |
| cluster_kmeans_k10 | 0.3607 | 0.3588 | 0.3703 | -0.0026 | -0.0014 |
| cluster_gmm_auto | 0.3602 | 0.3564 | 0.3588 | -0.0141 | -0.0129 |
| cluster_gmm_k10 | 0.3618 | 0.3587 | 0.3660 | -0.0069 | -0.0057 |
| graph_teacher_affinity | 0.3613 | 0.3606 | 0.3727 | -0.0002 | +0.0010 |

- validation_audit · `graph_multiview` vs `tabpfn` · -0.0024, menang 0/5 subset.
- test · `graph_multiview` vs `tabpfn` · -0.0013, menang 0/5 subset.
- validation_audit · `graph_multiview` vs `graph_ssl_v1` · +0.0069, menang 4/5 subset.
- test · `graph_multiview` vs `graph_ssl_v1` · -0.0002, menang 1/5 subset.
- validation_audit · `graph_multiview` vs `supervised_multiview` · -0.0030, menang 1/5 subset.
- test · `graph_multiview` vs `supervised_multiview` · -0.0026, menang 1/5 subset.
- validation_audit · `graph_multiview_gated` vs `tabpfn` · -0.0025, menang 0/5 subset.
- test · `graph_multiview_gated` vs `tabpfn` · -0.0007, menang 0/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_ssl_v1` · +0.0068, menang 4/5 subset.
- test · `graph_multiview_gated` vs `graph_ssl_v1` · +0.0005, menang 1/5 subset.
- validation_audit · `graph_multiview_gated` vs `supervised_multiview` · -0.0031, menang 1/5 subset.
- test · `graph_multiview_gated` vs `supervised_multiview` · -0.0020, menang 1/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_multiview` · -0.0001, menang 0/5 subset.
- test · `graph_multiview_gated` vs `graph_multiview` · +0.0006, menang 1/5 subset.
- validation_audit · `graph_teacher_affinity` vs `tabpfn` · -0.0019, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `tabpfn` · -0.0002, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0073, menang 4/5 subset.
- test · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0010, menang 2/5 subset.
- validation_audit · `graph_teacher_affinity` vs `supervised_multiview` · -0.0025, menang 1/5 subset.
- test · `graph_teacher_affinity` vs `supervised_multiview` · -0.0015, menang 1/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_multiview` · +0.0004, menang 1/5 subset.
- test · `graph_teacher_affinity` vs `graph_multiview` · +0.0011, menang 1/5 subset.
- validation_audit · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0092, menang 4/5 subset.
- test · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0012, menang 2/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `graph_ssl_v1` · +0.0098, menang 4/5 subset.
- test · `cluster_kmeans_auto` vs `graph_ssl_v1` · -0.0022, menang 1/5 subset.
- validation_audit · `cluster_gmm_auto` vs `graph_ssl_v1` · +0.0031, menang 3/5 subset.
- test · `cluster_gmm_auto` vs `graph_ssl_v1` · -0.0129, menang 1/5 subset.
- validation_audit · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0000, menang 0/5 subset.
- test · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · +0.0043, menang 2/5 subset.
- test · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · -0.0008, menang 1/5 subset.
- validation_audit · `cluster_gmm_auto` vs `cluster_gmm_k10` · -0.0023, menang 2/5 subset.
- test · `cluster_gmm_auto` vs `cluster_gmm_k10` · -0.0072, menang 3/5 subset.

### 30% label

| Metode | Val select | Val audit | Test | Δ vs TabPFN | Δ vs graf lama |
|---|---:|---:|---:|---:|---:|
| tabpfn | 0.3950 | 0.3841 | 0.4042 | +0.0000 | +0.0050 |
| graph_ssl_v1 | 0.4008 | 0.3888 | 0.3992 | -0.0050 | +0.0000 |
| supervised_multiview | 0.4008 | 0.3937 | 0.3987 | -0.0055 | -0.0005 |
| graph_path | 0.3997 | 0.3847 | 0.3975 | -0.0067 | -0.0017 |
| graph_raster | 0.3976 | 0.3870 | 0.4029 | -0.0014 | +0.0036 |
| graph_multiview | 0.4013 | 0.3867 | 0.3971 | -0.0072 | -0.0022 |
| graph_multiview_gated | 0.4013 | 0.3870 | 0.3981 | -0.0062 | -0.0012 |
| cluster_spectral_auto | 0.3950 | 0.3841 | 0.4042 | +0.0000 | +0.0050 |
| cluster_spectral_k10 | 0.3976 | 0.3902 | 0.3965 | -0.0078 | -0.0028 |
| cluster_kmeans_auto | 0.3982 | 0.3867 | 0.4022 | -0.0020 | +0.0030 |
| cluster_kmeans_k10 | 0.3976 | 0.3921 | 0.3984 | -0.0058 | -0.0008 |
| cluster_gmm_auto | 0.3960 | 0.3799 | 0.4023 | -0.0020 | +0.0030 |
| cluster_gmm_k10 | 0.4013 | 0.3855 | 0.3962 | -0.0081 | -0.0031 |
| graph_teacher_affinity | 0.3997 | 0.3883 | 0.3993 | -0.0049 | +0.0001 |

- validation_audit · `graph_multiview` vs `tabpfn` · +0.0026, menang 2/5 subset.
- test · `graph_multiview` vs `tabpfn` · -0.0072, menang 0/5 subset.
- validation_audit · `graph_multiview` vs `graph_ssl_v1` · -0.0021, menang 0/5 subset.
- test · `graph_multiview` vs `graph_ssl_v1` · -0.0022, menang 1/5 subset.
- validation_audit · `graph_multiview` vs `supervised_multiview` · -0.0070, menang 1/5 subset.
- test · `graph_multiview` vs `supervised_multiview` · -0.0017, menang 1/5 subset.
- validation_audit · `graph_multiview_gated` vs `tabpfn` · +0.0029, menang 2/5 subset.
- test · `graph_multiview_gated` vs `tabpfn` · -0.0062, menang 0/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_ssl_v1` · -0.0018, menang 0/5 subset.
- test · `graph_multiview_gated` vs `graph_ssl_v1` · -0.0012, menang 1/5 subset.
- validation_audit · `graph_multiview_gated` vs `supervised_multiview` · -0.0067, menang 1/5 subset.
- test · `graph_multiview_gated` vs `supervised_multiview` · -0.0006, menang 1/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_multiview` · +0.0003, menang 1/5 subset.
- test · `graph_multiview_gated` vs `graph_multiview` · +0.0010, menang 2/5 subset.
- validation_audit · `graph_teacher_affinity` vs `tabpfn` · +0.0042, menang 2/5 subset.
- test · `graph_teacher_affinity` vs `tabpfn` · -0.0049, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_ssl_v1` · -0.0005, menang 1/5 subset.
- test · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0001, menang 1/5 subset.
- validation_audit · `graph_teacher_affinity` vs `supervised_multiview` · -0.0054, menang 1/5 subset.
- test · `graph_teacher_affinity` vs `supervised_multiview` · +0.0006, menang 1/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_multiview` · +0.0016, menang 2/5 subset.
- test · `graph_teacher_affinity` vs `graph_multiview` · +0.0023, menang 2/5 subset.
- validation_audit · `cluster_spectral_auto` vs `graph_ssl_v1` · -0.0046, menang 0/5 subset.
- test · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0050, menang 2/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `graph_ssl_v1` · -0.0021, menang 0/5 subset.
- test · `cluster_kmeans_auto` vs `graph_ssl_v1` · +0.0030, menang 1/5 subset.
- validation_audit · `cluster_gmm_auto` vs `graph_ssl_v1` · -0.0088, menang 0/5 subset.
- test · `cluster_gmm_auto` vs `graph_ssl_v1` · +0.0030, menang 2/5 subset.
- validation_audit · `cluster_spectral_auto` vs `cluster_spectral_k10` · -0.0061, menang 0/5 subset.
- test · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0078, menang 2/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · -0.0054, menang 0/5 subset.
- test · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · +0.0038, menang 2/5 subset.
- validation_audit · `cluster_gmm_auto` vs `cluster_gmm_k10` · -0.0055, menang 1/5 subset.
- test · `cluster_gmm_auto` vs `cluster_gmm_k10` · +0.0061, menang 2/5 subset.


## pendigits · macro_f1 ↑

Delta positif berarti metode memperbaiki skor.

### Jumlah cluster

| Algoritme | K otomatis | K pembanding | Kriteria |
|---|---:|---:|---|
| spectral | 24 | 10 | Eigengap terbesar |
| kmeans | 10 | 10 | Silhouette tertinggi |
| gmm | 32 | 10 | BIC terendah |

K otomatis memakai fitur train. Skor kandidat ada di `cluster_selection.json`.

### 1% label

| Metode | Val select | Val audit | Test | Δ vs TabPFN | Δ vs graf lama |
|---|---:|---:|---:|---:|---:|
| tabpfn | 0.8938 | 0.8900 | 0.8488 | +0.0000 | -0.0479 |
| graph_ssl_v1 | 0.9316 | 0.9282 | 0.8967 | +0.0479 | +0.0000 |
| supervised_multiview | 0.9036 | 0.8965 | 0.8575 | +0.0087 | -0.0392 |
| graph_path | 0.9414 | 0.9403 | 0.9083 | +0.0595 | +0.0116 |
| graph_raster | 0.9445 | 0.9310 | 0.9114 | +0.0626 | +0.0147 |
| graph_multiview | 0.9579 | 0.9496 | 0.9290 | +0.0802 | +0.0323 |
| graph_multiview_gated | 0.9157 | 0.9103 | 0.8755 | +0.0267 | -0.0212 |
| cluster_spectral_auto | 0.9500 | 0.9287 | 0.9130 | +0.0642 | +0.0163 |
| cluster_spectral_k10 | 0.9319 | 0.9315 | 0.8987 | +0.0498 | +0.0020 |
| cluster_kmeans_auto | 0.9116 | 0.9075 | 0.8650 | +0.0162 | -0.0317 |
| cluster_kmeans_k10 | 0.9116 | 0.9075 | 0.8650 | +0.0162 | -0.0317 |
| cluster_gmm_auto | 0.9272 | 0.9122 | 0.8938 | +0.0450 | -0.0029 |
| cluster_gmm_k10 | 0.9091 | 0.8988 | 0.8597 | +0.0109 | -0.0370 |
| graph_teacher_affinity | 0.9604 | 0.9512 | 0.9320 | +0.0832 | +0.0353 |

- validation_audit · `graph_multiview` vs `tabpfn` · +0.0596, menang 5/5 subset.
- test · `graph_multiview` vs `tabpfn` · +0.0802, menang 5/5 subset.
- validation_audit · `graph_multiview` vs `graph_ssl_v1` · +0.0215, menang 5/5 subset.
- test · `graph_multiview` vs `graph_ssl_v1` · +0.0323, menang 5/5 subset.
- validation_audit · `graph_multiview` vs `supervised_multiview` · +0.0531, menang 5/5 subset.
- test · `graph_multiview` vs `supervised_multiview` · +0.0715, menang 5/5 subset.
- validation_audit · `graph_multiview_gated` vs `tabpfn` · +0.0203, menang 5/5 subset.
- test · `graph_multiview_gated` vs `tabpfn` · +0.0267, menang 5/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_ssl_v1` · -0.0179, menang 0/5 subset.
- test · `graph_multiview_gated` vs `graph_ssl_v1` · -0.0212, menang 0/5 subset.
- validation_audit · `graph_multiview_gated` vs `supervised_multiview` · +0.0138, menang 5/5 subset.
- test · `graph_multiview_gated` vs `supervised_multiview` · +0.0180, menang 5/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_multiview` · -0.0393, menang 0/5 subset.
- test · `graph_multiview_gated` vs `graph_multiview` · -0.0535, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `tabpfn` · +0.0612, menang 5/5 subset.
- test · `graph_teacher_affinity` vs `tabpfn` · +0.0832, menang 5/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0231, menang 5/5 subset.
- test · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0353, menang 5/5 subset.
- validation_audit · `graph_teacher_affinity` vs `supervised_multiview` · +0.0547, menang 5/5 subset.
- test · `graph_teacher_affinity` vs `supervised_multiview` · +0.0745, menang 5/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_multiview` · +0.0016, menang 4/5 subset.
- test · `graph_teacher_affinity` vs `graph_multiview` · +0.0030, menang 4/5 subset.
- validation_audit · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0006, menang 1/5 subset.
- test · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0163, menang 5/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `graph_ssl_v1` · -0.0207, menang 0/5 subset.
- test · `cluster_kmeans_auto` vs `graph_ssl_v1` · -0.0317, menang 0/5 subset.
- validation_audit · `cluster_gmm_auto` vs `graph_ssl_v1` · -0.0160, menang 0/5 subset.
- test · `cluster_gmm_auto` vs `graph_ssl_v1` · -0.0029, menang 2/5 subset.
- validation_audit · `cluster_spectral_auto` vs `cluster_spectral_k10` · -0.0027, menang 3/5 subset.
- test · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0144, menang 3/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · +0.0000, menang 0/5 subset.
- test · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_gmm_auto` vs `cluster_gmm_k10` · +0.0133, menang 4/5 subset.
- test · `cluster_gmm_auto` vs `cluster_gmm_k10` · +0.0341, menang 5/5 subset.

### 10% label

| Metode | Val select | Val audit | Test | Δ vs TabPFN | Δ vs graf lama |
|---|---:|---:|---:|---:|---:|
| tabpfn | 0.9922 | 0.9896 | 0.9762 | +0.0000 | +0.0015 |
| graph_ssl_v1 | 0.9943 | 0.9886 | 0.9746 | -0.0015 | +0.0000 |
| supervised_multiview | 0.9949 | 0.9888 | 0.9761 | -0.0001 | +0.0015 |
| graph_path | 0.9940 | 0.9883 | 0.9757 | -0.0005 | +0.0010 |
| graph_raster | 0.9948 | 0.9904 | 0.9833 | +0.0072 | +0.0087 |
| graph_multiview | 0.9954 | 0.9908 | 0.9801 | +0.0039 | +0.0054 |
| graph_multiview_gated | 0.9935 | 0.9902 | 0.9771 | +0.0009 | +0.0024 |
| cluster_spectral_auto | 0.9949 | 0.9899 | 0.9808 | +0.0046 | +0.0061 |
| cluster_spectral_k10 | 0.9940 | 0.9889 | 0.9782 | +0.0021 | +0.0036 |
| cluster_kmeans_auto | 0.9946 | 0.9886 | 0.9756 | -0.0005 | +0.0010 |
| cluster_kmeans_k10 | 0.9946 | 0.9886 | 0.9756 | -0.0005 | +0.0010 |
| cluster_gmm_auto | 0.9938 | 0.9897 | 0.9815 | +0.0053 | +0.0069 |
| cluster_gmm_k10 | 0.9938 | 0.9905 | 0.9756 | -0.0006 | +0.0009 |
| graph_teacher_affinity | 0.9954 | 0.9910 | 0.9811 | +0.0049 | +0.0064 |

- validation_audit · `graph_multiview` vs `tabpfn` · +0.0011, menang 3/5 subset.
- test · `graph_multiview` vs `tabpfn` · +0.0039, menang 5/5 subset.
- validation_audit · `graph_multiview` vs `graph_ssl_v1` · +0.0021, menang 2/5 subset.
- test · `graph_multiview` vs `graph_ssl_v1` · +0.0054, menang 5/5 subset.
- validation_audit · `graph_multiview` vs `supervised_multiview` · +0.0019, menang 2/5 subset.
- test · `graph_multiview` vs `supervised_multiview` · +0.0040, menang 4/5 subset.
- validation_audit · `graph_multiview_gated` vs `tabpfn` · +0.0006, menang 2/5 subset.
- test · `graph_multiview_gated` vs `tabpfn` · +0.0009, menang 4/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_ssl_v1` · +0.0015, menang 3/5 subset.
- test · `graph_multiview_gated` vs `graph_ssl_v1` · +0.0024, menang 4/5 subset.
- validation_audit · `graph_multiview_gated` vs `supervised_multiview` · +0.0014, menang 2/5 subset.
- test · `graph_multiview_gated` vs `supervised_multiview` · +0.0010, menang 4/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_multiview` · -0.0006, menang 2/5 subset.
- test · `graph_multiview_gated` vs `graph_multiview` · -0.0030, menang 1/5 subset.
- validation_audit · `graph_teacher_affinity` vs `tabpfn` · +0.0014, menang 4/5 subset.
- test · `graph_teacher_affinity` vs `tabpfn` · +0.0049, menang 5/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0024, menang 3/5 subset.
- test · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0064, menang 5/5 subset.
- validation_audit · `graph_teacher_affinity` vs `supervised_multiview` · +0.0022, menang 2/5 subset.
- test · `graph_teacher_affinity` vs `supervised_multiview` · +0.0050, menang 5/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_multiview` · +0.0003, menang 1/5 subset.
- test · `graph_teacher_affinity` vs `graph_multiview` · +0.0010, menang 4/5 subset.
- validation_audit · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0013, menang 3/5 subset.
- test · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0061, menang 5/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `graph_ssl_v1` · -0.0000, menang 2/5 subset.
- test · `cluster_kmeans_auto` vs `graph_ssl_v1` · +0.0010, menang 3/5 subset.
- validation_audit · `cluster_gmm_auto` vs `graph_ssl_v1` · +0.0010, menang 3/5 subset.
- test · `cluster_gmm_auto` vs `graph_ssl_v1` · +0.0069, menang 4/5 subset.
- validation_audit · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0011, menang 3/5 subset.
- test · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0025, menang 5/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · +0.0000, menang 0/5 subset.
- test · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_gmm_auto` vs `cluster_gmm_k10` · -0.0008, menang 0/5 subset.
- test · `cluster_gmm_auto` vs `cluster_gmm_k10` · +0.0060, menang 5/5 subset.

### 30% label

| Metode | Val select | Val audit | Test | Δ vs TabPFN | Δ vs graf lama |
|---|---:|---:|---:|---:|---:|
| tabpfn | 0.9970 | 0.9957 | 0.9848 | +0.0000 | +0.0000 |
| graph_ssl_v1 | 0.9981 | 0.9957 | 0.9848 | -0.0000 | +0.0000 |
| supervised_multiview | 0.9981 | 0.9957 | 0.9853 | +0.0004 | +0.0004 |
| graph_path | 0.9981 | 0.9952 | 0.9851 | +0.0002 | +0.0002 |
| graph_raster | 0.9981 | 0.9960 | 0.9870 | +0.0022 | +0.0022 |
| graph_multiview | 0.9981 | 0.9957 | 0.9859 | +0.0010 | +0.0010 |
| graph_multiview_gated | 0.9975 | 0.9960 | 0.9848 | -0.0001 | -0.0001 |
| cluster_spectral_auto | 0.9975 | 0.9960 | 0.9860 | +0.0012 | +0.0012 |
| cluster_spectral_k10 | 0.9975 | 0.9952 | 0.9844 | -0.0004 | -0.0004 |
| cluster_kmeans_auto | 0.9973 | 0.9952 | 0.9828 | -0.0020 | -0.0020 |
| cluster_kmeans_k10 | 0.9973 | 0.9952 | 0.9828 | -0.0020 | -0.0020 |
| cluster_gmm_auto | 0.9973 | 0.9957 | 0.9860 | +0.0011 | +0.0011 |
| cluster_gmm_k10 | 0.9973 | 0.9957 | 0.9841 | -0.0007 | -0.0007 |
| graph_teacher_affinity | 0.9978 | 0.9955 | 0.9856 | +0.0008 | +0.0008 |

- validation_audit · `graph_multiview` vs `tabpfn` · +0.0000, menang 1/5 subset.
- test · `graph_multiview` vs `tabpfn` · +0.0010, menang 2/5 subset.
- validation_audit · `graph_multiview` vs `graph_ssl_v1` · -0.0000, menang 0/5 subset.
- test · `graph_multiview` vs `graph_ssl_v1` · +0.0010, menang 2/5 subset.
- validation_audit · `graph_multiview` vs `supervised_multiview` · +0.0000, menang 0/5 subset.
- test · `graph_multiview` vs `supervised_multiview` · +0.0006, menang 3/5 subset.
- validation_audit · `graph_multiview_gated` vs `tabpfn` · +0.0003, menang 1/5 subset.
- test · `graph_multiview_gated` vs `tabpfn` · -0.0001, menang 1/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_ssl_v1` · +0.0003, menang 1/5 subset.
- test · `graph_multiview_gated` vs `graph_ssl_v1` · -0.0001, menang 1/5 subset.
- validation_audit · `graph_multiview_gated` vs `supervised_multiview` · +0.0003, menang 1/5 subset.
- test · `graph_multiview_gated` vs `supervised_multiview` · -0.0005, menang 1/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_multiview` · +0.0003, menang 1/5 subset.
- test · `graph_multiview_gated` vs `graph_multiview` · -0.0011, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `tabpfn` · -0.0003, menang 1/5 subset.
- test · `graph_teacher_affinity` vs `tabpfn` · +0.0008, menang 1/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_ssl_v1` · -0.0003, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0008, menang 1/5 subset.
- validation_audit · `graph_teacher_affinity` vs `supervised_multiview` · -0.0003, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `supervised_multiview` · +0.0004, menang 3/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_multiview` · -0.0003, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `graph_multiview` · -0.0002, menang 1/5 subset.
- validation_audit · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0003, menang 1/5 subset.
- test · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0012, menang 3/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `graph_ssl_v1` · -0.0005, menang 0/5 subset.
- test · `cluster_kmeans_auto` vs `graph_ssl_v1` · -0.0020, menang 1/5 subset.
- validation_audit · `cluster_gmm_auto` vs `graph_ssl_v1` · -0.0000, menang 0/5 subset.
- test · `cluster_gmm_auto` vs `graph_ssl_v1` · +0.0011, menang 3/5 subset.
- validation_audit · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0008, menang 2/5 subset.
- test · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0016, menang 2/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · +0.0000, menang 0/5 subset.
- test · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_gmm_auto` vs `cluster_gmm_k10` · -0.0000, menang 1/5 subset.
- test · `cluster_gmm_auto` vs `cluster_gmm_k10` · +0.0018, menang 2/5 subset.


## superconductivity · mse ↓

Delta positif berarti metode memperbaiki skor.

### Jumlah cluster

| Algoritme | K otomatis | K pembanding | Kriteria |
|---|---:|---:|---|
| spectral | 24 | 10 | Eigengap terbesar |
| kmeans | 6 | 10 | Silhouette tertinggi |
| gmm | 32 | 10 | BIC terendah |

K otomatis memakai fitur train. Skor kandidat ada di `cluster_selection.json`.

### 1% label

| Metode | Val select | Val audit | Test | Δ vs TabPFN | Δ vs graf lama |
|---|---:|---:|---:|---:|---:|
| tabpfn | 278.0853 | 274.5792 | 311.4591 | +0.0000 | +0.0000 |
| graph_ssl_v1 | 278.0853 | 274.5792 | 311.4591 | +0.0000 | +0.0000 |
| supervised_multiview | 277.4711 | 274.1928 | 310.8783 | +0.5808 | +0.5808 |
| graph_path | 278.0853 | 274.5792 | 311.4591 | +0.0000 | +0.0000 |
| graph_raster | 278.0853 | 274.5792 | 311.4591 | +0.0000 | +0.0000 |
| graph_multiview | 278.0853 | 274.5792 | 311.4591 | +0.0000 | +0.0000 |
| graph_multiview_gated | 278.0853 | 274.5792 | 311.4591 | +0.0000 | +0.0000 |
| cluster_spectral_auto | 278.0853 | 274.5792 | 311.4591 | +0.0000 | +0.0000 |
| cluster_spectral_k10 | 278.0853 | 274.5792 | 311.4591 | +0.0000 | +0.0000 |
| cluster_kmeans_auto | 278.0853 | 274.5792 | 311.4591 | +0.0000 | +0.0000 |
| cluster_kmeans_k10 | 278.0853 | 274.5792 | 311.4591 | +0.0000 | +0.0000 |
| cluster_gmm_auto | 278.0853 | 274.5792 | 311.4591 | +0.0000 | +0.0000 |
| cluster_gmm_k10 | 278.0853 | 274.5792 | 311.4591 | +0.0000 | +0.0000 |
| graph_teacher_affinity | 278.0853 | 274.5792 | 311.4591 | +0.0000 | +0.0000 |

- validation_audit · `graph_multiview` vs `tabpfn` · +0.0000, menang 0/5 subset.
- test · `graph_multiview` vs `tabpfn` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_multiview` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `graph_multiview` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_multiview` vs `supervised_multiview` · -0.3864, menang 0/5 subset.
- test · `graph_multiview` vs `supervised_multiview` · -0.5808, menang 0/5 subset.
- validation_audit · `graph_multiview_gated` vs `tabpfn` · +0.0000, menang 0/5 subset.
- test · `graph_multiview_gated` vs `tabpfn` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `graph_multiview_gated` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_multiview_gated` vs `supervised_multiview` · -0.3864, menang 0/5 subset.
- test · `graph_multiview_gated` vs `supervised_multiview` · -0.5808, menang 0/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_multiview` · +0.0000, menang 0/5 subset.
- test · `graph_multiview_gated` vs `graph_multiview` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `tabpfn` · +0.0000, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `tabpfn` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `supervised_multiview` · -0.3864, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `supervised_multiview` · -0.5808, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_multiview` · +0.0000, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `graph_multiview` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `cluster_kmeans_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_gmm_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `cluster_gmm_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0000, menang 0/5 subset.
- test · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · +0.0000, menang 0/5 subset.
- test · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_gmm_auto` vs `cluster_gmm_k10` · +0.0000, menang 0/5 subset.
- test · `cluster_gmm_auto` vs `cluster_gmm_k10` · +0.0000, menang 0/5 subset.

### 10% label

| Metode | Val select | Val audit | Test | Δ vs TabPFN | Δ vs graf lama |
|---|---:|---:|---:|---:|---:|
| tabpfn | 143.7796 | 154.6689 | 164.2236 | +0.0000 | +0.0000 |
| graph_ssl_v1 | 143.7796 | 154.6689 | 164.2236 | +0.0000 | +0.0000 |
| supervised_multiview | 143.6031 | 153.9590 | 163.6198 | +0.6038 | +0.6038 |
| graph_path | 143.7796 | 154.6689 | 164.2236 | +0.0000 | +0.0000 |
| graph_raster | 143.7796 | 154.6689 | 164.2236 | +0.0000 | +0.0000 |
| graph_multiview | 143.7796 | 154.6689 | 164.2236 | +0.0000 | +0.0000 |
| graph_multiview_gated | 143.7796 | 154.6689 | 164.2236 | +0.0000 | +0.0000 |
| cluster_spectral_auto | 143.7796 | 154.6689 | 164.2236 | +0.0000 | +0.0000 |
| cluster_spectral_k10 | 143.7796 | 154.6689 | 164.2236 | +0.0000 | +0.0000 |
| cluster_kmeans_auto | 143.7796 | 154.6689 | 164.2236 | +0.0000 | +0.0000 |
| cluster_kmeans_k10 | 143.7796 | 154.6689 | 164.2236 | +0.0000 | +0.0000 |
| cluster_gmm_auto | 143.7796 | 154.6689 | 164.2236 | +0.0000 | +0.0000 |
| cluster_gmm_k10 | 143.7796 | 154.6689 | 164.2236 | +0.0000 | +0.0000 |
| graph_teacher_affinity | 143.7796 | 154.6689 | 164.2236 | +0.0000 | +0.0000 |

- validation_audit · `graph_multiview` vs `tabpfn` · +0.0000, menang 0/5 subset.
- test · `graph_multiview` vs `tabpfn` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_multiview` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `graph_multiview` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_multiview` vs `supervised_multiview` · -0.7099, menang 0/5 subset.
- test · `graph_multiview` vs `supervised_multiview` · -0.6038, menang 0/5 subset.
- validation_audit · `graph_multiview_gated` vs `tabpfn` · +0.0000, menang 0/5 subset.
- test · `graph_multiview_gated` vs `tabpfn` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `graph_multiview_gated` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_multiview_gated` vs `supervised_multiview` · -0.7099, menang 0/5 subset.
- test · `graph_multiview_gated` vs `supervised_multiview` · -0.6038, menang 0/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_multiview` · +0.0000, menang 0/5 subset.
- test · `graph_multiview_gated` vs `graph_multiview` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `tabpfn` · +0.0000, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `tabpfn` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `supervised_multiview` · -0.7099, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `supervised_multiview` · -0.6038, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_multiview` · +0.0000, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `graph_multiview` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `cluster_kmeans_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_gmm_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `cluster_gmm_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0000, menang 0/5 subset.
- test · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · +0.0000, menang 0/5 subset.
- test · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_gmm_auto` vs `cluster_gmm_k10` · +0.0000, menang 0/5 subset.
- test · `cluster_gmm_auto` vs `cluster_gmm_k10` · +0.0000, menang 0/5 subset.

### 30% label

| Metode | Val select | Val audit | Test | Δ vs TabPFN | Δ vs graf lama |
|---|---:|---:|---:|---:|---:|
| tabpfn | 108.7218 | 109.3244 | 115.4246 | +0.0000 | +0.0000 |
| graph_ssl_v1 | 108.7218 | 109.3244 | 115.4246 | +0.0000 | +0.0000 |
| supervised_multiview | 108.5192 | 108.7685 | 114.9888 | +0.4358 | +0.4358 |
| graph_path | 108.7218 | 109.3244 | 115.4246 | +0.0000 | +0.0000 |
| graph_raster | 108.7218 | 109.3244 | 115.4246 | +0.0000 | +0.0000 |
| graph_multiview | 108.7218 | 109.3244 | 115.4246 | +0.0000 | +0.0000 |
| graph_multiview_gated | 108.7218 | 109.3244 | 115.4246 | +0.0000 | +0.0000 |
| cluster_spectral_auto | 108.7218 | 109.3244 | 115.4246 | +0.0000 | +0.0000 |
| cluster_spectral_k10 | 108.7218 | 109.3244 | 115.4246 | +0.0000 | +0.0000 |
| cluster_kmeans_auto | 108.7218 | 109.3244 | 115.4246 | +0.0000 | +0.0000 |
| cluster_kmeans_k10 | 108.7218 | 109.3244 | 115.4246 | +0.0000 | +0.0000 |
| cluster_gmm_auto | 108.7218 | 109.3244 | 115.4246 | +0.0000 | +0.0000 |
| cluster_gmm_k10 | 108.7218 | 109.3244 | 115.4246 | +0.0000 | +0.0000 |
| graph_teacher_affinity | 108.7218 | 109.3244 | 115.4246 | +0.0000 | +0.0000 |

- validation_audit · `graph_multiview` vs `tabpfn` · +0.0000, menang 0/5 subset.
- test · `graph_multiview` vs `tabpfn` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_multiview` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `graph_multiview` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_multiview` vs `supervised_multiview` · -0.5559, menang 0/5 subset.
- test · `graph_multiview` vs `supervised_multiview` · -0.4358, menang 1/5 subset.
- validation_audit · `graph_multiview_gated` vs `tabpfn` · +0.0000, menang 0/5 subset.
- test · `graph_multiview_gated` vs `tabpfn` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `graph_multiview_gated` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_multiview_gated` vs `supervised_multiview` · -0.5559, menang 0/5 subset.
- test · `graph_multiview_gated` vs `supervised_multiview` · -0.4358, menang 1/5 subset.
- validation_audit · `graph_multiview_gated` vs `graph_multiview` · +0.0000, menang 0/5 subset.
- test · `graph_multiview_gated` vs `graph_multiview` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `tabpfn` · +0.0000, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `tabpfn` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `graph_teacher_affinity` vs `supervised_multiview` · -0.5559, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `supervised_multiview` · -0.4358, menang 1/5 subset.
- validation_audit · `graph_teacher_affinity` vs `graph_multiview` · +0.0000, menang 0/5 subset.
- test · `graph_teacher_affinity` vs `graph_multiview` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `cluster_spectral_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `cluster_kmeans_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_gmm_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- test · `cluster_gmm_auto` vs `graph_ssl_v1` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0000, menang 0/5 subset.
- test · `cluster_spectral_auto` vs `cluster_spectral_k10` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · +0.0000, menang 0/5 subset.
- test · `cluster_kmeans_auto` vs `cluster_kmeans_k10` · +0.0000, menang 0/5 subset.
- validation_audit · `cluster_gmm_auto` vs `cluster_gmm_k10` · +0.0000, menang 0/5 subset.
- test · `cluster_gmm_auto` vs `cluster_gmm_k10` · +0.0000, menang 0/5 subset.

