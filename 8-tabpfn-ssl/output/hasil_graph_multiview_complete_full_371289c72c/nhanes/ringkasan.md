# nhanes · qwk_calibrated ↑

Delta positif berarti metode memperbaiki skor.

## Jumlah cluster

| Algoritme | K otomatis | K pembanding | Kriteria |
|---|---:|---:|---|
| spectral | 12 | 10 | Eigengap terbesar |
| kmeans | 6 | 10 | Silhouette tertinggi |
| gmm | 32 | 10 | BIC terendah |

K otomatis memakai fitur train. Skor kandidat ada di `cluster_selection.json`.

## 1% label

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

## 10% label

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

## 30% label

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

