# pendigits · macro_f1 ↑

Delta positif berarti metode memperbaiki skor.

## Jumlah cluster

| Algoritme | K otomatis | K pembanding | Kriteria |
|---|---:|---:|---|
| spectral | 24 | 10 | Eigengap terbesar |
| kmeans | 10 | 10 | Silhouette tertinggi |
| gmm | 32 | 10 | BIC terendah |

K otomatis memakai fitur train. Skor kandidat ada di `cluster_selection.json`.

## 1% label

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

## 10% label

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

## 30% label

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

