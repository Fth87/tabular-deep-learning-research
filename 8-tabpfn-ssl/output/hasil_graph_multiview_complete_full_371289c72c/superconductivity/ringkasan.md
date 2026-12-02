# superconductivity · mse ↓

Delta positif berarti metode memperbaiki skor.

## Jumlah cluster

| Algoritme | K otomatis | K pembanding | Kriteria |
|---|---:|---:|---|
| spectral | 24 | 10 | Eigengap terbesar |
| kmeans | 6 | 10 | Silhouette tertinggi |
| gmm | 32 | 10 | BIC terendah |

K otomatis memakai fitur train. Skor kandidat ada di `cluster_selection.json`.

## 1% label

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

## 10% label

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

## 30% label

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

