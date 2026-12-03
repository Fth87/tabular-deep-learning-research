# Perbandingan validasi per dataset dan persentase label

**561 baris metode** diurutkan terpisah dalam setiap dataset dan fraksi label. Termasuk baseline TabPFN 3.5 langsung dari tahap 7.

Eksperimen berbasis graf tidak disertakan.

NHANES diurutkan berdasarkan QWK terkalibrasi (tinggi lebih baik), Pen Digits berdasarkan Macro-F1 (tinggi lebih baik), dan Superconductivity berdasarkan MSE (rendah lebih baik). Bar jingga hanya menandai baseline TabPFN 3.5 langsung dari tahap 7.

QWK validasi NHANES tahap 7 dihitung ulang dengan batas kelas dari distribusi label validation, memakai prediksi cache validation tahap 7; test tidak digunakan untuk kalibrasi.

Peringkat ini bersifat deskriptif. Tiap eksperimen dapat memakai jumlah seed/mask dan prosedur validasi yang berbeda; lihat kolom `n`, `replicates`, dan `family` pada CSV sebelum menyimpulkan keunggulan statistik.

[CSV lengkap dengan seluruh peringkat](peringkat_validasi_per_dataset_persen.csv) · [PDF semua grafik](barchart_perbandingan_dataset_persen.pdf)

## Nhanes · 1% label · QWK terkalibrasi

![Peringkat nhanes 1%](barchart_per_dataset_persen/nhanes_1pct.png)

| Rank | Kelompok eksperimen | Metode | Validasi ± SD | n |
|---:|---|---|---:|---:|
| 1 | TabPFN RankUp dan distilasi | `mlp_rankup_distill` | 0.2906 ± 0.0095 | 3 |
| 2 | TabPFN RankUp dan distilasi | `tabm_distill_hidden` | 0.2897 ± 0.0053 | 3 |
| 3 | TabPFN RankUp dan distilasi | `tabm_distill` | 0.2884 ± 0.0072 | 3 |
| 4 | TabPFN RankUp dan distilasi | `mlp_rankup_distill_hidden` | 0.2845 ± 0.0066 | 3 |
| 5 | TabPFN RankUp dan distilasi | `mlp_distill_hidden` | 0.2832 ± 0.0075 | 3 |
| 6 | TabPFN RankUp dan distilasi | `mlp_distill` | 0.2788 ± 0.0054 | 3 |
| 7 | SSR-RCUS · variasi head | `blend_selection` | 0.2755 ± 0.0561 | 5 |
| 8 | SSR-RCUS · variasi head | `ft_transformer_rankup` | 0.2716 ± 0.0583 | 5 |
| 9 | TabPFN RankUp dan distilasi | `mlp_rankup_distill_embedding` | 0.2706 ± 0.0068 | 3 |
| 10 | TabPFN RankUp dan distilasi | `mlp_distill_embedding` | 0.2688 ± 0.0008 | 3 |

## Nhanes · 10% label · QWK terkalibrasi

![Peringkat nhanes 10%](barchart_per_dataset_persen/nhanes_10pct.png)

| Rank | Kelompok eksperimen | Metode | Validasi ± SD | n |
|---:|---|---|---:|---:|
| 1 | TabPFN RankUp dan distilasi | `linear_distill` | 0.3760 ± 0.0062 | 3 |
| 2 | SSR-RCUS · variasi head | `tabm_rcus_angular` | 0.3751 ± 0.0090 | 5 |
| 3 | TabPFN RankUp dan distilasi | `linear_sup` | 0.3743 ± 0.0062 | 3 |
| 3 | TabPFN RankUp dan distilasi | `tabm_distill_hidden` | 0.3743 ± 0.0020 | 3 |
| 5 | TabPFN RankUp dan distilasi | `mlp_distill_embedding` | 0.3738 ± 0.0045 | 3 |
| 5 | TabPFN RankUp dan distilasi | `tabm_distill` | 0.3738 ± 0.0047 | 3 |
| 7 | TabPFN RankUp dan distilasi | `mlp_rankup_distill_embedding` | 0.3730 ± 0.0067 | 3 |
| 8 | TabPFN RankUp dan distilasi | `mlp_distill_hidden` | 0.3725 ± 0.0057 | 3 |
| 9 | TabPFN RankUp dan distilasi | `mlp_rankup` | 0.3712 ± 0.0039 | 3 |
| 9 | TabPFN RankUp dan distilasi | `tabm_sup` | 0.3712 ± 0.0035 | 3 |

## Nhanes · 30% label · QWK terkalibrasi

![Peringkat nhanes 30%](barchart_per_dataset_persen/nhanes_30pct.png)

| Rank | Kelompok eksperimen | Metode | Validasi ± SD | n |
|---:|---|---|---:|---:|
| 1 | TabPFN RankUp dan distilasi | `mlp_rankup_distill_embedding` | 0.4091 ± 0.0045 | 3 |
| 2 | TabPFN RankUp dan distilasi | `mlp_distill_embedding` | 0.4065 ± 0.0073 | 3 |
| 3 | TabPFN RankUp dan distilasi | `tabm_sup` | 0.4052 ± 0.0060 | 3 |
| 4 | TabPFN RankUp dan distilasi | `mlp_distill_hidden` | 0.4030 ± 0.0027 | 3 |
| 4 | TabPFN RankUp dan distilasi | `mlp_rankup_distill_hidden` | 0.4030 ± 0.0008 | 3 |
| 6 | TabPFN RankUp dan distilasi | `mlp_rankup` | 0.4026 ± 0.0073 | 3 |
| 6 | TabPFN RankUp dan distilasi | `mlp_sup` | 0.4026 ± 0.0086 | 3 |
| 6 | TabPFN RankUp dan distilasi | `tabm_distill_hidden` | 0.4026 ± 0.0026 | 3 |
| 9 | TabPFN RankUp dan distilasi | `mlp_rankup_distill` | 0.4017 ± 0.0027 | 3 |
| 10 | TabPFN RankUp dan distilasi | `mlp_rankup_hidden` | 0.4004 ± 0.0087 | 3 |

## Pendigits · 1% label · Macro-F1

![Peringkat pendigits 1%](barchart_per_dataset_persen/pendigits_1pct.png)

| Rank | Kelompok eksperimen | Metode | Validasi ± SD | n |
|---:|---|---|---:|---:|
| 1 | TabPFN self-training loop · CF-MIC | `tabpfn_loop_hard_k1` | 0.9205 ± 0.0041 | 3 |
| 1 | TabPFN self-training loop · CF-MIC | `tabpfn_loop_hard_k2` | 0.9205 ± 0.0041 | 3 |
| 3 | TabPFN RankUp dan distilasi | `mlp_rankup_distill_embedding` | 0.9186 ± 0.0028 | 3 |
| 4 | TabPFN RankUp dan distilasi | `mlp_distill_embedding` | 0.9167 ± 0.0030 | 3 |
| 5 | TabPFN self-training loop · CF-MIC | `tabpfn_cfmic_sample_m3` | 0.9163 ± 0.0159 | 3 |
| 6 | TabPFN self-training loop · CF-MIC | `tabpfn_cfmic_sample_m4` | 0.9161 ± 0.0112 | 3 |
| 7 | TabPFN RankUp dan distilasi | `linear_distill` | 0.9159 ± 0.0020 | 3 |
| 8 | TabPFN self-training loop · CF-MIC | `tabpfn_cfmic_sample_m2` | 0.9147 ± 0.0117 | 3 |
| 9 | TabPFN RankUp dan distilasi | `tabm_distill_hidden` | 0.9145 ± 0.0012 | 3 |
| 10 | TabPFN RankUp dan distilasi | `mlp_rankup_distill_hidden` | 0.9142 ± 0.0026 | 3 |

## Pendigits · 10% label · Macro-F1

![Peringkat pendigits 10%](barchart_per_dataset_persen/pendigits_10pct.png)

| Rank | Kelompok eksperimen | Metode | Validasi ± SD | n |
|---:|---|---|---:|---:|
| 1 | TabPFN self-training loop · CF-MIC | `tabpfn_cfmic_sample_m4` | 0.9925 ± 0.0014 | 3 |
| 2 | SSR-RCUS · variasi head | `mlp_rcus_angular` | 0.9921 ± 0.0023 | 5 |
| 3 | TabPFN self-training loop · CF-MIC | `tabpfn_loop_hard_k1` | 0.9920 ± 0.0007 | 3 |
| 3 | TabPFN self-training loop · CF-MIC | `tabpfn_loop_hard_k2` | 0.9920 ± 0.0007 | 3 |
| 5 | TabPFN self-training loop · CF-MIC | `tabpfn_cfmic_sample_m3` | 0.9916 ± 0.0023 | 3 |
| 6 | SSR-RCUS · variasi head | `ft_transformer_rcus_angular` | 0.9915 ± 0.0039 | 5 |
| 7 | TabPFN self-training loop · CF-MIC | `tabpfn_cfmic_sample_m2` | 0.9914 ± 0.0017 | 3 |
| 8 | SSR-RCUS · variasi head | `tabm_rcus_angular` | 0.9913 ± 0.0044 | 5 |
| 9 | SSR-RCUS · variasi head | `blend_selection` | 0.9908 ± 0.0039 | 5 |
| 10 | TabPFN RankUp dan distilasi | `tabm_distill` | 0.9905 ± 0.0008 | 3 |

## Pendigits · 30% label · Macro-F1

![Peringkat pendigits 30%](barchart_per_dataset_persen/pendigits_30pct.png)

| Rank | Kelompok eksperimen | Metode | Validasi ± SD | n |
|---:|---|---|---:|---:|
| 1 | TabPFN RankUp dan distilasi | `mlp_rankup_distill` | 0.9980 ± 0.0000 | 3 |
| 1 | TabPFN RankUp dan distilasi | `mlp_rankup_distill_hidden` | 0.9980 ± 0.0000 | 3 |
| 3 | TabPFN self-training loop · CF-MIC | `tabpfn_cfmic_sample_m3` | 0.9978 ± 0.0004 | 3 |
| 3 | TabPFN self-training loop · CF-MIC | `tabpfn_loop_hard_k1` | 0.9978 ± 0.0004 | 3 |
| 3 | TabPFN self-training loop · CF-MIC | `tabpfn_loop_hard_k2` | 0.9978 ± 0.0004 | 3 |
| 6 | TabPFN RankUp dan distilasi | `mlp_distill_hidden` | 0.9978 ± 0.0004 | 3 |
| 6 | TabPFN RankUp dan distilasi | `mlp_distill_hidden_weighted` | 0.9978 ± 0.0004 | 3 |
| 8 | TabPFN RankUp dan distilasi | `mlp_distill` | 0.9978 ± 0.0004 | 3 |
| 9 | TabPFN self-training loop · CF-MIC | `tabpfn_cfmic_sample_m4` | 0.9975 ± 0.0004 | 3 |
| 10 | TabPFN RankUp dan distilasi | `tabm_distill` | 0.9975 ± 0.0004 | 3 |

## Superconductivity · 1% label · MSE

![Peringkat superconductivity 1%](barchart_per_dataset_persen/superconductivity_1pct.png)

| Rank | Kelompok eksperimen | Metode | Validasi ± SD | n |
|---:|---|---|---:|---:|
| 1 | SSR-RCUS · variasi head | `blend_selection` | 266.9351 ± 16.9407 | 5 |
| 2 | SSR-RCUS · fine-tune | `tabpfn` | 274.5735 ± 20.2833 | 5 |
| 3 | SSR-RCUS · variasi head | `tabpfn` | 274.5792 ± 20.2910 | 5 |
| 4 | Fine-tuning TabPFN | `full` | 277.5765 ± 13.0745 | 3 |
| 5 | TabPFN RankUp dan distilasi | `mlp_rankup_distill` | 281.6584 ± 4.3917 | 3 |
| 6 | TabPFN RankUp dan distilasi | `mlp_distill` | 281.9223 ± 5.3958 | 3 |
| 7 | TabPFN RankUp dan distilasi | `tabm_distill` | 283.7480 ± 3.1806 | 3 |
| 8 | TabPFN adapter SSL | `adapter_random` | 286.6146 ± 2.2330 | 3 |
| 9 | TabPFN 3.5 langsung · tahap 7 | `tabpfn` | 288.0651 ± 1.1058 | 3 |
| 9 | TabPFN RankUp dan distilasi | `tabpfn` | 288.0651 ± 1.1058 | 3 |

## Superconductivity · 10% label · MSE

![Peringkat superconductivity 10%](barchart_per_dataset_persen/superconductivity_10pct.png)

| Rank | Kelompok eksperimen | Metode | Validasi ± SD | n |
|---:|---|---|---:|---:|
| 1 | TabPFN adapter SSL | `adapter_random` | 149.2990 ± 0.4824 | 3 |
| 2 | TabPFN adapter SSL | `adapter_neighbors` | 149.5973 ± 0.5992 | 3 |
| 3 | TabPFN adapter SSL | `adapter_ssl` | 149.5977 ± 0.5992 | 3 |
| 4 | Fine-tuning TabPFN | `head_only` | 149.6223 ± 0.1384 | 3 |
| 5 | TabPFN RankUp dan distilasi | `tabm_distill` | 149.6554 ± 1.3972 | 3 |
| 6 | Fine-tuning TabPFN | `diagscale` | 149.7944 ± 0.0622 | 3 |
| 7 | Fine-tuning TabPFN | `full` | 149.7972 ± 0.0602 | 3 |
| 7 | Fine-tuning TabPFN | `tabpfn` | 149.7972 ± 0.0602 | 3 |
| 9 | TabPFN adapter SSL | `adapter_local` | 149.7982 ± 0.3780 | 3 |
| 10 | TabPFN 3.5 langsung · tahap 7 | `tabpfn` | 150.0316 ± 0.0987 | 3 |

## Superconductivity · 30% label · MSE

![Peringkat superconductivity 30%](barchart_per_dataset_persen/superconductivity_30pct.png)

| Rank | Kelompok eksperimen | Metode | Validasi ± SD | n |
|---:|---|---|---:|---:|
| 1 | TabPFN RankUp dan distilasi | `mlp_rankup_distill` | 104.8209 ± 0.8295 | 3 |
| 2 | TabPFN RankUp dan distilasi | `mlp_distill` | 105.0083 ± 0.9916 | 3 |
| 3 | TabPFN RankUp dan distilasi | `tabm_distill` | 105.1906 ± 0.9084 | 3 |
| 4 | Fine-tuning TabPFN | `head_only` | 105.2622 ± 1.0378 | 3 |
| 5 | Fine-tuning TabPFN | `diagscale` | 105.4506 ± 1.0388 | 3 |
| 6 | Fine-tuning TabPFN | `full` | 105.4531 ± 1.0393 | 3 |
| 6 | Fine-tuning TabPFN | `tabpfn` | 105.4531 ± 1.0393 | 3 |
| 8 | TabPFN adapter SSL | `adapter_local` | 105.4642 ± 1.0481 | 3 |
| 9 | TabPFN adapter SSL | `adapter_random` | 105.4732 ± 1.1700 | 3 |
| 10 | TabPFN adapter SSL | `adapter_neighbors` | 105.4975 ± 1.1521 | 3 |

## Top 5 · Nhanes

![Top 5 nhanes](barchart_per_dataset_persen/top5_nhanes.png)

## Top 5 · Pendigits

![Top 5 pendigits](barchart_per_dataset_persen/top5_pendigits.png)

## Top 5 · Superconductivity

![Top 5 superconductivity](barchart_per_dataset_persen/top5_superconductivity.png)
