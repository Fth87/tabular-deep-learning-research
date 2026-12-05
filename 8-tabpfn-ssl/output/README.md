# Indeks hasil tahap 8

[Progres, hasil, dan panduan untuk agen](../dokumen/PROGRES_DAN_HASIL_TAHAP_8.md)

## Benchmark tiga dataset

| Eksperimen | Ringkasan |
|---|---|
| Graph SSL multi-view, afinitas TabPFN, dan clustering | [Full · 630 hasil](hasil_graph_multiview_complete_full_371289c72c/ringkasan.md) · [NHANES](hasil_graph_multiview_complete_full_371289c72c/nhanes/ringkasan.md) · [Pen Digits](hasil_graph_multiview_complete_full_371289c72c/pendigits/ringkasan.md) · [Superconductivity](hasil_graph_multiview_complete_full_371289c72c/superconductivity/ringkasan.md) |
| Benchmark graf awal | [Koreksi residual, propagasi label, dan pseudo-label](hasil_ssl_benchmark_full_80d57ba451/ringkasan.md) |
| Fine-tuning TabPFN 3.5 | [Decoder, DiagScale, dan full fine-tuning](hasil_tabpfn_finetune_full_34693fdde8/ringkasan.md) |
| RankUp dan distilasi | [MLP, TabM, dan posisi augmentasi](hasil_tabpfn_rankup_all_full_ace27a3df9/ringkasan.md) |
| Adapter tetangga | [Adapter sebelum decoder](hasil_tabpfn_adapter_ssl_full_6c9b806921/ringkasan.md) |
| Loop dan CF-MIC | [Self-training dengan TabPFN](hasil_tabpfn_loop_full_32d35287e3/ringkasan.md) |
| Eksperimen konteks dan augmentasi | [Full](hasil_tabpfn_konteks/full/ringkasan.md) · [Smoke](hasil_tabpfn_konteks/smoke/ringkasan.md) |

## Eksplorasi Pen Digits

- [Graph multi-view dan clustering](hasil_graph_multiview_full_9990e6a16b/ringkasan.md)
- [Kumo dan pseudo-label berbobot](hasil_weighted_kumo_pilot_7bf913a557/ringkasan.md)

## Grafik dan perbandingan

- [Peringkat validasi per dataset dan persentase label](perbandingan_validasi_per_dataset_persen.md) dengan baseline TabPFN 3.5 langsung dari tahap 7 dan halaman Top 5. Grafik ini mengecualikan metode berbasis graf.
- [Inventaris seluruh hasil validasi tahap 8](visualisasi_semua_hasil_belum_commit.md), termasuk run graf.
- [SSR-RCUS dengan beberapa head](hasil_tabpfn_ssr_rcus_heads_full_4c1fb7422b/ringkasan.md) dan [fine-tuning SSR-RCUS](hasil_tabpfn_ssr_rcus_finetune_full_60bc941bed/ringkasan.md).

- [Empat kelompok SSR-RCUS dan TabPFN 3.5](perbandingan_ssr_rcus.md)
- [Peringkat validasi lintas tahap 4–8](perbandingan_metode_ssl.md)
- [Peringkat lengkap dalam PDF](pdf/peringkat_ssl_dan_augmentasi.pdf)

Bandingkan selisih terhadap baseline di run yang sama. Eksperimen awal memakai tiga seed, sedangkan benchmark graf memakai lima subset label dan membagi validasi menjadi bagian pemilihan dan audit.

Git menyimpan konfigurasi, skor, dan ringkasan run. Arsip ZIP, prediksi NPZ per baris, dan checkpoint PT tersimpan lokal.
