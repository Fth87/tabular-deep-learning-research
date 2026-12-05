# Tahap 8 · TabPFN dan semi-supervised learning

[Progres, hasil, dan panduan untuk agen](dokumen/PROGRES_DAN_HASIL_TAHAP_8.md)

## Mulai dari sini

| Tujuan | Buka |
|---|---|
| Jalankan SSR-RCUS regresi tahap 6 dengan TabPFN 3.5 sebagai model | [SSR-RCUS regresi + TabPFN](notebook/kaggle_ssr_rcus_tabpfn_regresi.ipynb) |
| Latih decoder bawaan TabPFN dan pakai backbone beku | [SSR-RCUS head-only](notebook/kaggle_ssr_rcus_tabpfn_head_only.ipynb) |
| Jalankan loss SSR-RCUS asli tahap 6 dengan TabPFN 3.5 dan decoder bawaannya | [SSR-RCUS dengan penggantian backbone](notebook/kaggle_ssr_rcus_tabpfn_backbone.ipynb) |
| Uji SSR-RCUS dengan bobot backbone TabPFN 3.5 ikut dilatih | [Fine-tuning SSR-RCUS](notebook/kaggle_tabpfn_ssr_rcus_finetune.ipynb) |
| Latih head Linear, MLP, Transformer, dan TabM di atas TabPFN 3.5 | [SSR-RCUS dengan TabPFN](notebook/kaggle_tabpfn_ssr_rcus_heads.ipynb) · [Catatan paper](dokumen/RISET_SSR_RCUS_TABPFN_HEAD.md) |
| Jalankan satu metode SSL yang sama pada tiga dataset di Kaggle | [TANDEM](notebook/kaggle_ssl_tandem_3_dataset.ipynb) |
| Lihat hasil benchmark graf untuk tiga dataset | [Benchmark Graph SSL lengkap](output/hasil_graph_multiview_complete_full_371289c72c/ringkasan.md) |
| Jalankan benchmark yang sama di Kaggle | [Graph SSL dan clustering](notebook/kaggle_tabpfn_graph_multiview.ipynb) |
| Bandingkan metode paper per jenis tugas | [SEMI2, CC-SSL, dan CoGameReg](notebook/kaggle_ssl_metode_paper_3_dataset.ipynb) |
| Jalankan kode asli CoGameReg pada Superconductivity | [Replikasi paper SSL](notebook/kaggle_replikasi_ssl_paper.ipynb) |
| Lihat Top 5 per dataset dan persentase label | [Peringkat validasi](output/perbandingan_validasi_per_dataset_persen.md) |
| Bandingkan eksperimen lama | [Indeks hasil](output/README.md) |
| Baca metode, riset, dan cara menjalankan | [Metodologi awal](dokumen/EKSPERIMEN_SSL_TABULAR.md) · [Riset SOTA](dokumen/RISET_SOTA_TABULAR_SSL.md) · [Panduan Kaggle](dokumen/PANDUAN_KAGGLE.md) |

## Hasil utama pada 1% label

Angka adalah rerata test dari lima subset label pada benchmark Graph SSL terbaru. Setiap metode memakai subset label yang sama dalam tiap perbandingan.

| Dataset | TabPFN langsung | Hasil utama |
|---|---:|---|
| Pen Digits · Macro-F1 ↑ | 0,8488 | **0,9320** dengan Graph SSL + afinitas TabPFN. Menang 5/5 atas TabPFN. Graf multi-view biasa mencapai 0,9290. |
| NHANES · QWK ↑ | 0,2211 | **0,2675** dengan kontrol supervised multi-view. K-Means K=10 mencapai **0,2597** dan punya rerata validation-audit tertinggi. |
| Superconductivity · MSE ↓ | 311,4591 | Semua kandidat graf dan clustering kembali ke **311,4591** karena validasi memilih bobot nol. Kontrol supervised mencapai **310,8783**. |

Bukti peningkatan SSL paling kuat ada di **Pen Digits 1%**. Untuk NHANES, ada sinyal dari clustering, tetapi rerata test tertinggi datang dari kontrol supervised yang melatih prediktor dengan label asli. Untuk Superconductivity, pendekatan graf yang sudah diuji belum memberi tambahan. CoGameReg di notebook replikasi masih perlu hasil run. [Hasil lengkap dan audit validasi](output/hasil_graph_multiview_complete_full_371289c72c/ringkasan.md)

## Isi folder

- [notebook/](notebook/) berisi berkas yang diunggah ke Kaggle.
- [kode/](kode/) berisi runner, generator notebook, konfigurasi subset label, dan parameter preprocessing.
- [output/](output/README.md) berisi ringkasan, visualisasi hasil, dan konfigurasi run. Prediksi per baris dan checkpoint tersimpan bersama arsip lokal.
- [dokumen/](dokumen/) berisi panduan, rancangan eksperimen, dan catatan paper.
- [gambar/arsitektur/](gambar/arsitektur/) berisi diagram Graph SSL dan distilasi dalam PNG, PDF, dan TikZ.

Untuk membangun ulang notebook benchmark, jalankan dari root proyek:

```bash
python 8-tabpfn-ssl/kode/buat_notebook_graph_multiview.py
```
