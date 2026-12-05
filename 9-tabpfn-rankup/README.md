# Tahap 9 · TabPFN RankUp untuk ordinal dan regresi

Fokus tahap ini adalah mengukur kontribusi **RankUp** ketika TabPFN 3.5 menghasilkan embedding untuk MLP. Distilasi dan rotasi angular menjadi faktor ablasi. Run pertama memakai grid `core` tahap 8 sebagai acuan sebelum mengubah metode.

| Dataset | Tugas | Metrik utama |
|---|---|---|
| NHANES | Ordinal, dipelajari sebagai regresi | QWK terkalibrasi ↑ |
| Superconductivity | Regresi kontinu | MSE ↓ |

## Riset dataset pembanding

[Data mentah Wine Quality Red dan Elevators SSDKL](dataset/README.md) sudah tersedia.

Baca [riset dataset ordinal dan regresi](dokumen/RISET_DATASET_SSL_ORDINAL_REGRESI.md), [bukti ordinal per paper](dokumen/BUKTI_SSL_ORDINAL.md), [bukti regresi per paper](dokumen/BUKTI_SSL_REGRESI.md), dan [indeks paper](paper/README.md).

## Metode dan perbandingan

[Paper RankUp, penjelasan metode, dan pemetaan ke kode Tahap 9](dokumen/PAPER_RANKUP_NEURIPS_2024.md).

TabPFN 3.5 beku. MLP dilatih dari awal dengan label asli. Head ARC pada RankUp mempelajari urutan pasangan. Pada data tanpa label, pseudo-urutan weak dipakai pada jalur strong saat confidence mencapai 0,95. Distilasi menambahkan target numerik dari prediksi TabPFN. Rotasi angular diterapkan sebelum MLP pada varian embedding atau sebelum head pada varian hidden. [Runner RankUp](../8-tabpfn-ssl/kode/tabpfn_rankup.py)

| Pertanyaan | Varian | Kontrol |
|---|---|---|
| Tambahan RankUp tanpa distilasi | `mlp_rankup` | `mlp_sup` |
| Tambahan RankUp saat distilasi aktif | `mlp_rankup_distill` | `mlp_distill` |
| Tambahan distilasi saat RankUp aktif | `mlp_rankup_distill` | `mlp_rankup` |
| Efek rotasi hidden dengan RankUp dan distilasi | `mlp_rankup_distill_hidden` | `mlp_rankup_distill` |
| Posisi rotasi | `mlp_rankup_distill_embedding` | `mlp_rankup_distill_hidden` |

Gunakan `tabpfn` dalam run yang sama sebagai baseline langsung. Untuk perbandingan pertama, pasangkan baris `mlp_rankup` dan `mlp_sup` dari `skor_per_run.csv` berdasarkan dataset, fraksi dan seed. Perbandingan lain sudah ada di `selisih_berpasangan.csv`. Baca `rankup_acceptance` untuk melihat berapa banyak pasangan tanpa label lolos ambang. Pilih metode dan checkpoint berdasarkan validasi, lalu laporkan test untuk pilihan yang sama.

Pada **tahap 8** dengan 1% label, `mlp_rankup_distill` mencapai QWK test **0,2811** di NHANES dan MSE test **312,5824** di Superconductivity. Kontrol `mlp_distill` dalam run yang sama mencapai **0,2744** dan **312,7107**. Hasil tahap 9 belum tersedia. [Skor tahap 8](../8-tabpfn-ssl/output/hasil_tabpfn_rankup_all_full_ace27a3df9/ringkasan.md)

## Baseline utama Tahap 9

[Notebook RankUp murni vs RankUp + distilasi](notebook/kaggle_tabpfn_rankup_base_vs_distill.ipynb) menjalankan dua metode dengan backbone dan decoder asli TabPFN 3.5. Kedua run berbagi split, seed, jadwal dan ARC resmi. Distilasi menambah MSE berbobot 1,0 antara prediksi strong student dan prediksi TabPFN beku pada baris tanpa label. Teacher menerima label train sebagai konteks. Grid full memuat 72 hasil. Pakai [satu ZIP input empat dataset](tahap9_kaggle_4_dataset.zip).

## Notebook RankUp resmi dengan TabPFN native

[Notebook empat dataset](notebook/kaggle_tabpfn_rankup_paper_4_dataset.ipynb) · [Panduan Kaggle dan augmentasi paper](dokumen/KAGGLE_RANKUP_PAPER_4_DATASET.md)

## Notebook acuan Tahap 8 dengan embedding beku

1. Impor [notebook tahap 9](notebook/kaggle_tabpfn_rankup_ordinal_regresi.ipynb). Pasang input split lengkap tahap 7 dengan folder `label_01`, `label_10`, dan `label_30`. Pemeriksa input runner mengharuskan struktur lengkap, termasuk berkas Pen Digits. Eksperimen menjalankan NHANES dan Superconductivity.
2. Aktifkan GPU dan Internet. Isi `DATA_DIR` jika input tidak terdeteksi otomatis.
3. Default `MODE = "full"` menjalankan 10 varian pada 1%, 10%, dan 30% label dengan seed 42, 123, dan 456. Total 180 hasil. `pilot` fokus ke 1% dengan tiga seed. `smoke` memakai satu seed dan 200 langkah.
4. Unduh `hasil_tahap9_tabpfn_rankup_*.zip` dari `/kaggle/working`. Buka `ringkasan.md`, `skor_per_run.csv`, dan `selisih_berpasangan.csv`.

[Progres dan hasil tahap 8](../8-tabpfn-ssl/dokumen/PROGRES_DAN_HASIL_TAHAP_8.md)
