# Input Kaggle Tahap 9

| Dataset | Berkas | Dimensi | Target |
|---|---|---:|---|
| Wine Quality Red | [winequality-red.csv](wine_quality_red/winequality-red.csv) | 1.599 baris × 11 fitur | Kolom `quality`, skor ordinal 3–8 |
| Elevators versi SSDKL | [X.npy](elevators_ssdkl/X.npy) dan [y.npy](elevators_ssdkl/y.npy) | 16.599 baris × 18 fitur | Satu nilai regresi per baris, di `y.npy` |

CSV Wine menggunakan pemisah titik koma dan urutan baris asli UCI. Frekuensi skor 3–8 berturut-turut **10, 53, 681, 638, 199, 18**. [Data UCI](https://archive.ics.uci.edu/dataset/186/wine+quality) · [Unduhan CSV](https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv)

Array Elevators diambil dari `ssdkl_uci_data/elevators/` dalam arsip yang ditautkan penulis SSDKL. Bentuknya `X=(16599, 18)` dan `y=(16599,)`, keduanya `float64` dan seluruh nilainya finite. [Petunjuk unduhan penulis](https://github.com/ermongroup/ssdkl/blob/eba7023179597316f57bb536d8fb1562855ec981/ssdkl/README.md) · [Paper SSDKL, Tabel 1](https://proceedings.neurips.cc/paper_files/paper/2018/file/9d28de8ff9bb6a3fa41fddfdc28f3bc1-Paper.pdf#page=6)

## Paket gabungan

[Unduh satu ZIP untuk empat dataset](../tahap9_kaggle_4_dataset.zip). Ekstrak dan unggah folder hasil ekstraksi sebagai satu Kaggle Dataset. Pertahankan struktur folder di dalamnya.

- NHANES dan Superconductivity sudah punya split di label_01/, label_10/, dan label_30/. Isinya identik dengan split tahap 7 dan bersumber dari data yang dilacak di tahap 5.
- Wine Quality Red dan Elevators disimpan dalam format aslinya. Notebook membuat split dan mask label keduanya saat berjalan.

Untuk menyalin kembali split dan membuat ulang ZIP, jalankan python 9-tabpfn-rankup/kode/buat_zip_dataset.py dari root proyek.
