# RankUp-distill 10% dan 30% · satu kali run per notebook

Setiap notebook menjalankan **search weak/strong lalu training akhir tiga seed
secara otomatis**. Tidak perlu mengganti mode atau memasang CSV grid secara
manual. Satu notebook menangani satu operator dan empat dataset.

## Pembagian akun

| Gelombang | Akun 1 | Akun 2 | Akun 3 | Akun 4 |
|---|---|---|---|---|
| 1 | Gaussian | Zero-out | SCARF | TabCutMix |
| 2 | Dropout | Angular | TabCutMix Plus | Range-limited |

Jalankan semua notebook label 10% terlebih dahulu, lalu yang label 30%. Tiap
notebook mencari 20 pasangan per dataset pada seed 42 dan 512 langkah, kemudian
melatih pasangan terpilih dengan seed 42, 123, 456 dan 3.072 langkah.

Tambahkan dataset Kaggle dari
[`tahap9_kaggle_4_dataset.zip`](../rankup_distill/tahap9_kaggle_4_dataset.zip)
sebagai input dan aktifkan GPU T4 x2 serta Internet. Setiap notebook menghasilkan
satu ZIP gabungan di `/kaggle/working` yang berisi grid validation dan hasil
training akhir.
