# Notebook Kaggle · TabPFN RankUp-distillasi

Delapan notebook ini menjalankan satu operator latent per notebook. Masing-masing mendukung dua fase: pencarian weak/strong dan training akhir tiga seed. ZIP empat dataset tersedia di folder ini sebagai `tahap9_kaggle_4_dataset.zip`.

## Pembagian empat akun

Untuk setiap persentase label, selesaikan pencarian gelombang 1, lalu gelombang 2. Setiap notebook memproses empat dataset.

| Gelombang | Akun 1 | Akun 2 | Akun 3 | Akun 4 |
|---|---|---|---|---|
| 1 | [Gaussian](kaggle_rankup_distill_gaussian.ipynb) | [Zero-out](kaggle_rankup_distill_zero_out.ipynb) | [SCARF](kaggle_rankup_distill_scarf.ipynb) | [TabCutMix](kaggle_rankup_distill_tabcutmix.ipynb) |
| 2 | [Dropout](kaggle_rankup_distill_dropout.ipynb) | [Angular](kaggle_rankup_distill_angular.ipynb) | [TabCutMix Plus](kaggle_rankup_distill_tabcutmix_plus.ipynb) | [Range-limited](kaggle_rankup_distill_range_limited.ipynb) |

Kerjakan **1%**, kemudian **10%**, lalu **30%**. Gunakan file notebook operator yang sama tiap kali, ganti `PERCENT`, dan beri `RUN_ID` baru agar hasil tiap tahap terpisah.

## Cara menjalankan pencarian

1. Impor notebook operator yang ditugaskan ke akun Kaggle.
2. Unggah `tahap9_kaggle_4_dataset.zip` sebagai Kaggle Dataset, lalu tambahkan dataset itu sebagai input notebook. Notebook akan mengekstraknya otomatis. Aktifkan Internet dan GPU T4 x2.
3. Atur `PHASE = "search"`, pilih `PERCENT` (`1`, `10`, atau `30`), dan isi `RUN_ID`.
4. Jalankan semua cell. `SMOKE = True` hanya menjalankan satu pasangan weak/strong untuk memeriksa sesi; kembalikan ke `False` untuk grid penuh.
5. Unduh ZIP hasil di `/kaggle/working`. Grid menyimpan skor validation dan `validation_grid.csv`.

Semua operator memakai 20 pasangan per dataset. Untuk Angular, parameternya cosine: weak `0,6/0,7/0,8/0,9/1,0` dikombinasikan dengan strong `0,2/0,3/0,4/0,5`. Nilai cosine weak lebih tinggi agar rotasinya lebih ringan, sedangkan cosine strong lebih rendah agar rotasinya lebih kuat. Semua run pencarian memakai seed 42; distilasi aktif dengan bobot 1,0.

## Training akhir tiga seed

Setelah grid operator selesai:

1. Tambahkan ZIP hasil pencarian sebagai input Kaggle dan isi `GRID_RESULTS` dengan path ZIP tersebut. Notebook mengekstrak CSV grid otomatis.
2. Atur `PHASE = "final"`, `PERCENT` ke nilai yang sedang diselesaikan, dan `RUN_ID` baru.
3. Jalankan notebook yang sama. Ia memilih pasangan weak/strong terbaik dari validation untuk dataset tersebut, lalu menjalankan seed 42, 123, dan 456 dengan 3.072 langkah.
4. Unduh ZIP hasil akhir. Test dihitung setelah konfigurasi dan checkpoint dipilih dari validation.

## Catatan operator latent

Gaussian, zero-out, SCARF, TabCutMix, dropout, dan angular sudah digunakan di eksperimen latent sebelumnya. TabCutMix Plus dan range-limited di sini merupakan adaptasi untuk TabPFN: TabCutMix Plus mengelompokkan dimensi latent berdasarkan korelasi dan memilih donor dari kelompok target teacher yang sama; range-limited menyampel nilai dalam salah satu dari empat rentang kuantil per dimensi pada batch training. F-noise, advrot, dan headrot tidak disertakan.

Kode training dan definisi operator disematkan di notebook; folder ini dapat diimpor tanpa mengunggah file Python terpisah.
