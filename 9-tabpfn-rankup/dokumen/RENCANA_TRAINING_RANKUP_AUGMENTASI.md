# Rencana training TabPFN + RankUp dengan augmentasi

## Tujuan

Mencari nilai weak serta strong yang cocok untuk tiap dataset, persentase label, dan operator augmentasi latent, lalu menjalankan RankUp dengan augmentasi terpilih.

Alur eksperimennya:

1. Cari pasangan weak/strong terbaik memakai data validasi.
2. Kunci pasangan tersebut.
3. Jalankan eksperimen akhir dengan tiga seed.
4. Laporkan hasil test dari model akhir.

## Status rencana dan implementasi

Status di bawah membedakan kode augmentasi di eksperimen terdahulu dari implementasi khusus untuk runner TabPFN + RankUp-distilasi native tahap 9.

| Augmentasi latent | Ada kode pada eksperimen sebelumnya | Implementasi di runner tahap 9 | Hasil tahap 9 |
|---|---:|---:|---:|
| Gaussian | ✅ Tahap 5 dan 7 | ✅ Grid dengan `rankup_distill` | ✅ Run Kaggle selesai; 1%: 70/80 skor valid |
| Zero-out | ✅ Tahap 5 dan 7 | ✅ | ✅ Run Kaggle selesai; 1%: 57/80 skor valid |
| SCARF | ✅ Tahap 5 dan 7 | ✅ | ✅ Run Kaggle selesai; 1%: 73/80 skor valid |
| TabCutMix | ✅ Tahap 5 dan 7 | ✅ | ✅ Run Kaggle selesai; 1%: 74/80 skor valid |
| Dropout | ✅ Tahap 5 dan 7 | ✅ | ✅ Run Kaggle selesai; 1%: 62/80 skor valid |
| Angular | ✅ Tahap 5 dan 7 | ✅ | ✅ Run Kaggle selesai; grid 20 pasangan/dataset, 64/80 skor valid |
| TabCutMix Plus | ✅ Tahap 4, adaptasi latent | ✅ | ✅ Run Kaggle selesai; 1%: 71/80 skor valid |
| Range-limited | ✅ Tahap 4, adaptasi latent | ✅ | ✅ Run Kaggle selesai; 1%: 74/80 skor valid |

| Tahap kerja | Rencana | Status sekarang |
|---|---|---|
| Pencarian weak/strong | Per persentase: gelombang operator di empat akun, setiap operator mencakup 4 dataset | 🟡 Delapan run Kaggle selesai pada 1%. Notebook 10%/30% satu-run sudah siap; run belum dimulai |
| Training akhir | Parameter terpilih, tiga seed (42, 123, 456), per persentase | ⬜ Belum dimulai |
| Evaluasi test akhir | Setelah parameter dan checkpoint dipilih dari validation | ⬜ Belum ada dalam grid saat ini |

Status run Kaggle dipisahkan dari cakupan hasilnya. Delapan run yang tercantum selesai pada 1% dan seed 42. Semua memakai 20 pasangan per dataset; angka di bawah menghitung baris yang punya skor validation. Notebook 10%/30% sudah disiapkan untuk mengerjakan pencarian dan training tiga seed otomatis; notebook tersebut belum dijalankan.

### Berkas hasil yang sudah diperiksa

| Operator | ZIP pencarian | Skor validation | Status run Kaggle |
|---|---|---:|---|
| Gaussian | [`hasil_tahap9_search_gaussian_label01_v1.zip`](../output/hasil_tahap9_search_gaussian_label01_v1.zip) | 70/80 | ✅ Selesai |
| Dropout | [`hasil_tahap9_search_dropout_label01_v1.zip`](../output/hasil_tahap9_search_dropout_label01_v1.zip) | 62/80 | ✅ Selesai |
| Angular | [`hasil_tahap9_search_angular_label01_v1.zip`](../output/hasil_tahap9_search_angular_label01_v1.zip) | 64/80 | ✅ Selesai; 20 pasangan/dataset |
| Range-limited | [`hasil_tahap9_search_range_limited_label01_v1.zip`](../output/hasil_tahap9_search_range_limited_label01_v1.zip) | 74/80 | ✅ Selesai |
| SCARF | [`hasil_tahap9_search_scarf_label01_v1.zip`](../output/hasil_tahap9_search_scarf_label01_v1.zip) | 73/80 | ✅ Selesai |
| TabCutMix | [`hasil_tahap9_search_tabcutmix_label01_v1.zip`](../output/hasil_tahap9_search_tabcutmix_label01_v1.zip) | 74/80 | ✅ Selesai |
| TabCutMix Plus | [`hasil_tahap9_search_tabcutmix_plus_label01_v1.zip`](../output/hasil_tahap9_search_tabcutmix_plus_label01_v1.zip) | 71/80 | ✅ Selesai |
| Zero-out | [`hasil_tahap9_search_zero_out_label01_v1.zip`](../output/hasil_tahap9_search_zero_out_label01_v1.zip) | 57/80 | ✅ Selesai |

Ada dua arsip lama yang tidak dihitung sebagai hasil rencana saat ini: grid Gaussian 1% berisi 80/80 pasangan tetapi memakai RankUp tanpa distilasi; arsip Optuna lama mencatat pencarian Gaussian dan belum menyediakan hasil training akhir tiga seed/test.

## Jadwal Kaggle dengan empat akun

Fokuskan satu persentase label sampai pencarian selesai, lalu lanjut ke persentase berikutnya: **1% → 10% → 30%**. Setiap akun menjalankan satu operator untuk keempat dataset. Dua gelombang pencarian untuk tiap persentase:

| Gelombang | Akun 1 | Akun 2 | Akun 3 | Akun 4 |
|---|---|---|---|---|
| 1 | Gaussian | Zero-out | SCARF | TabCutMix |
| 2 | Dropout | Angular | TabCutMix Plus | Range-limited |

Setiap gelombang mencakup empat dataset pada persentase yang sama. TabCutMix Plus dan range-limited sudah diimplementasikan sebagai adaptasi latent. F-noise sengaja tidak dimasukkan.

Grid Gaussian lama yang lengkap memakai RankUp tanpa distilasi. Grid Gaussian 1% baru dengan `rankup_distill` sudah berjalan, tetapi baru 70/80 pasangan selesai; arsip lama tetap menjadi eksperimen pembanding.

Run grid lama memerlukan **5 jam 13 menit 27 detik** untuk satu operator Gaussian, empat dataset, dan 20 pasangan weak/strong pada dua T4, tetapi tanpa distilasi. Ini patokan awal saja; distilasi menambah prediksi teacher, jadi ukur ulang smoke run sebelum membagi beban penuh. Simpan hasil ZIP terpisah dengan ID unik untuk tiap akun dan run. Jangan menggabungkan pencarian dan training tiga seed dalam satu sesi Kaggle.

## Setup eksperimen

- **Model:** student TabPFN 3.5 dengan RankUp dan decoder regresi native TabPFN.
- **Distilasi:** aktif di semua run. Teacher TabPFN 3.5 beku dilatih dengan data berlabel dan memberi target prediksi untuk data tanpa label; student menerima loss RankUp ditambah MSE distilasi berbobot 1,0.
- **Dataset:** NHANES, Wine Quality Red, Superconductivity, dan Elevators SSDKL.
- **Persentase data berlabel:** 1%, 10%, dan 30% dari train pool. Sisa train pool menjadi data tanpa label.
- **Seed evaluasi akhir:** 42, 123, dan 456.
- **Validasi:** dipakai untuk memilih pasangan weak/strong dan checkpoint.
- **Test:** hanya dipakai untuk menilai konfigurasi akhir yang sudah dipilih.

NHANES dan Wine Quality Red diperlakukan sebagai regresi ordinal dan dinilai dengan QWK terkalibrasi. Superconductivity dan Elevators SSDKL dinilai dengan MSE. Untuk QWK, nilai lebih tinggi lebih baik; untuk MSE, lebih rendah lebih baik.

## Augmentasi latent yang dibandingkan

Semua augmentasi dalam eksperimen ini diterapkan pada representasi **latent TabPFN**. Tujuh operator inti sudah pernah dipakai di latent pada tahap 5–7. Dua operator dari tahap 4 perlu diadaptasi ke latent dan menjadi perluasan setelah operator inti.

| Kelompok | Augmentasi latent |
|---|---|
| Operator latent dari tahap 5–7 | Gaussian, zero-out, SCARF, TabCutMix, dropout, dan angular |
| Adaptasi dari augmentasi input tahap 4 ke latent | TabCutMix Plus dan range-limited; keduanya sudah tersedia di runner tahap 9 |

TabCutMix Plus dan range-limited merupakan adaptasi, bukan penerapan kode input apa adanya. TabCutMix Plus mengelompokkan dimensi latent berdasarkan korelasi dan memilih donor dari kelompok target teacher yang sama. Range-limited menyampel nilai dari salah satu empat rentang kuantil per dimensi pada batch training.

Di tahap 7, augmentasi latent diterapkan ke hidden layer MLP di atas embedding TabPFN beku. Di tahap 9, noise Gaussian grid yang sudah berjalan diterapkan ke representasi ICL TabPFN sebelum decoder native. Keduanya augmentasi latent, tetapi lokasi dan bagian model yang dilatih berbeda. Untuk tahap 9, tiap operator latent perlu dipasang pada representasi ICL sebelum decoder. Run tanpa augmentasi tidak dimasukkan.

## Tahap 1 — pencarian nilai weak/strong

Untuk setiap kombinasi **dataset × persentase label × augmentasi latent**, cari nilai weak dan strong menggunakan satu seed pencarian yang ditetapkan, misalnya seed 42.

- Gunakan train dan validation saja. Jangan gunakan test saat pencarian.
- Cari kedua nilai secara bersama sebagai pasangan, bukan mencari weak lalu strong secara terpisah.
- Pakai rentang dan langkah pencarian yang sesuai dengan operator. Semua operator memakai 20 pasangan per dataset. Grid Angular memakai 5 nilai cosine weak `(0.6, 0.7, 0.8, 0.9, 1.0)` dan 4 nilai cosine strong `(0.2, 0.3, 0.4, 0.5)`.
- Catat seluruh pasangan yang dicoba, skor validasi, checkpoint terbaik, waktu, dan status run.
- Pilih pasangan dengan metrik utama validasi: QWK terkalibrasi untuk dataset ordinal dan MSE untuk dataset regresi.
- Simpan konfigurasi terbaik per dataset, persentase label, dan augmentasi.

Pencarian nilai dilakukan terpisah untuk 1%, 10%, dan 30%, karena kekuatan augmentasi terbaik dapat berubah saat jumlah label berubah. Grid Gaussian lama menjadi pilot untuk RankUp tanpa distilasi. Pencarian `rankup_distill` 1% sudah berjalan untuk semua delapan operator.

## Tahap 2 — training akhir tiga seed

Setelah pasangan weak/strong dikunci, jalankan ulang tiap konfigurasi augmentasi dengan seed 42, 123, dan 456. Ketiga seed memakai pasangan weak/strong hasil pencarian yang sama untuk kondisi tersebut.

RankUp dan augmentasi tetap aktif pada seluruh run akhir. Pilih checkpoint menggunakan validation, lalu hitung skor test satu kali untuk checkpoint terpilih.

Laporkan rerata dan simpangan baku test dari tiga seed, bersama skor tiap seed. Sertakan juga skor validation agar proses pemilihan model dapat ditelusuri.

## Ukuran eksperimen

Untuk delapan operator yang direncanakan dengan `rankup_distill`:

- Pencarian: `4 dataset × 3 persentase × 8 operator = 96` kondisi pencarian. Setiap kondisi memakai 20 pasangan weak/strong (1.920 skor validation yang direncanakan seluruhnya).
- Training akhir: `4 dataset × 3 persentase × 8 operator × 3 seed = 288` run RankUp dengan augmentasi.

Termasuk 24 kondisi pencarian dan 72 run akhir untuk TabCutMix Plus dan range-limited setelah adaptasi latent siap.

Jumlah run besar. Mulai dengan smoke run satu dataset dan satu persentase untuk memastikan pipeline, penyimpanan hasil, dan resume berjalan. Jalankan pencarian dan training akhir dalam sesi terpisah, dengan satu persentase sebagai fokus tiap siklus.

## Berkas hasil

Simpan satu folder eksperimen dengan:

- konfigurasi, versi kode, hash input, dan checkpoint TabPFN;
- tabel seluruh hasil pencarian weak/strong;
- konfigurasi pasangan terpilih;
- log training dan skor validation/test per seed;
- ringkasan rerata dan simpangan baku tiga seed.

Nama setiap run perlu memuat dataset, persentase label, augmentasi, seed, serta ID eksperimen agar run dapat dilanjutkan tanpa menimpa hasil lain.

## Batas interpretasi

Hasil grid weak/strong memilih kandidat berdasarkan validation, sehingga hasil validation terbaik bersifat selektif. Perbandingan akhir antaroperator didasarkan pada test dari training tiga seed dengan parameter yang sudah dikunci. Rencana ini membandingkan operator augmentasi latent di dalam RankUp-distilasi; karena tidak ada run tanpa augmentasi, eksperimen ini tidak mengukur besarnya manfaat augmentasi terhadap RankUp-distilasi biasa.

Hasil pencarian `rankup_distill` yang tersedia saat ini mencakup semua delapan operator pada 1% dan seed 42, masing-masing dengan 20 pasangan per dataset. Persentase 10%/30% belum dijalankan. Grid Gaussian lama tanpa distilasi dapat dipakai sebagai pembanding, tetapi tidak menggantikan hasil rencana ini.
