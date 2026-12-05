# Rancangan TabPFN 3.5 dengan adapter SSL di decoder

**Status:** rancangan. Belum ada skor untuk arsitektur ini.

Tujuannya menguji apakah **baris train tanpa label bisa memperbaiki representasi query di dalam TabPFN 3.5**. Pada Pen Digits 1%, TabPFN langsung memperoleh Macro-F1 test **0,8734**, loop hard satu putaran **0,8802**, dan SSR-RCUS + Zero-out **0,8938**. Angka terakhir adalah pembanding historis test. [Hasil loop](../output/hasil_tabpfn_loop_full_32d35287e3/ringkasan.md) · [Pembanding SSR-RCUS](../output/hasil_tabpfn_konteks/full/ringkasan.md#pembanding-historis)

## Arsitektur

```text
Train berlabel ──► konteks TabPFN ──► key dan label untuk decoder asli
                            │
Train tanpa label ─► TabPFN beku ─► bank representasi ─┐
                                                    │
Baris query ──────► TabPFN beku ─► representasi ─► adapter tetangga ─► decoder asli ─► prediksi
```

Sisipkan adapter **setelah blok ICL dan normalisasi keluaran**, tepat pada tensor **`test_emb`** yang dibaca decoder asli TabPFN 3.5. Konteks asli tetap menghasilkan key dan label yang diperlukan decoder klasifikasi. Adapter hanya mengubah representasi query. Decoder, bobot pralatih, dan jalur label tetap sama, sehingga kontrol langsung bisa mematikan adapter. Titik sambungan ini terlihat di pemanggilan `self.heads(train_keys, test_emb, y_train_BN, ...)`. [Kode TabPFN 10.2.0](https://github.com/PriorLabs/TabPFN/blob/v10.2.0/src/tabpfn/architectures/tabpfn_v3_5.py#L2483-L2504)

Untuk representasi query `h`, ambil `k` tetangga terdekat dari bank train tanpa label, lalu hitung `h_baru = h + gate × Proj(attention(h, tetangga))`. Attention menimbang tetangga, proyeksi menghasilkan koreksi berukuran sama dengan `h`, dan gate mengatur besar koreksi. Mulai dengan **satu blok, bottleneck 32, dan k = 8** sebagai setelan pilot. Inisialisasi proyeksi terakhir ke nol dan gate ke nilai bukan nol. Sebelum training, cek kesetaraan prediksi dengan TabPFN langsung menggunakan preprocessing, checkpoint, dan anggota ensemble yang sama. Bank memakai representasi pada titik dan konteks yang sama untuk setiap estimator. Representasi dari konteks atau estimator berbeda diproses terpisah sampai decoder selesai.

## Training dan evaluasi

1. **Konteks silang untuk jalur berlabel.** Bagi train berlabel menjadi fold stratified. Saat satu fold menjadi query berlabel untuk menghitung CE, konteks label berasal dari fold lain. Buat ulang bank train tanpa label dengan konteks yang sama. Label query hanya masuk ke loss.
2. **Dua loss, satu adapter.** Latih adapter dengan CE pada query berlabel, ditambah loss konsistensi pada query train tanpa label. Untuk konsistensi, buang sebagian tetangga secara acak di salah satu view dan cocokkan probabilitasnya dengan view lengkap yang memakai stop-gradient. Keluarkan identitas query itu sendiri dari daftar tetangganya. Simpan CE dan konsistensi sebagai dua komponen yang bisa dimatikan secara terpisah.
3. **Decoder asli tetap di jalur gradien.** Encoder TabPFN dapat dijalankan beku dan tensor sebelum decoder dapat disimpan. Saat melatih adapter, teruskan outputnya ke decoder dengan autograd aktif walaupun bobot decoder beku. Jalur `predict_proba` dan ekspor NumPy yang dipakai eksperimen distilasi lama tidak bisa dipakai sebagai jalur gradien.
4. **Protokol induktif.** Setelah training, pakai konteks train berlabel penuh dan bank train tanpa label. Validasi dan test hanya menjadi query. Jangan memasukkan keduanya ke bank, ke loss, atau ke perhitungan normalisasi bank.

## Pilot yang membedakan sumber manfaat

Pakai **Pen Digits 1%**, split yang sama, dan seed **42, 123, 456**. Bandingkan dengan TabPFN asli, loop hard satu putaran, dan SSR-RCUS historis. Jalankan tiga kontrol model dengan bobot TabPFN dan anggaran optimisasi yang sama:

| Konfigurasi | Yang diukur |
|---|---|
| Adapter per baris, CE | Efek kapasitas adaptasi dari label yang tersedia |
| Adapter attention tetangga train tanpa label, CE | Efek akses ke struktur data tanpa label |
| Adapter attention yang sama, CE + konsistensi | Tambahan manfaat objective SSL |

Untuk menguji apakah **identitas tetangga** memberi informasi, tambahkan kontrol attention pada tetangga acak dengan ukuran bank dan jumlah tetangga yang sama. Laporkan macro-F1 dan recall per kelas serta selisih per seed. Pakai validasi untuk memilih arsitektur. Skor test dilaporkan setelah pilihan dikunci. Perluasan ke 10% dan 30%, NHANES, dan Superconductivity dilakukan setelah ada sinyal di pilot. Untuk dua tugas tersebut, pertahankan decoder regresi asli dan metrik masing-masing.

## Implementasi Kaggle untuk tiga dataset

Impor [notebook adapter SSL](../notebook/kaggle_tabpfn_adapter_ssl.ipynb), tambahkan split dari [arsip tahap 7](../../7-tabpfn-latent/kaggle_data.zip), aktifkan **GPU** dan **Internet**, lalu jalankan semua sel. Gunakan `MODE = "smoke"` untuk satu seed atau `MODE = "pilot"` untuk tiga seed pada 1% label. `MODE = "full"` menjalankan 1%, 10%, dan 30% label pada ketiga seed.

| Dataset | Loss supervised | Metrik utama validasi |
|---|---|---|
| NHANES | NLL distribusi TabPFN dengan target ordinal pada skala regresi estimator | QWK terkalibrasi ↑ |
| Pen Digits | Cross-entropy pada logit kelas asli | Macro-F1 ↑ |
| Superconductivity | NLL distribusi TabPFN dengan target pada skala regresi estimator | MSE ↓ |

Kelima metode dijalankan pada setiap dataset dan seed. Empat varian adapter memakai 120 langkah pada mode pilot dan full serta regularisasi KL berbobot 0,05 pada baris berlabel. Varian SSL memakai dua view atas baris tanpa label yang terpisah dari bank. KL konsistensi naik hingga bobot 0,5. Bank bawaan berisi 256 baris dari train tanpa label. Kontrol acak memakai delapan referensi acak yang sama untuk semua query dalam satu run. Konteks berlabel memakai StratifiedKFold untuk Pen Digits dan KFold untuk dua tugas regresi, mengikuti tahap 8 sebelumnya.

Notebook memeriksa prediksi adapter berinisialisasi nol terhadap baseline, lalu memilih checkpoint langkah 60 atau 120 berdasarkan validasi. `ringkasan.md` mengurutkan metode menurut rerata validasi. `paired_deltas.csv` mencatat selisih per seed dengan nilai positif berarti perbaikan. Arsip juga memuat `metrics.csv`, prediksi NPZ, dan bobot adapter. Urutan ini menguji metode baru terhadap TabPFN langsung dan kontrol adapter dalam run yang sama.

## Bukti yang mendukung rancangan

- **SemiTabICL** memberi PFN jalur eksplisit untuk baris konteks tanpa label dan melatihnya sejak pretraining. Preprint melaporkan kenaikan akurasi **0,4–1,1 poin persentase** dalam setting klasifikasi yang diuji. Ini bukti bahwa akses ke baris tanpa label bisa membantu PFN, dengan arsitektur, pretraining, dan benchmark yang berbeda dari eksperimen ini. [Kobialka dkk., §3](https://arxiv.org/html/2610.14989v1#S3)
- **RefineICL** menggunakan attention dan gate untuk mengoreksi representasi secara residual. Paper ini mendukung pola blok koreksi; sumber koreksi pada studi tersebut berasal dari support berlabel. [Zhou dkk.](https://arxiv.org/abs/2609.27679)
- **Jalur implementasi.** Pilot melatih adapter kecil pada data yang sudah ada. Jika ada sinyal tetapi adaptasi sangat bergantung pada seed, arah lanjutan adalah pretraining episodik adapter pada tugas lain yang punya pool tanpa label. Pen Digits tetap di luar data pretraining untuk evaluasi tersebut.
