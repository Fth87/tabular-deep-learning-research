# Pen Digits 1% · pseudo-label berbobot

Peringkat memakai Macro-F1 validasi. Skor test mengikuti metode yang sama.
Referensi test historis tahap 6 SSR-RCUS + Zero-out: 0,8938.

| Metode | Validasi | Test |
|---|---:|---:|
| weighted_label_only | 0.9124 ± 0.0032 | 0.8734 ± 0.0109 |
| consensus_weighted | 0.9123 ± 0.0071 | 0.8700 ± 0.0062 |
| consensus_flat | 0.9121 ± 0.0074 | 0.8702 ± 0.0063 |
| tabpfn_selection_flat | 0.9121 ± 0.0075 | 0.8708 ± 0.0053 |
| tabpfn | 0.9092 ± 0.0023 | 0.8734 ± 0.0023 |
| kumo | 0.9035 ± 0.0001 | 0.8717 ± 0.0031 |

| Perbandingan | Δ Val | Δ Test | Menang test |
|---|---:|---:|---:|
| consensus_weighted vs tabpfn | +0.0031 | -0.0035 | 1/3 |
| consensus_weighted vs weighted_label_only | -0.0000 | -0.0035 | 1/3 |
| consensus_weighted vs consensus_flat | +0.0002 | -0.0002 | 1/3 |
| consensus_flat vs tabpfn_selection_flat | +0.0000 | -0.0006 | 0/3 |
| kumo vs tabpfn | -0.0057 | -0.0018 | 1/3 |
