# TabPFN 3.5 · Adapter tetangga SSL

Rerata ± SD antar seed. Urutan metode dan pemilihan checkpoint memakai validasi.

## nhanes · 1% · qwk_calibrated ↑

| Metode | Validasi | Test |
|---|---:|---:|
| tabpfn | 0.2645 ± 0.0096 | 0.2741 ± 0.0063 |
| adapter_random | 0.2462 ± 0.0367 | 0.2531 ± 0.0284 |
| adapter_neighbors | 0.0823 ± 0.1155 | 0.1250 ± 0.1008 |
| adapter_ssl | 0.0767 ± 0.1193 | 0.1255 ± 0.0992 |
| adapter_local | 0.0431 ± 0.1573 | 0.0698 ± 0.1314 |

## nhanes · 10% · qwk_calibrated ↑

| Metode | Validasi | Test |
|---|---:|---:|
| adapter_ssl | 0.3616 ± 0.0190 | 0.3386 ± 0.0030 |
| adapter_neighbors | 0.3582 ± 0.0170 | 0.3421 ± 0.0073 |
| adapter_random | 0.3564 ± 0.0167 | 0.3431 ± 0.0029 |
| adapter_local | 0.3555 ± 0.0147 | 0.3423 ± 0.0063 |
| tabpfn | 0.3521 ± 0.0027 | 0.3384 ± 0.0079 |

## nhanes · 30% · qwk_calibrated ↑

| Metode | Validasi | Test |
|---|---:|---:|
| tabpfn | 0.3926 ± 0.0015 | 0.4240 ± 0.0018 |
| adapter_neighbors | 0.3782 ± 0.0121 | 0.4240 ± 0.0067 |
| adapter_ssl | 0.3782 ± 0.0121 | 0.4243 ± 0.0072 |
| adapter_random | 0.3773 ± 0.0033 | 0.4246 ± 0.0059 |
| adapter_local | 0.3765 ± 0.0052 | 0.4248 ± 0.0046 |

## pendigits · 1% · macro_f1 ↑

| Metode | Validasi | Test |
|---|---:|---:|
| tabpfn | 0.9092 ± 0.0023 | 0.8734 ± 0.0023 |
| adapter_ssl | 0.9040 ± 0.0059 | 0.8776 ± 0.0038 |
| adapter_random | 0.9030 ± 0.0028 | 0.8725 ± 0.0062 |
| adapter_neighbors | 0.9030 ± 0.0048 | 0.8770 ± 0.0042 |
| adapter_local | 0.9024 ± 0.0057 | 0.8732 ± 0.0027 |

## pendigits · 10% · macro_f1 ↑

| Metode | Validasi | Test |
|---|---:|---:|
| adapter_random | 0.9898 ± 0.0004 | 0.9700 ± 0.0023 |
| adapter_ssl | 0.9896 ± 0.0010 | 0.9701 ± 0.0027 |
| adapter_local | 0.9896 ± 0.0010 | 0.9705 ± 0.0028 |
| adapter_neighbors | 0.9893 ± 0.0006 | 0.9707 ± 0.0030 |
| tabpfn | 0.9887 ± 0.0000 | 0.9703 ± 0.0019 |

## pendigits · 30% · macro_f1 ↑

| Metode | Validasi | Test |
|---|---:|---:|
| adapter_local | 0.9971 ± 0.0004 | 0.9833 ± 0.0002 |
| tabpfn | 0.9971 ± 0.0004 | 0.9841 ± 0.0006 |
| adapter_neighbors | 0.9969 ± 0.0004 | 0.9818 ± 0.0005 |
| adapter_ssl | 0.9969 ± 0.0004 | 0.9820 ± 0.0006 |
| adapter_random | 0.9969 ± 0.0010 | 0.9832 ± 0.0008 |

## superconductivity · 1% · mse ↓

| Metode | Validasi | Test |
|---|---:|---:|
| adapter_random | 286.6146 ± 2.2330 | 320.1889 ± 2.6247 |
| tabpfn | 288.0653 ± 1.1060 | 318.1292 ± 0.1611 |
| adapter_neighbors | 293.2647 ± 4.7589 | 326.1126 ± 2.5949 |
| adapter_ssl | 293.3943 ± 4.8329 | 326.2916 ± 2.7147 |
| adapter_local | 294.9119 ± 3.8222 | 327.3105 ± 2.1799 |

## superconductivity · 10% · mse ↓

| Metode | Validasi | Test |
|---|---:|---:|
| adapter_random | 149.2990 ± 0.4824 | 162.9089 ± 0.0868 |
| adapter_neighbors | 149.5973 ± 0.5992 | 163.2655 ± 0.2094 |
| adapter_ssl | 149.5977 ± 0.5992 | 163.2669 ± 0.2171 |
| adapter_local | 149.7982 ± 0.3780 | 163.4236 ± 0.3066 |
| tabpfn | 150.0632 ± 0.1176 | 163.3744 ± 0.3278 |

## superconductivity · 30% · mse ↓

| Metode | Validasi | Test |
|---|---:|---:|
| adapter_local | 105.4642 ± 1.0481 | 116.4754 ± 0.4080 |
| adapter_random | 105.4732 ± 1.1700 | 116.4407 ± 0.4667 |
| adapter_neighbors | 105.4975 ± 1.1521 | 116.4779 ± 0.4865 |
| adapter_ssl | 105.4976 ± 1.1522 | 116.4777 ± 0.4866 |
| tabpfn | 105.5898 ± 1.1097 | 116.3785 ± 0.4766 |

