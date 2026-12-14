# Asisten Belanja Dapur (TrolleyTalk)

TrolleyTalk adalah daftar belanja yang diisi lewat suara, dalam bahasa Indonesia. Cukup bilang
"Beli telur sama ikan" atau "Hapus santan", nanti sistem menentukan perintahnya (`tambah`, `centang`,
atau `hapus`) dan barang apa saja yang disebut. Ada 50 barang dapur yang dikenali.

Isi repo ini:

1. Dataset: 80 kalimat naskah yang dibaca 5 orang, jadi totalnya 400 rekaman.
2. Eksperimen: empat model pengenal suara (M0 sampai M3), semuanya diuji pada 80 rekaman uji yang sama.
3. Aplikasi web di folder `web/`. Model M1 jalan langsung di browser memakai sherpa-onnx WebAssembly,
   dan situsnya di-deploy ke Vercel.

Hasil akhirnya (80 rekaman uji, rinciannya ada di [`dokumentasi_hasil.md`](dokumentasi_hasil.md)):

| Model | Item F1 | Kalimat benar | Latensi p50 |
|---|---|---|---|
| M0 Whisper tiny (+prompt) | 0,855 | 45,0% | 351 ms |
| M1 Zipformer streaming fine-tune (int8), yang dipakai di web | 0,966 | 86,2% | 56 ms |
| M2 wav2vec2 XLS-R Indonesia (fine-tune) | 0,986 | 93,8% | 1745 ms |
| M3 BC-ResNet (kosakata tertutup) | 0,259 | 2,5% | 10 ms |

---

## Daftar dokumen

| Dokumen | Isi |
|---|---|
| [`dokumentasi_hasil.md`](dokumentasi_hasil.md) | Perbandingan hasil keempat model |
| [`DATASET.md`](DATASET.md) | Kartu dataset: isi, hasil pemeriksaan kualitas, keterbatasan |
| [`PANDUAN_REKAM.md`](PANDUAN_REKAM.md) | Rencana rekaman putaran 2, augmentasi realistis, dan uji bising |
| [`DOKUMENTASI_WEB.md`](DOKUMENTASI_WEB.md) | Build WebAssembly, Hugging Face, dan deploy Vercel |
| [`DOKUMENTASI_FINETUNE_M1.md`](DOKUMENTASI_FINETUNE_M1.md) | Proses fine-tune M1 di Colab |
| [`DOKUMENTASI_LATIH_M2.md`](DOKUMENTASI_LATIH_M2.md) | Proses fine-tune M2 di Colab |
| [`colab/`](colab/) | Notebook Colab yang dipakai untuk fine-tune M1, latih M2, dan build WebAssembly |
| Bagian [Alur kerja](#alur-kerja-dari-awal) di bawah | Urutan pengerjaan dari dataset sampai web |

---

## Struktur folder

Semua skrip Python sengaja diletakkan di folder akar dan dijalankan dari sana. Skrip-skripnya saling
`import` (contohnya `from nlu import parse`) dan memakai path relatif seperti `processed/` dan `hasil/`,
termasuk saat dijalankan di Colab. Jadi pengelompokan di bawah hanya menurut fungsi, bukan folder sungguhan.

```
Asisten-Belanja-Dapur/
├── README.md                     ← berkas ini
├── DOKUMENTASI_FINETUNE_M1.md    ← langkah fine-tune M1 di Colab
├── DOKUMENTASI_LATIH_M2.md       ← langkah fine-tune M2 di Colab
├── DOKUMENTASI_WEB.md            ← build WASM, Hugging Face, Vercel
├── dokumentasi_hasil.md          ← laporan hasil (dibuat buat_dokumentasi.py)
│
├── naskah_asli.csv               ← naskah 80 kalimat (ekspor dari Google Sheet)
├── script.csv                    ← naskah yang sudah dirapikan: id, jenis, transcript, items
├── metadata.csv                  ← daftar rekaman dan durasinya (dibuat validasi.py)
├── laporan_kualitas.csv          ← hasil QC per rekaman (dibuat cek_kualitas.py)
├── speakers.csv                  ← data pembicara (jenis kelamin, usia, logat, perangkat, tempat)
├── naskah_tambahan.csv           ← naskah rekaman putaran 2 (dibuat buat_naskah_tambahan.py)
├── lembar_rekam/                 ← urutan baca acak per pembicara untuk putaran 2
├── splits.json                   ← pembagian latih/val/uji untuk 5 putaran (dibuat splits.py)
├── segmen.json                   ← batas waktu tiap kata untuk M3 (potong_kata.py + perbaiki_segmen.py)
├── segmen_asli.json              ← salinan segmen.json sebelum diperbaiki
├── perbandingan_80.csv           ← perbandingan per rekaman (dibuat buat_dokumentasi.py)
│
├── raw/spk01..spk05/             ← rekaman asli (001.wav … 080.wav)
├── raw_backup_format/            ← salinan .wav yang formatnya palsu (perbaiki_format.py)
├── processed/spk01..spk05/       ← rekaman 16 kHz mono, dipakai semua model
├── processed_bising/             ← (tidak masuk Git) set uji bising dari buat_uji_bising.py
├── cek_klip/                     ← potongan kata untuk didengar manual (periksa_segmen.py)
│
├── models/
│   ├── zipformer_id/             ← ONNX asli M1 dari bookbot (unduh_model.py)
│   ├── m2/vocab.json             ← kosakata M2 (bobot .pt tidak masuk Git)
│   ├── m3_bcresnet_f*.pt         ← bobot M3 tiap putaran
│   ├── m1_pytorch/               ← (tidak masuk Git) checkpoint PyTorch untuk fine-tune
│   └── m1_ft/fold*/              ← (tidak masuk Git) M1 fine-tune dari ekspor_m1.py
│
├── hasil/                        ← keluaran tiap model (CSV per rekaman) untuk evaluasi
├── hasil_uji/                    ← keluaran mode --uji-cepat, tidak dipakai di laporan
│
├── colab/                        ← notebook Colab: finetune_m1, latih_m2, sherpa_onnxWebAssembly
├── *.py                          ← skrip, pengelompokannya ada di bawah
└── web/                          ← aplikasi TrolleyTalk (Vite + JavaScript)
```

---

## Daftar skrip Python

### Modul bersama

Modul-modul ini di-`import` oleh skrip lain dan tidak dijalankan sendiri.

| Berkas | Isi |
|---|---|
| `data.py` | Membaca `script.csv` dan daftar rekaman (`load_dataset`) |
| `splits.py` | Membagi data jadi 5 putaran. Data uji selalu berisi pembicara baru sekaligus kalimat baru. Dijalankan sekali untuk membuat `splits.json` |
| `nlu.py` | Mengubah teks jadi (intent, barang). `LEXICON` berisi 50 barang beserta nama lainnya |
| `nlu_phoneme.py` | NLU untuk keluaran fonem M1 (perlu `g2p_id_py`) |
| `metrics.py` | Edit distance, F1 barang, statistik latensi |
| `hasil_io.py` | Baca/tulis format CSV di `hasil/` |
| `augment.py` | Augmentasi saat pelatihan: derau dan kecepatan (lama), plus `AugmentasiRealistis` (keramaian, gema, dengung, mic murah, volume, jeda) |
| `m3_utils.py` | Fungsi untuk M3: penjajaran CTC, fitur mel, dekode |
| `bcresnet.py` | Arsitektur BC-ResNet (M3) |
| `m2_ringan.py` | Memangkas lapisan dan mengubah M2 ke int8 |

### 1. Menyiapkan dataset

| Urutan | Berkas | Kegunaan |
|---|---|---|
| 1 | `prepare_script.py` | `naskah_asli.csv` → `script.csv` |
| 2 | `perbaiki_format.py` | Membetulkan `.wav` di `raw/` yang formatnya palsu (salinannya ke `raw_backup_format/`) |
| 3 | `validasi.py` | Mencocokkan isi `raw/` dengan naskah → `metadata.csv` |
| 4 | `diagnosa_clipping.py` | Mengecek clipping pada satu pembicara (opsional) |
| 5 | `konversi.py` | `raw/` → `processed/` (16 kHz mono, perlu `ffmpeg`) |
| 6 | `cek_processed.py` | Memastikan semua berkas di `processed/` sudah 16 kHz mono |
| 7 | `splits.py` | Membuat `splits.json` |
| 8 | `cek_kualitas.py` | QC otomatis (level, SNR, jeda, terpotong, tempo) → `laporan_kualitas.csv` |
| – | `buat_uji_bising.py` | Membuat set uji bising di `processed_bising/` (pasar SNR 20/10/5 dB, dapur) |
| – | `buat_naskah_tambahan.py` | Naskah putaran 2 yang seimbang → `naskah_tambahan.csv`, `lembar_rekam/` |

### 2. M0, Whisper tanpa pelatihan

| Berkas | Kegunaan |
|---|---|
| `run_m0_whisper.py` | faster-whisper (CPU) + `nlu.py` → `hasil/m0_*.csv` |

### 3. M1, Zipformer streaming berbasis fonem (dipakai di web)

| Berkas | Kegunaan | Tempat menjalankan |
|---|---|---|
| `unduh_model.py` | Mengunduh ONNX asli ke `models/zipformer_id/` | Laptop |
| `cek_fonem.py` | Mengecek apakah fonem g2p cocok dengan `tokens.txt` | Laptop / Colab |
| `run_m1_zipformer.py` | Inferensi streaming + NLU fonem → `hasil/m1*.csv` | Laptop |
| `tune_kw.py` | Memilih toleransi kata perintah tanpa melihat pembicara uji | Laptop |
| `unduh_m1_pytorch.py` | Mengunduh checkpoint PyTorch ke `models/m1_pytorch/` | Colab |
| `latih_m1.py` | Fine-tune 5 putaran → `exp_m1/` | Colab (GPU) |
| `ekspor_m1.py` | `exp_m1/` → ONNX di `models/m1_ft/fold*/` | Colab |
| `unggah_model_hf.py` | Mengunggah M1 fine-tune ke Hugging Face untuk web | Laptop |
| `ekspor_nlu_web.py` | Pola NLU fonem → `web/public/nlu_patterns.json` | Laptop |

### 4. M2, wav2vec2 XLS-R Indonesia

| Berkas | Kegunaan |
|---|---|
| `ukur_kecepatan_m2.py` | Mengukur latensi beberapa varian M2 (bobot tidak diunduh) |
| `latih_m2.py` | Fine-tune 5 putaran di GPU → `hasil/m2_zeroshot.csv`, `hasil/m2_finetune.csv` |

### 5. M3, BC-ResNet dengan kosakata tertutup

| Urutan | Berkas | Kegunaan |
|---|---|---|
| 1 | `potong_kata.py` | Forced alignment → `segmen.json` |
| 2 | `perbaiki_segmen.py` | Melebarkan batas kata (salinan lama ke `segmen_asli.json`) |
| 3 | `periksa_segmen.py` | Memotong klip ke `cek_klip/` supaya bisa didengar |
| 4 | `latih_m3.py` | Melatih dari nol → `hasil/m3_bcresnet.csv`, `models/m3_bcresnet_f*.pt` |

### 6. Evaluasi dan analisis

Skrip di bagian ini hanya membaca berkas di `hasil/`, tidak menjalankan model.

| Berkas | Kegunaan |
|---|---|
| `evaluasi.py` | Ringkasan metrik untuk satu atau beberapa hasil (`--uji80`, `--spk`) |
| `diagnosa_hasil.py` | Membedah kesalahan di satu berkas hasil |
| `reparse.py` | Menghitung ulang NLU dari keluaran ASR yang tersimpan (`--kw-rate`, `--tag`) |
| `gabung_hasil.py` | Menggabungkan beberapa CSV hasil, misalnya per putaran |
| `gabung_model.py` | Analisis kaskade: model cepat dulu, lalu model akurat |
| `evaluate_nlu.py` | Menguji NLU teks dengan salah dengar buatan |
| `evaluate_phoneme.py` | Menguji NLU fonem dengan kesalahan fonem buatan |
| `buat_dokumentasi.py` | Membuat `dokumentasi_hasil.md` dan `perbandingan_80.csv` |

---

## Alur kerja dari awal

```
naskah_asli.csv ─prepare_script─> script.csv
raw/ ─perbaiki_format─> validasi ─> konversi ─> processed/ ─splits─> splits.json
                                                   │
       ┌───────────────┬───────────────────────────┼─────────────────────────┐
       M0              M1                          M2                        M3
  run_m0_whisper  run_m1_zipformer (tanpa FT)   latih_m2 (Colab)     potong_kata → perbaiki_segmen
                  latih_m1 → ekspor_m1 (Colab)                       → latih_m3
                  run_m1_zipformer ×5 (laptop)
       └───────────────┴──────────── hasil/*.csv ──┴─────────────────────────┘
                                         │
                     evaluasi / reparse / gabung_hasil / buat_dokumentasi
                                         │
                                 dokumentasi_hasil.md
M1 fine-tune ─unggah_model_hf + ekspor_nlu_web─> web/ ─> Vercel
```

### Lingkungan

Skrip dijalankan dengan Python 3.12.4 dan `ffmpeg`. Repo ini belum punya
`requirements.txt`. Paket yang dipakai di tiap bagian:

| Bagian | Paket |
|---|---|
| Dataset, evaluasi | numpy, soundfile |
| M0 | faster-whisper |
| M1 (inferensi, NLU fonem, unduh model) | sherpa-onnx, g2p_id_py, huggingface_hub |
| M1 (pelatihan di Colab) | torch 2.14.0, k2, icefall, lhotse, onnx, onnxruntime |
| M2, M3, `potong_kata.py` | torch, transformers |
| Web | Node.js v24.18.0, Vite 7 |

Rincian lingkungan pelatihan M1 ada di [`DOKUMENTASI_FINETUNE_M1.md`](DOKUMENTASI_FINETUNE_M1.md).

### 1. Dataset

Naskah di `naskah_asli.csv` dirapikan oleh `prepare_script.py` menjadi `script.csv`. Sebagian rekaman di
`raw/` ternyata berformat palsu (ekstensi `.wav` tetapi isinya format lain), dan berkas itu dibetulkan
oleh `perbaiki_format.py` dengan salinan aslinya disimpan di `raw_backup_format/`. `validasi.py` lalu
mencocokkan rekaman dengan naskah dan menulis `metadata.csv`. `konversi.py` mengubah semua rekaman ke
16 kHz mono di `processed/`, dan `cek_processed.py` memastikan ke-400 berkas sudah benar formatnya.
Terakhir, `splits.py` membuat `splits.json` berisi pembagian 5 putaran.

### 2. M0 Whisper

Whisper tiny dijalankan dengan `run_m0_whisper.py`, sekali tanpa prompt dan sekali dengan daftar barang
sebagai prompt (`hasil/m0_tiny_prompt.csv`). NLU untuk hasil dengan prompt kemudian dihitung ulang dengan
`reparse.py`, menghasilkan `hasil/m0_tiny_prompt_nlu2.csv` yang dipakai di laporan.

### 3. M1 Zipformer

Model ONNX asli dari bookbot diunduh dengan `unduh_model.py` dan dijalankan tanpa fine-tune sebagai
pembanding (`hasil/m1_int8.csv`). Fine-tune dikerjakan di Colab dan evaluasinya di laptop. Hasil akhirnya
`hasil/m1_finetune_full.csv`. Prosesnya dicatat di [`DOKUMENTASI_FINETUNE_M1.md`](DOKUMENTASI_FINETUNE_M1.md).

### 4. M2 wav2vec2

M2 dilatih di Colab dengan GPU. Uji cepat dijalankan lebih dulu, lalu lima putaran dibagi dua bagian
(putaran 0–2 dan 3–4). Hasil kedua bagian digabung dengan `gabung_hasil.py` menjadi
`hasil/m2_finetune_full.csv` dan `hasil/m2_zeroshot_full.csv`. Prosesnya dicatat di
[`DOKUMENTASI_LATIH_M2.md`](DOKUMENTASI_LATIH_M2.md).

### 5. M3 BC-ResNet

Batas waktu tiap kata dicari dengan forced alignment (`potong_kata.py`), lalu dilebarkan oleh
`perbaiki_segmen.py`. Potongan kata di `cek_klip/` didengar manual untuk mengecek hasilnya
(`periksa_segmen.py`). Setelah uji cepat, M3 dilatih dari nol di CPU laptop dengan `latih_m3.py` (sekitar 30 menit) dan hasilnya ditulis ke
`hasil/m3_bcresnet.csv`.

### 6. Evaluasi dan dokumentasi

Semua berkas di `hasil/` diringkas dengan `evaluasi.py --uji80`. Kesalahan tiap model dibedah dengan
`diagnosa_hasil.py`, dan kombinasi M1 dengan M2 dianalisis dengan `gabung_model.py`. Ringkasan akhirnya
dibuat oleh `buat_dokumentasi.py` menjadi `dokumentasi_hasil.md` dan `perbandingan_80.csv`.

### 7. Web

Pola NLU fonem diekspor ke `web/public/nlu_patterns.json` dengan `ekspor_nlu_web.py`. Pengecekan
`npm run cek-nlu` menghasilkan 400 rekaman, 400 sama, dan 0 beda antara NLU JavaScript dan Python. Build
WebAssembly, penyimpanan model di Hugging Face, dan deploy ke Vercel dicatat di
[`DOKUMENTASI_WEB.md`](DOKUMENTASI_WEB.md).

---

## Nama berkas di `hasil/`

| Pola | Maksudnya |
|---|---|
| `m0_tiny`, `m0_tiny_prompt` | Whisper tiny, tanpa atau dengan daftar barang sebagai prompt |
| `m1`, `m1_int8` | M1 tanpa fine-tune, fp32 atau int8 |
| `m1_ft_f0` … `m1_ft_f4` | M1 fine-tune per putaran, digabung menjadi `m1_finetune_full` |
| `m2_zeroshot*`, `m2_finetune*` | M2 sebelum dan sesudah fine-tune. `_f0_1_2`, `_f3_4`, `_f4` berisi sebagian putaran, `_full` gabungannya |
| `m3_bcresnet*` | M3. `_f0`, `_f1_2`, `_f3_4` berisi sebagian putaran |
| akhiran `_nlu2` | NLU-nya dihitung ulang dengan `reparse.py` |
| akhiran `_kw30` | Dibuat dengan `reparse.py --kw-rate 0.30 --tag kw30`. Pengaturannya dicari dengan melihat sebagian rekaman uji, sehingga tidak dipakai sebagai pembanding utama |

`buat_dokumentasi.py` memakai `m0_tiny_prompt_nlu2`, `m1_int8`, `m1_finetune_full`, `m2_finetune_full`,
dan `m3_bcresnet`.
