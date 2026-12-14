# Panduan Rekaman Putaran 2

Tujuan putaran 2: menambal kelemahan dataset v1 (lihat [`DATASET.md`](DATASET.md)) tanpa merusak
eksperimen yang sudah dilaporkan. **Hasil v1 tetap dipakai apa adanya**; data v2 adalah eksperimen tambahan.

## 1. Siapkan naskah

```bash
python buat_naskah_tambahan.py --pembicara spk01 spk02 spk03 spk04 spk05 spk06 spk07 spk08
```

- `naskah_tambahan.csv` berisi kalimat baru (id mulai 81, format sama dengan `script.csv`).
- `lembar_rekam/spkXX.csv` berisi urutan baca **acak per orang**, supaya kelelahan di akhir sesi
  tidak selalu jatuh pada kalimat yang sama. Kolom `nama_file` adalah nama berkas yang harus disimpan.
- Opsi `--frasa-baru` menambah kata perintah yang belum dikenal `nlu.py` (coret, batalin, hapusin,
  keluarin). Pakai hanya jika NLU sudah diperbarui; menambah kata ke `INTENT_HAPUS` juga mengubah
  kelas kata kunci M3, jadi M3 perlu dilatih ulang.

## 2. Siapa yang merekam

| Prioritas | Pembicara | Naskah |
|---|---|---|
| 1 | 3 orang baru atau lebih (spk06, spk07, ...): usahakan campuran laki-laki/perempuan, usia, dan logat daerah | naskah lama **dan** tambahan |
| 2 | spk01–spk05 | naskah tambahan saja |

Pembicara baru paling berharga: dengan 5 orang, tiap putaran uji hanya punya 1 pembicara uji.
Catat setiap pembicara di `speakers.csv` (tanpa nama asli; cukup kode `spkXX`).

## 3. Cara merekam

| Hal | Aturan |
|---|---|
| Perangkat | Mikrofon HP (seperti pengguna nanti), bukan mic eksternal. Catat merek HP di `speakers.csv` |
| Format | WAV, 16 kHz atau 48 kHz, mono. Jangan rekam ke MP3/M4A lalu diganti namanya jadi .wav (`perbaiki_format.py` lahir dari masalah ini) |
| Jarak | Sekitar 20–40 cm, HP dipegang seperti mau bicara ke asisten |
| Jeda | **Diam sekitar setengah detik** setelah menekan rekam dan sebelum menekan stop |
| Volume | Bicara biasa. Setelah 5 rekaman pertama, jalankan `cek_kualitas.py`: level rata-rata sebaiknya sekitar −20 dBFS |
| Gaya | Bicara wajar seperti ke teman, boleh sedikit tidak sempurna. Jika salah baca berat, ulangi rekaman itu |
| Tempat | Sebagian besar di ruangan biasa. **Sekitar 1/4 rekaman** direkam di tempat ramai sungguhan (dapur saat masak, minimarket, pasar); tulis di kolom `lingkungan` |

## 4. Setelah merekam

```bash
# 1. cadangkan berkas v1: script.csv -> script_v1.csv, splits.json -> splits_v1.json
#    simpan rekaman ke raw/spkXX/<nama_file> (pembicara lama: 081.wav dst. di folder yang sama)
#    lalu tambahkan baris naskah_tambahan.csv (tanpa header) ke akhir script.csv
# 2. validasi, konversi, dan periksa kualitas
python validasi.py
python konversi.py
python cek_kualitas.py
# 3. dengarkan semua rekaman yang tercantum di "Perlu didengar ulang", rekam ulang bila perlu
# 4. buat pembagian baru (splits.json v1 jangan ditimpa)
python splits.py
```

## 5. Augmentasi dan uji ketahanan (bisa dikerjakan sekarang, tanpa rekaman baru)

```bash
# set uji bising: pasar_snr20, pasar_snr10, pasar_snr5, dapur (struktur sama dengan processed/)
python buat_uji_bising.py

# model yang sudah ada diuji pada kondisi bising
python run_m1_zipformer.py --int8 --audio processed_bising/pasar_snr10 --out hasil/bising/m1_int8_pasar_snr10.csv
python run_m0_whisper.py --prompt --audio processed_bising/pasar_snr10 --out hasil/bising/m0_tiny_prompt_pasar_snr10.csv
python evaluasi.py hasil/bising/m1_int8_pasar_snr10.csv

# latih ulang dengan augmentasi realistis (babble, gema, dengung, mic murah); hasil lama tidak tertimpa
python latih_m2.py --aug realistis
python latih_m1.py --resep $RESEP --aug realistis --exp-dir exp_m1_augreal
```

Dengan begitu laporan bisa menunjukkan tabel "bersih vs. bising" dan "augmentasi lama vs. realistis",
dan bukan hanya akurasi pada rekaman yang sangat bersih.
