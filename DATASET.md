# Kartu Dataset TrolleyTalk v1

Ringkasan isi, cara pembuatan, kualitas, dan keterbatasan dataset suara yang kami rekam sendiri.
Angka kualitas di bawah berasal dari `python cek_kualitas.py` (rincian per rekaman ada di `laporan_kualitas.csv`).

## 1. Isi

| | |
|---|---|
| Tugas | Perintah daftar belanja berbahasa Indonesia: intent (`tambah`, `centang`, `hapus`) + barang |
| Kosakata barang | 50 barang dapur (`LEXICON` di `nlu.py`), sebagian punya nama lain (cabe, telor, migor, ...) |
| Naskah | 80 kalimat (`script.csv`): 40 tambah, 30 centang, 10 hapus; 1–6 barang per kalimat |
| Pembicara | 5 (spk01–spk05), semua membaca 80 kalimat yang sama |
| Jumlah rekaman | 400 |
| Total durasi | 22,7 menit (3,4 detik per rekaman, rentang 1,5–7,7 detik) |
| Format | asli 48 kHz di `raw/`; dipakai 16 kHz mono WAV di `processed/` |
| Pembagian | 5 putaran (`splits.json`): uji = pembicara baru **dan** kalimat baru, 16 rekaman uji per putaran, 144 rekaman latih |

## 2. Cara pembuatan

1. Naskah ditulis manual di Google Sheet (`naskah_asli.csv`), lalu dirapikan dengan `prepare_script.py`.
2. Tiap anggota merekam sendiri 80 kalimat (`raw/spkXX/001.wav` … `080.wav`).
3. Berkas dengan format palsu dibetulkan (`perbaiki_format.py`), dicocokkan dengan naskah (`validasi.py`),
   lalu dikonversi ke 16 kHz mono (`konversi.py`).
4. Kualitas diperiksa otomatis dengan `cek_kualitas.py`.

## 3. Hasil pemeriksaan kualitas

| Pembicara | Rata-rata level (dBFS) | SNR (dB) | Jeda awal (s) | Tempo (suku kata/s) | Ditandai |
|---|---|---|---|---|---|
| spk01 | −20,6 | 37,9 | 0,44 | 5,1 | 2 |
| spk02 | −21,3 | 31,9 | 0,31 | 4,6 | 4 |
| spk03 | −19,5 | 40,2 | 0,86 | 5,1 | 0 |
| spk04 | **−29,6** | 42,3 | 0,90 | 4,8 | 55 |
| spk05 | −20,2 | 38,9 | **0,13** | 4,8 | 17 |

Temuan:

- **Tidak ada clipping**, dan semua rekaman sudah 16 kHz mono.
- **Rekaman sangat bersih** (SNR 32–42 dB). Bagus untuk melatih, tapi tidak mewakili pasar atau dapur.
  Karena itu ada `augment.py` (augmentasi realistis) dan `buat_uji_bising.py` (set uji bising).
- **spk04 sekitar 9 dB lebih pelan** dari pembicara lain (55 rekaman ditandai "terlalu pelan").
  Model yang menormalkan volume (M2) tidak terlalu terpengaruh, tapi fitur fbank M1/M3 ikut bergeser.
- **spk05 hampir tidak memberi jeda di awal** (17 rekaman mulai bicara < 50 ms setelah tombol rekam).
  Belum ada kata yang terpotong, tapi mepet sekali; model streaming lebih nyaman bila ada jeda.
- **5 rekaman berakhir mendadak** (kata terakhir mungkin terpotong): spk01/041, spk02/004, spk02/012,
  spk02/023, spk02/026. Perlu didengar ulang dan direkam ulang bila memang terpotong.
- 1 rekaman tempo tidak wajar (spk05/045, "Centang tomat."): mungkin ada jeda panjang atau kata diulang.

## 4. Keterbatasan

- **Kecil**: 22,7 menit dari 5 orang. Hasil uji pada 80 rekaman punya ketidakpastian lebar
  (selisih 1 kalimat = 1,25 poin persen akurasi kalimat).
- **Ucapan dibaca, bukan spontan.** Semua orang membaca naskah yang sama, dengan kata perintah yang terbatas.
- **Sebaran barang tidak rata**: 36 dari 50 barang hanya muncul di 3 kalimat; `susu` 9 kalimat.
- **`hapus` hanya 10 kalimat (12,5%)**, padahal paling sering salah di semua model (M1: 8/10, M0: 1/10).
- **Tidak ada kalimat berisi barang di luar daftar**, sehingga salah deteksi (false positive) belum teruji.
- **Ragam pembicara tidak tercatat** (jenis kelamin, usia, logat daerah, perangkat, tempat rekam).
  Isi `speakers.csv` supaya keterbatasan ini bisa dijelaskan di laporan.

## 5. Rencana v2

Lihat [`PANDUAN_REKAM.md`](PANDUAN_REKAM.md): naskah tambahan dari `buat_naskah_tambahan.py`
(142 kalimat, tiap barang minimal 9 kali bila digabung naskah lama, porsi hapus 30%, 8 kalimat
dengan barang di luar daftar), pembicara baru yang lebih beragam, dan sebagian rekaman di tempat bising.
