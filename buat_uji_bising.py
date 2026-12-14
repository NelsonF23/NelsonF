"""Membuat salinan bising dari processed/ untuk menguji ketahanan model di kondisi nyata.

Rekaman asli sangat bersih, padahal TrolleyTalk dipakai di pasar, supermarket, dan dapur.
Skrip ini membuat beberapa kondisi uji dengan struktur folder yang sama seperti processed/,
jadi semua skrip yang punya opsi --audio bisa langsung dipakai:

  processed_bising/pasar_snr20/spk01/001.wav   keramaian ringan
  processed_bising/pasar_snr10/...             keramaian sedang
  processed_bising/pasar_snr5/...              keramaian berat
  processed_bising/dapur/...                   gema ruangan + dengung kulkas/kipas, SNR 15 dB

"Keramaian" = campuran 4-6 ucapan PEMBICARA LAIN dengan KALIMAT LAIN (supaya kata-kata yang
sama tidak ikut terdengar) + sedikit derau pink, lalu diberi gema ringan.
Semua acak memakai seed tetap per berkas, jadi hasilnya selalu sama di laptop mana pun.

Contoh:
  python buat_uji_bising.py
  python run_m1_zipformer.py --int8 --audio processed_bising/pasar_snr10 --out hasil/bising/m1_int8_pasar_snr10.csv
  python run_m0_whisper.py --prompt --audio processed_bising/pasar_snr10 --out hasil/bising/m0_tiny_prompt_pasar_snr10.csv
  python evaluasi.py hasil/bising/m1_int8_pasar_snr10.csv

Butuh: numpy, soundfile."""
import argparse, zlib
from pathlib import Path

import numpy as np
import soundfile as sf

from augment import add_noise, add_reverb, babble, colored_noise, mains_hum
from data import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--audio", default="processed")
ap.add_argument("--out", default="processed_bising")
ap.add_argument("--kondisi", nargs="*", default=["pasar_snr20", "pasar_snr10", "pasar_snr5", "dapur"])
a = ap.parse_args()

data = load_dataset(a.audio)
wav = {}
for d in data:
    y, sr = sf.read(d["path"], dtype="float32")
    assert sr == 16000, d["path"]
    wav[(d["spk"], d["id"])] = y if y.ndim == 1 else y.mean(axis=1)


def seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


def pasar(y, key, snr, g):
    pool = [v for k, v in wav.items() if k[0] != key[0] and k[1] != key[1]]
    keramaian = babble(pool, len(y), g, k=int(g.integers(4, 7)))
    latar = 0.85 * keramaian + 0.15 * colored_noise(len(y), g, "pink")
    out = add_noise(y, latar, snr, g)
    return add_reverb(out, g, rt60=g.uniform(0.2, 0.4))


def dapur(y, key, g):
    y = add_reverb(y, g, rt60=g.uniform(0.4, 0.7))
    latar = 0.6 * mains_hum(len(y), g) + 0.4 * colored_noise(len(y), g, "brown")
    return add_noise(y, latar, 15.0, g)


for kondisi in a.kondisi:
    for key, y in wav.items():
        g = np.random.default_rng(seed(kondisi, *key))
        if kondisi.startswith("pasar_snr"):
            out = pasar(y, key, float(kondisi.removeprefix("pasar_snr")), g)
        elif kondisi == "dapur":
            out = dapur(y, key, g)
        else:
            raise SystemExit(f"kondisi tidak dikenal: {kondisi}")
        p = Path(a.out) / kondisi / key[0] / f"{key[1]:03d}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, np.clip(out, -1, 1), 16000, subtype="PCM_16")
    print(f"{kondisi}: {len(wav)} rekaman -> {Path(a.out) / kondisi}")
