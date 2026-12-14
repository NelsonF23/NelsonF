"""Pemeriksaan kualitas dataset secara otomatis (QC), untuk semua rekaman di processed/.

Yang diukur per rekaman:
  - level suara (RMS dBFS) dan puncak (peak)            -> rekaman terlalu pelan / clipping
  - perkiraan SNR (energi ucapan vs. lantai derau)       -> rekaman bising
  - jeda hening di awal dan akhir                         -> ucapan terpotong / terlalu mepet
  - akhir mendadak (frame terakhir masih keras)           -> kata terakhir mungkin terpotong
  - kecepatan bicara (suku kata per detik ucapan)         -> salah baca, kata terulang, atau
                                                             kalimat tidak lengkap (outlier per pembicara)

Keluaran:
  laporan_kualitas.csv   satu baris per rekaman + kolom `masalah`
  ringkasan di terminal  per pembicara + daftar rekaman yang perlu didengar ulang

Jalankan: python cek_kualitas.py [--audio processed]
Butuh: numpy, soundfile."""
import argparse, csv, os, re
from collections import defaultdict

import numpy as np
import soundfile as sf

from data import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--audio", default="processed")
ap.add_argument("--out", default="laporan_kualitas.csv")
a = ap.parse_args()

FRAME, HOP = 0.025, 0.010


def suku_kata(teks):
    """Perkiraan jumlah suku kata bahasa Indonesia = jumlah kelompok vokal.
    Kata tanpa vokal seperti "hmm" diucapkan panjang, jadi dihitung 2."""
    kata = re.findall(r"[a-z]+", teks.lower())
    return sum(len(re.findall(r"[aiueo]+", k)) or 2 for k in kata) or 1


def ukur(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    fr, hop = int(FRAME * sr), int(HOP * sr)
    n = 1 + max(0, (len(y) - fr) // hop)
    rms = np.array([np.sqrt(np.mean(y[i * hop:i * hop + fr] ** 2) + 1e-12) for i in range(n)])
    db = 20 * np.log10(rms + 1e-9)
    lantai, puncak_ucap = np.percentile(db, 10), np.percentile(db, 95)
    aktif = np.where(db > lantai + 0.5 * (puncak_ucap - lantai))[0]
    if len(aktif) == 0:
        return dict(sr=sr, durasi=len(y) / sr, kosong=True)
    awal, akhir = aktif[0] * HOP, (n - 1 - aktif[-1]) * HOP
    ucap = (aktif[-1] - aktif[0] + 1) * HOP
    return dict(
        sr=sr, durasi=len(y) / sr, kosong=False,
        rms_db=20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9),
        peak=float(np.abs(y).max()),
        clip_pct=float(np.mean(np.abs(y) >= 0.99) * 100),
        snr_db=float(puncak_ucap - lantai),
        hening_awal=awal, hening_akhir=akhir, durasi_ucap=ucap,
        akhir_mendadak=bool(db[-1] > puncak_ucap - 20),
    )


rows = []
for d in load_dataset(a.audio):
    m = ukur(d["path"])
    m.update(spk=d["spk"], id=d["id"], jenis=d["jenis"], transcript=d["transcript"],
             path=os.path.relpath(d["path"]))
    if not m["kosong"]:
        m["suku_kata_per_detik"] = suku_kata(d["transcript"]) / max(m["durasi_ucap"], 0.1)
    rows.append(m)

# kecepatan bicara dibandingkan dengan pembicara itu sendiri (orang memang beda tempo)
per_spk = defaultdict(list)
for r in rows:
    if not r["kosong"]:
        per_spk[r["spk"]].append(r["suku_kata_per_detik"])
stat = {s: (np.median(v), np.median(np.abs(np.array(v) - np.median(v))) * 1.4826 + 1e-6)
        for s, v in per_spk.items()}
rms_global = np.median([r["rms_db"] for r in rows if not r["kosong"]])

for r in rows:
    m = []
    if r["kosong"]:
        m.append("tidak ada suara")
    else:
        if r["sr"] != 16000: m.append(f"sample rate {r['sr']}")
        if r["clip_pct"] > 0.05: m.append(f"clipping {r['clip_pct']:.2f}%")
        if r["rms_db"] < rms_global - 8: m.append(f"terlalu pelan ({r['rms_db']:.0f} dBFS)")
        if r["snr_db"] < 20: m.append(f"bising (SNR {r['snr_db']:.0f} dB)")
        if r["hening_awal"] < 0.05: m.append("ucapan mepet di awal")
        if r["akhir_mendadak"] or r["hening_akhir"] < 0.05: m.append("akhir mendadak/terpotong")
        med, mad = stat[r["spk"]]
        z = (r["suku_kata_per_detik"] - med) / mad
        r["z_tempo"] = z
        if z > 3: m.append("terlalu cepat untuk naskahnya (kata terlewat?)")
        if z < -3: m.append("terlalu lambat untuk naskahnya (kata terulang/jeda panjang?)")
    r["masalah"] = "; ".join(m)

kolom = ["spk", "id", "jenis", "transcript", "sr", "durasi", "rms_db", "peak", "clip_pct", "snr_db",
         "hening_awal", "hening_akhir", "suku_kata_per_detik", "z_tempo", "masalah", "path"]
with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=kolom, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

print(f"{len(rows)} rekaman diperiksa -> {a.out}\n")
print(f"{'pembicara':10} {'n':>3} {'RMS dBFS':>9} {'SNR dB':>7} {'hening awal':>12} {'tempo':>6} {'bermasalah':>11}")
for s in sorted(per_spk):
    rs = [r for r in rows if r["spk"] == s and not r["kosong"]]
    print(f"{s:10} {len(rs):3d} {np.mean([r['rms_db'] for r in rs]):9.1f} "
          f"{np.mean([r['snr_db'] for r in rs]):7.1f} {np.mean([r['hening_awal'] for r in rs]):11.2f}s "
          f"{np.mean([r['suku_kata_per_detik'] for r in rs]):6.1f} {sum(1 for r in rs if r['masalah']):11d}")

jenis = defaultdict(int)
for r in rows:
    for x in filter(None, r["masalah"].split("; ")):
        jenis[re.sub(r"\s*\(.*\)", "", x)] += 1
print("\nJenis masalah:")
for k, v in sorted(jenis.items(), key=lambda x: -x[1]):
    print(f"  {v:4d}  {k}")

serius = [r for r in rows if any(k in r["masalah"] for k in
                                 ("terpotong", "terlewat", "terulang", "clipping", "tidak ada", "bising"))]
print(f"\nPerlu didengar ulang ({len(serius)}):")
for r in serius:
    print(f"  {r['path']:28} {r['masalah']}  | {r['transcript']}")
