"""Membuat naskah rekaman putaran 2 yang menambal kelemahan naskah pertama (script.csv).

Masalah naskah pertama (80 kalimat):
  - 36 dari 50 barang hanya muncul 3 kali. Dengan pembagian 5 putaran, satu barang sering hanya
    ada di 1-2 kalimat latih, padahal 'susu' muncul 9 kali.
  - 'hapus' hanya 10 kalimat (12,5%) dan memang jenis perintah yang paling sering salah di semua model.
  - Kata perintahnya sedikit (beli/catat/tambahin, sudah/udah, hapus/batal). Ucapan sungguhan lebih
    beragam: "coret", "beliin", "keluarin dari list", "udah masuk troli", dan seterusnya.
  - Hampir tidak ada nama lain barang (cabe, telor, migor, indomie, kubis ...), padahal nlu.py
    sudah mendukungnya.
  - Tidak ada kalimat berisi barang di luar daftar, jadi tidak ada yang menguji salah deteksi.

Naskah baru:
  - setiap barang muncul minimal --min-per-barang kali (bawaan 6),
  - porsi jenis perintah tambah 40% / centang 30% / hapus 30%,
  - kata perintah, kata pengisi ("eh", "hmm", "oh iya"), jumlah ("dua kilo"), dan nama lain barang
    diacak dari daftar di bawah,
  - beberapa kalimat berisi barang di luar daftar (kolom items kosong untuk barang itu),
  - tidak ada kalimat yang sama persis dengan naskah pertama.

Keluaran:
  naskah_tambahan.csv               format sama dengan script.csv, id dilanjutkan dari 81
  lembar_rekam/spkXX.csv            urutan baca acak per pembicara (opsional, --pembicara)

Di akhir, tiap kalimat dicek dengan nlu.parse(). Kalimat yang gagal dipahami NLU dicetak:
itu bukan kesalahan naskah, tapi tanda kata perintah tersebut perlu ditambahkan ke nlu.py
(atau sengaja dibiarkan sebagai kasus uji yang sulit).

Jalankan: python buat_naskah_tambahan.py --n 120 --pembicara spk01 spk02 spk03 spk04 spk05 spk06"""
import argparse, csv, random
from collections import Counter
from pathlib import Path

from data import load_script
from nlu import LEXICON, normalize, parse

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=120, help="jumlah kalimat baru")
ap.add_argument("--min-per-barang", type=int, default=6)
ap.add_argument("--porsi", nargs=3, type=float, default=[0.4, 0.3, 0.3], metavar=("TAMBAH", "CENTANG", "HAPUS"))
ap.add_argument("--luar-daftar", type=int, default=8, help="kalimat yang menyebut barang di luar daftar")
ap.add_argument("--pembicara", nargs="*", default=[], help="buat lembar urutan baca per pembicara")
ap.add_argument("--frasa-baru", action="store_true",
                help="ikut pakai kata perintah yang belum dikenal nlu.py (coret, batalin, hapusin, keluarin ...)")
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--out", default="naskah_tambahan.csv")
a = ap.parse_args()
rng = random.Random(a.seed)

# ------------------------------------------------------------------------------------ bahan kalimat
# {X} = daftar barang. Dibuat seragam supaya tidak bergantung pada satu-dua kata kunci saja.
POLA = {
    "tambah": [
        "Beli {X}.", "Catat {X}.", "Tolong catat {X}.", "Tambahin {X}.", "Tambah {X} ke daftar.",
        "Masukin {X} ke list.", "Jangan lupa {X}.", "Aku perlu {X}.", "Kita butuh {X}.",
        "Beliin {X} ya.", "Catetin {X} dong.", "Mau beli {X}.", "Tolong tambahkan {X}.",
        "Stok {X} habis.", "Nanti beli {X} juga.", "Tulis {X} di daftar belanja.",
    ],
    "centang": [
        "{X} sudah diambil.", "{X} udah dapat.", "{X} masuk keranjang.", "Centang {X}.",
        "Ceklis {X}.", "Sudah ambil {X}.", "{X} udah di troli.", "{X} beres.", "Dapat {X}.",
        "{X} udah aku ambil.", "Oke, {X} sudah.", "{X} sudah masuk troli.", "Udah dapet {X}.",
    ],
    "hapus": [
        "Hapus {X}.", "Hapus {X} dari daftar.", "Batal beli {X}.", "Nggak jadi beli {X}.",
        "Gak usah beli {X}.", "Batalin {X}.", "Hapusin {X} ya.", "Coret {X} dari daftar.",
        "Keluarin {X} dari list.", "{X} nggak jadi deh.", "{X} gak usah.", "Ga jadi {X}.",
    ],
}
# Pola yang belum dipahami nlu.py hanya dipakai dengan --frasa-baru. Tanpa itu, rekaman putaran 2
# langsung bisa dinilai dengan pipeline yang ada. (Menambah kata ke INTENT_HAPUS di nlu.py juga
# mengubah kelas kata kunci M3 di m3_utils.py, jadi bobot M3 lama tidak bisa dipakai lagi.)
POLA_DITUNDA = {}
for _j, _ps in POLA.items():
    _ok = [p for p in _ps if parse(p.replace("{X}", "kopi"))["intent"] == _j]
    POLA_DITUNDA[_j] = [p for p in _ps if p not in _ok]
    if not a.frasa_baru:
        POLA[_j] = _ok
PENGISI = ["Eh, ", "Hmm, ", "Oh iya, ", "Nah, ", "Oke, ", "Bentar, ", "Terus, "]
JUMLAH = {  # jumlah yang masuk akal per barang (sisanya tanpa jumlah)
    "telur": ["sekilo", "sepuluh butir", "setengah kilo"], "beras": ["lima kilo", "dua karung"],
    "minyak goreng": ["dua liter", "satu botol"], "gula pasir": ["sekilo", "dua kilo"],
    "bayam": ["dua ikat", "satu ikat"], "kangkung": ["dua ikat"], "susu": ["tiga kotak", "dua liter"],
    "mie instan": ["lima bungkus", "satu dus"], "bawang merah": ["satu ons", "seperempat"],
    "bawang putih": ["satu ons"], "tomat": ["setengah kilo"], "pisang": ["satu sisir"],
    "air mineral": ["dua galon", "satu dus"], "tisu": ["dua pak"], "ayam": ["satu ekor", "sekilo"],
    "daging sapi": ["setengah kilo"], "kentang": ["sekilo"], "apel": ["enam buah"],
    "teh celup": ["satu kotak"], "kopi": ["satu bungkus"], "tepung terigu": ["sekilo"],
}
DI_LUAR_DAFTAR = ["sendok", "spons", "plastik sampah", "korek api", "panci", "baterai", "sapu", "lilin"]


def sebut(barang):
    """Kadang pakai nama lain dari nlu.LEXICON (cabe, telor, migor ...)."""
    alias = [x for x in LEXICON[barang] if len(x.split()) <= 3]
    return rng.choice(alias) if alias and rng.random() < 0.35 else barang


def gabung(frasa):
    if len(frasa) == 1:
        return frasa[0]
    sambung = rng.choice([" dan ", " sama "])
    return ", ".join(frasa[:-1]) + ("," if len(frasa) > 2 and sambung == " dan " else "") + sambung + frasa[-1]


def kalimat(jenis, barang, luar=None):
    frasa = []
    for b in barang:
        f = sebut(b)
        if jenis == "tambah" and b in JUMLAH and rng.random() < 0.3:
            f += " " + rng.choice(JUMLAH[b])
        frasa.append(f)
    if luar:
        frasa.insert(rng.randrange(len(frasa) + 1), luar)
    pola = rng.choice(POLA[jenis])
    t = pola.replace("{X}", gabung(frasa))
    t = t[0].upper() + t[1:]
    if rng.random() < 0.2:
        t = rng.choice(PENGISI) + t[0].lower() + t[1:]
    return t


# ------------------------------------------------------------------------------------ penyusunan
lama = load_script()
sudah_ada = {normalize(r["transcript"]) for r in lama.values()}
barang = sorted(LEXICON)
kuota = Counter({b: a.min_per_barang for b in barang})
jenis_list = (["tambah"] * round(a.n * a.porsi[0]) + ["centang"] * round(a.n * a.porsi[1]))
jenis_list += ["hapus"] * (a.n - len(jenis_list))
rng.shuffle(jenis_list)
idx_luar = set(rng.sample(range(a.n), min(a.luar_daftar, a.n)))

# panjang kalimat: kebanyakan 1-3 barang, sesekali 4-5 (seperti di naskah pertama)
baris = []
for i, jenis in enumerate(jenis_list):
    for _ in range(50):
        k = rng.choices([1, 2, 3, 4, 5], weights=[30, 35, 20, 10, 5])[0]
        # utamakan barang yang kuotanya masih paling banyak
        cand = sorted(barang, key=lambda b: (-kuota[b], rng.random()))[: max(k * 3, 8)]
        pilih = rng.sample(cand, k)
        luar = rng.choice(DI_LUAR_DAFTAR) if i in idx_luar else None
        t = kalimat(jenis, pilih, luar)
        if normalize(t) not in sudah_ada:
            break
    sudah_ada.add(normalize(t))
    for b in pilih:
        kuota[b] -= 1
    baris.append({"jenis": jenis, "transcript": t, "items": "|".join(pilih), "luar": luar or ""})

# tambal barang yang masih kurang dengan kalimat 1-2 barang
while any(v > 0 for v in kuota.values()):
    kurang = [b for b, v in kuota.items() if v > 0]
    pilih = rng.sample(kurang, min(len(kurang), rng.choice([1, 2])))
    jenis = rng.choices(["tambah", "centang", "hapus"], weights=a.porsi)[0]
    t = kalimat(jenis, pilih)
    if normalize(t) in sudah_ada:
        continue
    sudah_ada.add(normalize(t))
    for b in pilih:
        kuota[b] -= 1
    baris.append({"jenis": jenis, "transcript": t, "items": "|".join(pilih), "luar": ""})

mulai = max(lama) + 1
with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "jenis", "transcript", "items"])
    for i, r in enumerate(baris):
        r["id"] = mulai + i
        w.writerow([r["id"], r["jenis"], r["transcript"], r["items"]])

# ------------------------------------------------------------------------------------ laporan
hit = Counter(b for r in baris for b in r["items"].split("|"))
hit_lama = Counter(b for r in lama.values() for b in r["items"])
jn = Counter(r["jenis"] for r in baris)
print(f"{len(baris)} kalimat baru -> {a.out}  (id {mulai}-{mulai + len(baris) - 1})")
print("jenis:", dict(jn), "| dengan barang di luar daftar:", sum(1 for r in baris if r["luar"]))
print(f"kemunculan barang  naskah lama: min {min(hit_lama.values())}, maks {max(hit_lama.values())}"
      f"  | lama+baru: min {min(hit[b] + hit_lama[b] for b in barang)}, maks {max(hit[b] + hit_lama[b] for b in barang)}")
kata_baru = {w for r in baris for w in normalize(r["transcript"]).split()} - \
            {w for r in lama.values() for w in normalize(r["transcript"]).split()}
print(f"kata yang belum pernah ada di naskah lama: {len(kata_baru)}")
tunda = [p for ps in POLA_DITUNDA.values() for p in ps]
if tunda and not a.frasa_baru:
    print(f"pola belum dipahami nlu.py, tidak dipakai (aktifkan dengan --frasa-baru): {', '.join(tunda)}")

gagal = []
for r in baris:
    p = parse(r["transcript"])
    emas = sorted(x for x in r["items"].split("|") if x)
    if p["intent"] != r["jenis"] or sorted(p["items"]) != emas:
        gagal.append((r["id"], r["transcript"], r["jenis"], emas, p["intent"], sorted(p["items"])))
print(f"\nnlu.py salah memahami {len(gagal)} kalimat (kandidat perbaikan NLU / kasus uji sulit):")
for g in gagal:
    print(f"  {g[0]:4d} {g[1]}\n        benar: {g[2]} {g[3]} | nlu: {g[4]} {g[5]}")

if a.pembicara:
    Path("lembar_rekam").mkdir(exist_ok=True)
    for s in a.pembicara:
        urut = baris[:]
        random.Random(f"{a.seed}-{s}").shuffle(urut)     # urutan berbeda per orang: kelelahan tidak menumpuk di kalimat yang sama
        with open(f"lembar_rekam/{s}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["urutan", "nama_file", "id", "kalimat", "sudah"])
            for k, r in enumerate(urut, 1):
                w.writerow([k, f"{r['id']:03d}.wav", r["id"], r["transcript"], ""])
    print(f"\nlembar urutan baca: lembar_rekam/ ({', '.join(a.pembicara)})")
