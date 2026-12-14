"""Augmentasi audio untuk pelatihan dan untuk membuat set uji bising.

Fungsi lama (`add_noise`, `speed_perturb`) tidak berubah, jadi hasil yang sudah ada tetap bisa diulang.

Tambahan untuk kondisi pemakaian sebenarnya (dapur dan pasar/supermarket), karena rekaman asli
sangat bersih (SNR rata-rata ~38 dB, direkam dekat mikrofon di ruangan tenang):

  babble()          suara orang lain mengobrol, dibuat dari rekaman pembicara lain
  colored_noise()   derau putih / pink / brown (kipas, AC, kulkas, lalu lintas)
  mains_hum()       dengung listrik 50 Hz beserta harmoniknya
  add_reverb()      gema ruangan dari respons impuls sintetis (RT60 0,15-0,8 detik)
  random_gain()     jarak ke mikrofon berbeda-beda (spk04 ~9 dB lebih pelan dari yang lain)
  mic_bandlimit()   mikrofon HP murah / jalur telepon (pita frekuensi sempit)
  pad_silence()     jeda hening di awal/akhir (spk05 sering langsung bicara tanpa jeda)

`AugmentasiRealistis` merangkai semuanya secara acak. Rangkaian ini hanya boleh memakai rekaman
data LATIH sebagai bahan babble agar suara pembicara uji tidak bocor ke pelatihan.

Semua fungsi menerima `rng` berupa `random.Random` (seperti di latih_m1.py/latih_m2.py) atau
`numpy.random.Generator`."""
import random as _random

import numpy as np

SR = 16000


# ---------------------------------------------------------------------------------- fungsi lama
def add_noise(clean, noise, snr_db, rng=None):
    """Tambah noise pada SNR tertentu. noise: array 1D (mis. dari MUSAN/DEMAND/ESC-50)."""
    rng = _np_rng(rng)
    if len(noise) < len(clean):
        noise = np.tile(noise, int(np.ceil(len(clean) / len(noise))))
    start = rng.integers(0, len(noise) - len(clean) + 1)
    noise = noise[start:start + len(clean)]
    p_c, p_n = (clean ** 2).mean(), (noise ** 2).mean() + 1e-12
    scale = np.sqrt(p_c / (p_n * 10 ** (snr_db / 10)))
    out = clean + scale * noise
    peak = np.abs(out).max()
    return out / peak * 0.99 if peak > 0.99 else out   # cegah clipping


def speed_perturb(y, factor):
    """Ubah kecepatan (dan pitch) dengan resampling linear. factor 0.9-1.1."""
    idx = np.arange(0, len(y), factor)
    return np.interp(idx, np.arange(len(y)), y)


# ---------------------------------------------------------------------------------- pembantu
def _np_rng(rng):
    """random.Random / Generator / None -> numpy Generator."""
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng.randrange(2 ** 32))


def _fft_filter(x, gain_fn, sr=SR):
    """Filter sederhana di domain frekuensi; gain_fn(freqs) -> gain."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return np.fft.irfft(X * gain_fn(f), n=len(x)).astype(np.float32)


# ---------------------------------------------------------------------------------- sumber derau
def colored_noise(n, rng=None, kind="pink"):
    """Derau berwarna. white = datar, pink = 1/f (kipas, hujan), brown = 1/f^2 (dengung AC/kulkas)."""
    g = _np_rng(rng)
    w = g.standard_normal(n).astype(np.float32)
    if kind == "white":
        return w
    p = {"pink": 0.5, "brown": 1.0}[kind]
    out = _fft_filter(w, lambda f: 1.0 / np.maximum(f, 20.0) ** p)
    return out / (out.std() + 1e-9)


def mains_hum(n, rng=None, sr=SR, base=50.0):
    """Dengung listrik PLN 50 Hz dengan beberapa harmonik dan sedikit derau."""
    g = _np_rng(rng)
    t = np.arange(n) / sr
    y = sum(g.uniform(0.2, 1.0) / k * np.sin(2 * np.pi * base * k * t + g.uniform(0, 2 * np.pi))
            for k in range(1, 6))
    y = y + 0.05 * g.standard_normal(n)
    return (y / (np.std(y) + 1e-9)).astype(np.float32)


def babble(pool, n, rng=None, k=None):
    """Campuran beberapa ucapan lain (suara keramaian). pool: daftar array 16 kHz."""
    g = _np_rng(rng)
    k = k or int(g.integers(3, 7))
    out = np.zeros(n, np.float32)
    for _ in range(k):
        s = pool[int(g.integers(len(pool)))]
        s = np.tile(s, int(np.ceil(n / len(s))) + 1)
        st = int(g.integers(0, len(s) - n + 1))
        seg = s[st:st + n]
        out += seg / (seg.std() + 1e-9) * g.uniform(0.5, 1.0)
    return out / (out.std() + 1e-9)


# ---------------------------------------------------------------------------------- efek kanal
def synth_rir(rng=None, sr=SR, rt60=None):
    """Respons impuls ruangan sintetis: jalur langsung + pantulan awal + ekor peluruhan eksponensial."""
    g = _np_rng(rng)
    rt60 = rt60 if rt60 is not None else g.uniform(0.15, 0.8)
    n = int(sr * rt60 * 1.2)
    t = np.arange(n) / sr
    tail = g.standard_normal(n) * np.exp(-6.9 * t / rt60)            # -60 dB tepat di rt60
    tail[: int(0.003 * sr)] = 0                                      # ekor mulai setelah ~3 ms
    tail = _fft_filter(tail.astype(np.float32), lambda f: 1 / (1 + (f / 4000) ** 2))  # dinding meredam frekuensi tinggi
    rir = tail * g.uniform(0.2, 0.6)
    rir[0] = 1.0                                                     # jalur langsung
    for _ in range(int(g.integers(2, 6))):                           # pantulan awal 2-25 ms
        rir[int(g.uniform(0.002, 0.025) * sr)] += g.uniform(0.2, 0.6)
    return (rir / np.sqrt((rir ** 2).sum())).astype(np.float32)


def add_reverb(y, rng=None, sr=SR, rt60=None):
    rir = synth_rir(rng, sr, rt60)
    n = len(y) + len(rir) - 1
    nfft = 1 << (n - 1).bit_length()
    out = np.fft.irfft(np.fft.rfft(y, nfft) * np.fft.rfft(rir, nfft), nfft)[: len(y)]
    return (out * (np.abs(y).max() / (np.abs(out).max() + 1e-9))).astype(np.float32)


def random_gain(y, rng=None, lo_db=-12.0, hi_db=4.0):
    g = _np_rng(rng)
    out = y * 10 ** (g.uniform(lo_db, hi_db) / 20)
    peak = np.abs(out).max()
    return (out / peak * 0.99 if peak > 0.99 else out).astype(np.float32)


def mic_bandlimit(y, rng=None, sr=SR):
    """Pita frekuensi mikrofon murah: potong bawah 150-400 Hz dan atas 3,4-7 kHz."""
    g = _np_rng(rng)
    lo, hi = g.uniform(150, 400), g.uniform(3400, 7000)
    return _fft_filter(y, lambda f: 1 / np.sqrt(1 + (lo / np.maximum(f, 1)) ** 8)
                       / np.sqrt(1 + (f / hi) ** 8), sr)


def pad_silence(y, rng=None, sr=SR, max_s=0.5):
    """Tambah jeda hening berderau sangat pelan di awal dan akhir."""
    g = _np_rng(rng)
    a, b = (int(g.uniform(0, max_s) * sr) for _ in range(2))
    lantai = 10 ** (-65 / 20)
    return np.concatenate([g.standard_normal(a) * lantai, y, g.standard_normal(b) * lantai]).astype(np.float32)


# ---------------------------------------------------------------------------------- rangkaian
class AugmentasiRealistis:
    """Rangkaian augmentasi acak untuk pelatihan.

        aug = AugmentasiRealistis(pool=[wav[k] for k in data_latih])
        y_aug = aug(y, rng)

    Peluang tiap langkah bisa diatur; SNR derau 0-30 dB (jauh lebih berat dari 15-35 dB
    derau putih yang dipakai sebelumnya, karena pasar dan dapur memang bising)."""

    def __init__(self, pool=None, sr=SR, p_speed=0.5, p_reverb=0.4, p_noise=0.7, p_band=0.25,
                 p_gain=0.5, p_pad=0.3, snr=(0.0, 30.0)):
        self.pool, self.sr = pool or [], sr
        self.p = dict(speed=p_speed, reverb=p_reverb, noise=p_noise, band=p_band, gain=p_gain, pad=p_pad)
        self.snr = snr

    def noise(self, n, g):
        jenis = ["babble", "pink", "brown", "white", "hum"] if self.pool else ["pink", "brown", "white", "hum"]
        bobot = [0.4, 0.2, 0.15, 0.1, 0.15] if self.pool else [0.35, 0.3, 0.15, 0.2]
        j = g.choice(jenis, p=bobot)
        if j == "babble":
            return babble(self.pool, n, g)
        if j == "hum":
            return mains_hum(n, g, self.sr)
        return colored_noise(n, g, j)

    def __call__(self, y, rng=None):
        g = _np_rng(rng)
        y = np.asarray(y, np.float32)
        if g.random() < self.p["speed"]:
            y = speed_perturb(y, g.uniform(0.9, 1.1)).astype(np.float32)
        if g.random() < self.p["pad"]:
            y = pad_silence(y, g, self.sr)
        if g.random() < self.p["reverb"]:
            y = add_reverb(y, g, self.sr)
        if g.random() < self.p["noise"]:
            y = add_noise(y, self.noise(len(y), g), g.uniform(*self.snr), g)
            if g.random() < 0.3:                                    # kadang dua sumber sekaligus
                y = add_noise(y, self.noise(len(y), g), g.uniform(10, 30), g)
        if g.random() < self.p["band"]:
            y = mic_bandlimit(y, g, self.sr)
        if g.random() < self.p["gain"]:
            y = random_gain(y, g)
        return np.asarray(y, np.float32)


if __name__ == "__main__":                                          # uji cepat: python augment.py
    r = _random.Random(0)
    t = np.arange(SR * 2) / SR
    x = (0.3 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 3 * t) > 0)).astype(np.float32)
    aug = AugmentasiRealistis(pool=[x * 0.5, x[::-1].copy()])
    for i in range(20):
        y = aug(x, r)
        assert y.dtype == np.float32 and np.isfinite(y).all() and np.abs(y).max() <= 1.0, i
    print("augment.py OK")
