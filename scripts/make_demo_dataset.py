"""Generate the SYNTHETIC demonstration dataset used ONLY to test the code pipeline.

The sentences are produced from hand-written templates. They are NOT real user data and
metrics computed on them say nothing about real-world performance.

Usage:  python scripts/make_demo_dataset.py
Output: data/raw/demo_dataset_SYNTHETIC.csv
"""
import csv
import random
from pathlib import Path

ASPECTS = ["pelayanan", "produk", "pengiriman", "harga", "kualitas barang", "aplikasi", "makanan", "kamar hotel",
           "staf toko", "kemasan", "layanan pelanggan", "tempat parkir", "rasa kopi", "koneksi internet"]
POS_ADJ = ["bagus", "memuaskan", "mantap", "ramah", "cepat", "enak", "bersih", "rapi", "murah", "nyaman"]
NEG_ADJ = ["buruk", "mengecewakan", "jelek", "lambat", "kotor", "mahal", "berantakan", "tidak ramah", "payah", "rusak"]
INTENS = ["", "", "sekali", "banget", "bgt", "sangat"]
POS_TPL = [
    "{a} nya {p} {i}", "{a} {p} {i}, saya suka", "puas dengan {a}, {p} {i}", "{a} di sini {p} {i}",
    "senang sekali, {a} {p}", "{a} {p} {i} pokoknya rekomendasi", "mantul {a} nya {i}",
    "tidak menyesal, {a} {p} {i}", "{a} gak {n} {i}, justru {p}",
]
NEG_TPL = [
    "{a} nya {n} {i}", "{a} {n} {i}, saya kecewa", "kecewa dgn {a}, {n} {i}", "{a} di sini {n} {i}",
    "menyesal, {a} {n}", "{a} {n} {i} tidak akan beli lagi", "parah {a} nya {i}",
    "tidak puas dengan {a}, {n} {i}", "{a} gak {p} {i}, {n}", "{a} tidak {p} sama sekali",
]
NEU_TPL = [
    "{a} diterima hari {d}", "saya memesan {x} kemarin", "toko buka jam {h} pagi", "{a} sudah dicatat oleh petugas",
    "pesanan {x} sampai hari {d}", "{a} dibahas dalam rapat hari {d}", "ada {x} di dekat stasiun",
    "saya membeli {x} di toko itu hari {d}", "informasi tentang {a} tersedia di website", "{x} dikirim lewat kurir pada hari {d}",
]
DAYS = ["senin", "selasa", "rabu", "kamis", "jumat", "sabtu"]
ITEMS = ["paket", "kopi", "sepatu", "buku", "tas", "kabel", "obat", "baju"]
HOURS = ["sembilan", "delapan", "sepuluh", "tujuh"]


def build(n_per_class: int = 120, seed: int = 0):
    rng = random.Random(seed)
    rows = {"positive": set(), "negative": set(), "neutral": set()}
    attempts = 0
    while any(len(v) < n_per_class for v in rows.values()) and attempts < 100000:
        attempts += 1
        a = rng.choice(ASPECTS); p = rng.choice(POS_ADJ); n = rng.choice(NEG_ADJ); i = rng.choice(INTENS)
        d = rng.choice(DAYS); x = rng.choice(ITEMS); h = rng.choice(HOURS)
        fmt = dict(a=a, p=p, n=n, i=i, d=d, x=x, h=h)
        if len(rows["positive"]) < n_per_class:
            rows["positive"].add(" ".join(rng.choice(POS_TPL).format(**fmt).split()))
        if len(rows["negative"]) < n_per_class:
            rows["negative"].add(" ".join(rng.choice(NEG_TPL).format(**fmt).split()))
        if len(rows["neutral"]) < n_per_class:
            rows["neutral"].add(" ".join(rng.choice(NEU_TPL).format(**fmt).split()))
    return [(t, lab) for lab, ts in rows.items() for t in sorted(ts)]


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "raw" / "demo_dataset_SYNTHETIC.csv"
    data = build()
    random.Random(1).shuffle(data)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["text", "label"])
        w.writerows(data)
    print(f"wrote {len(data)} synthetic rows -> {out}")
