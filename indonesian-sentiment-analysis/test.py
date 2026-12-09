import csv

with open("data/raw/data_gabungan.csv", encoding="utf-8", newline="") as f:
    reader = csv.reader(f)
    for row in reader:
        if len(row) != 2:
            print("baris", reader.line_num, "->", len(row), "kolom:", row[:3])