# Indonesian Sentiment Analysis System

Klasifikasi sentimen teks bahasa Indonesia (`positive`, `neutral`, `negative`) dengan **Multinomial Naive Bayes** (`sklearn.naive_bayes.MultinomialNB`), termasuk normalisasi slang, preprocessing, evaluasi, penyimpanan model, aplikasi terminal interaktif, dan retraining terkontrol.

## 1. Ringkasan proyek

Dua lingkungan dengan tugas terpisah:

| Lingkungan | File | Tugas |
|---|---|---|
| **A. Training** (Google Colab) | `notebooks/Sentiment_Analysis_Training.ipynb` | memuat data, validasi, preprocessing, eksperimen Count vs TF-IDF, tuning, evaluasi, menyimpan artifact |
| **B. Inference** (terminal) | `main.py` | memuat artifact, menerima kalimat lewat `input()`, menampilkan prediksi dan probabilitas |

`main.py` **tidak pernah melatih model**. Preprocessing training dan inference berasal dari kode yang sama (`src/preprocessing.py`).

## 2. Tujuan

1. Membangun pipeline klasifikasi sentimen yang valid secara metodologi (tanpa data leakage, tuning hanya di validation set).
2. Memahami Multinomial Naive Bayes: prior, likelihood, smoothing, log-probabilitas (perhitungan manual ada di notebook bagian 4).
3. Menghasilkan model yang dapat dipakai ulang lewat artifact, dengan pemeriksaan integritas.

## 3. Arsitektur

```text
Colab: dataset.csv -> validasi -> pembersihan (tercatat) -> normalisasi slang -> preprocessing
       -> split 70/15/15 (stratified, seed tetap) -> fit vectorizer (HANYA train)
       -> tuning MultinomialNB di validation -> evaluasi test -> artifacts/
Terminal: python main.py -> muat artifacts sekali -> input -> normalisasi -> preprocessing
       -> vectorizer.transform -> MultinomialNB.predict/predict_proba -> tampilkan -> ulangi sampai 'exit'
```

## 4. Struktur direktori

```text
indonesian-sentiment-analysis/
├── main.py                       aplikasi interaktif (inference)
├── retrain.py                    retraining terkontrol (kandidat -> bandingkan -> promosi)
├── notebooks/Sentiment_Analysis_Training.ipynb
├── data/
│   ├── raw/sentiment_dataset.csv           SmSA (IndoNLU), 12.760 teks
│   ├── raw/demo_dataset_SYNTHETIC.csv      data SINTETIS, hanya untuk uji kode
│   ├── processed/
│   └── dictionaries/slang_dictionary.csv
├── artifacts/                    DIISI oleh notebook (model, vectorizer, konfigurasi, kamus)
├── src/
│   ├── normalization.py          normalisasi slang berbasis kamus
│   ├── preprocessing.py          satu pipeline untuk training dan inference
│   ├── validation.py             pemuatan, validasi, pembersihan tercatat
│   ├── training.py               split, vectorizer, tuning, metrik
│   ├── artifact_manager.py       simpan/muat/verifikasi artifact (SHA-256, experiment_id)
│   ├── inference.py              logika prediksi (tanpa I/O terminal)
│   └── retraining.py             kandidat, perbandingan, promosi
├── scripts/make_demo_dataset.py
├── reports/{metrics,figures,experiment_logs}/
├── tests/                        104 tes
├── requirements.txt
└── README.md
```

## 5. Persyaratan dataset

CSV dengan kolom `text` dan `label`; label yang sah: `positive`, `neutral`, `negative`.

```csv
text,label
Pelayanannya sangat bagus,positive
Produk ini sangat mengecewakan,negative
Paket sudah sampai kemarin,neutral
```

Validasi otomatis memeriksa: nilai kosong, teks kosong, label hilang/tidak sah, tipe data, duplikat (tidak peka huruf besar dan spasi), distribusi dan ketidakseimbangan kelas, teks terlalu pendek, dan label yang bertentangan untuk teks yang sama. **Tidak ada baris yang dibuang diam-diam**; semuanya tercatat dengan alasan.

## 6. Sumber dataset

Dataset bawaan: **SmSA** dari benchmark IndoNLU, train+valid+test digabung (12.760 teks) lalu dibagi ulang oleh notebook.

- Sumber: <https://github.com/IndoNLP/indonlu> (`dataset/smsa_doc-sentiment-prosa`), cermin: <https://huggingface.co/datasets/indonlp/indonlu>
- Lisensi: MIT (menurut kartu dataset Hugging Face; periksa ulang sebelum dipakai untuk publikasi).
- Metodologi: komentar dan ulasan dari berbagai platform daring, di-*crawl*, dianotasi beberapa ahli bahasa Indonesia.
- Sitasi: Purwarianti & Crisdayanti (2019), *Improving Bi-LSTM Performance for Indonesian Sentiment Analysis Using Paragraph Vector*, ICAICTA; Wilie dkk. (2020), *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding*, AACL-IJCNLP.
- Keterbatasan: kartu dataset tidak mendokumentasikan bias; teks tampak sudah huruf kecil dengan tanda baca terpisah (slang berhuruf kapital dan emoji hampir tidak ada); kelas `neutral` hanya sekitar 11%.

Untuk dataset lain, taruh CSV di `data/raw/`, ubah `DATA_PATH` dan `DATASET_META` di sel konfigurasi notebook (atur `IS_SYNTHETIC` bila perlu). `data/raw/demo_dataset_SYNTHETIC.csv` dibuat dari templat dan **bukan data riset**; metrik di atasnya tidak bermakna.

## 7. Instalasi

Notebook di Colab tidak memerlukan instalasi manual (sel kedua memasang PySastrawi). Untuk lokal:

```powershell
# Windows PowerShell, di dalam folder proyek
python --version                      # diuji di Python 3.13; 3.10+ seharusnya bekerja (belum diuji)
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # jika diblokir: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
```

macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`

## 8. Setup Google Colab

1. Ekstrak ZIP, unggah folder `indonesian-sentiment-analysis` ke **Google Drive > My Drive** (nama folder harus sama; jika berbeda, ubah `PROJECT_FOLDER_NAME` di sel pertama notebook).
2. Buka `notebooks/Sentiment_Analysis_Training.ipynb` di Drive dengan Google Colab.
3. Jalankan sel pertama dan izinkan akses Drive.

Folder berada di Drive agar `artifacts/` dan `reports/` tidak hilang saat sesi Colab berakhir.

## 9. Prosedur training

Di Colab: **Runtime > Run all** (sekitar 1 menit di dataset bawaan). Bila Anda mengubah file di `src/`, pilih **Runtime > Restart session** lalu jalankan dari sel pertama. Menjalankan satu sel hanya mengeksekusi sel itu; sel yang bergantung pada variabel dari sel sebelumnya akan error bila sel tersebut belum dijalankan, jadi jalankan berurutan dari atas.

Notebook menghasilkan `artifacts/`, `reports/figures/*.png`, `reports/metrics/*.csv|json`, dan log eksperimen.

## 10. Ekspor artifact

Di Colab, `artifacts/` sudah tersimpan di Drive. Untuk komputer lokal, sel 8.3 membuat `reports/artifacts_export.zip` (di Colab otomatis terunduh). Ekstrak sehingga strukturnya menjadi `indonesian-sentiment-analysis/artifacts/...` di komputer Anda:

```text
artifacts/models/naive_bayes/model.pkl
artifacts/vectorizers/naive_bayes/<count|tfidf>_vectorizer.pkl
artifacts/configurations/preprocessing.json
artifacts/configurations/model_metadata.json
artifacts/dictionaries/slang_dictionary.csv
```

> **Keamanan:** file `.pkl` dapat menjalankan kode saat dimuat. Muat hanya artifact buatan Anda sendiri. Checksum SHA-256 melindungi dari file rusak atau tertukar, bukan dari pembuat berniat jahat yang juga mengubah metadata.

Gunakan versi scikit-learn yang sama (atau sangat dekat) untuk training dan inference. Versi berbeda tetap dimuat tetapi memunculkan peringatan.

## 11. Menjalankan secara lokal

```powershell
cd path\ke\indonesian-sentiment-analysis
.\.venv\Scripts\Activate.ps1
python main.py
```

## 12. Inference interaktif

`python main.py` menampilkan banner, lalu menunggu kalimat. Prediksi baru dimulai setelah Enter. Ketik `exit` untuk keluar.

- Di Colab: `%run main.py` pada sel baru (kotak input muncul di bawah sel). Jangan memakai `!python main.py`, karena input interaktif tidak bekerja lewat `!`.
- Input kosong, spasi saja, terlalu panjang (>1000 karakter), CTRL+C, dan error tak terduga ditangani tanpa menutup program.
- **Kata di luar kosakata:** kata yang tidak dikenal model diabaikan dan dilaporkan. Bila *tidak ada* kata yang dikenal, hasilnya `UNDETERMINED`; angka yang tampil hanya prior kelas, bukan prediksi.
- Probabilitas adalah keluaran model, **bukan** tingkat keyakinan yang terkalibrasi.

## 13. Retraining

Retraining adalah proses terpisah, tidak pernah otomatis menimpa model aktif.

```powershell
python retrain.py train --data data\baru.csv --benchmark data\benchmark.csv   # membuat KANDIDAT
python retrain.py list                                                        # lihat kandidat dan perbandingannya
python retrain.py promote --candidate exp-XXXXXXXX                            # perlu mengetik PROMOTE
```

Untuk file TSV tanpa header: tambahkan `--sep tab --no-header --no-quoting`.

Alurnya: validasi, pembersihan, preprocessing, split, **vectorizer baru**, kandidat disimpan di `artifacts/candidates/<id>/`, dibandingkan dengan model aktif pada set evaluasi yang sama, lalu promosi hanya setelah persetujuan. Model lama diarsipkan di `artifacts/archive/` dan dipulihkan otomatis bila promosi gagal.

Gunakan `--benchmark` (data berlabel yang tidak dipakai melatih kandidat) agar perbandingan adil. Tanpa itu, perbandingan memakai test split kandidat sendiri, yang dapat berisi teks yang pernah dilihat model lama dan cenderung menguntungkannya; program menuliskan peringatan ini. Model hasil retraining **tidak otomatis lebih baik**: data baru bisa lebih berisik atau berbeda distribusi.

## 14. Metrik evaluasi

Accuracy, precision, recall, F1 (macro dan weighted), classification report, confusion matrix. Semua dihitung dari prediksi nyata pada test set; tidak ada angka yang ditulis manual. Model dipilih berdasarkan **macro-F1 di validation set** dan test set hanya dipakai untuk pelaporan. Macro-F1 dipakai karena kelas tidak seimbang: akurasi saja bisa tinggi hanya dengan menebak kelas terbesar.

## 15. Keterbatasan

- Bag-of-words mengabaikan urutan dan konteks; sarkasme dan negasi jauh dari kata yang dinegasikan tidak ditangani.
- Asumsi independensi bersyarat Naive Bayes tidak benar untuk bahasa; probabilitasnya cenderung terlalu yakin.
- Hasil berlaku untuk satu split dan satu seed pada satu domain. Ulangi dengan beberapa seed atau validasi silang untuk klaim yang lebih kuat.
- Kamus slang berisi sekitar 130 entri dan tidak lengkap; kata slang di luar kamus diperlakukan sebagai kata baru.
- Kelas `neutral` kecil dan sulit. Dalam uji manual, kalimat netral bergaya faktual seperti "paket sudah sampai kemarin" diklasifikasikan `negative`; definisi `neutral` di data bisa berbeda dari yang Anda bayangkan, jadi model mungkin lemah pada gaya kalimat netral yang tidak banyak ada di data latih.
- LSTM, BiLSTM, dan IndoBERT **belum** diimplementasikan (opsional di spesifikasi); notebook hanya membandingkan SVM linear dan Random Forest.

## 16. Troubleshooting

| Gejala | Penyebab dan solusi |
|---|---|
| `FileNotFoundError: Folder proyek tidak ditemukan` (notebook) | Folder belum ada di `MyDrive` atau namanya berbeda. Ubah `PROJECT_FOLDER_NAME`. |
| `Cannot start: Required artifact file(s) missing` | Notebook belum dijalankan, atau `artifacts/` belum disalin. Jalankan notebook sampai bagian 8. |
| `does not match the checksum` | File artifact rusak/terpotong/berasal dari training berbeda. Salin ulang seluruh folder `artifacts/`. |
| `InconsistentVersionWarning` | Versi scikit-learn berbeda dari saat training. Samakan versi atau latih ulang. |
| `ModuleNotFoundError: src` | Jalankan dari folder proyek (di Colab: sel pertama notebook sudah mengatur path). |
| `ModuleNotFoundError: Sastrawi` | `pip install PySastrawi` (hanya perlu bila `stemming=True`). |
| Perubahan di `src/` tidak berpengaruh di Colab | Restart session, lalu jalankan ulang dari sel pertama. |
| `Cannot parse ... dataset` | Periksa pemisah, kutipan, dan encoding UTF-8; untuk TSV pakai `sep="\t"` dan `quoting=csv.QUOTE_NONE`. |
| `UnicodeEncodeError` di PowerShell | `main.py` sudah mengganti karakter yang tak bisa ditampilkan; atau jalankan `chcp 65001`. |

### Menjalankan tes

```powershell
python -m pytest tests -q
```

Tes memakai data sintetis kecil untuk memverifikasi **kode pipeline**, bukan kualitas model.
