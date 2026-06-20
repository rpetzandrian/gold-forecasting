# Gold Price Forecasting (XAU/USD) using LSTM & Metaheuristic Optimization

Proyek ini merupakan implementasi model **Long Short-Term Memory (LSTM)** menggunakan **TensorFlow/Keras** untuk memprediksi harga emas (XAU/USD) berdasarkan harga futures GC=F (timeframe H1). Proyek ini membandingkan model **Baseline LSTM** dengan model teroptimasi metaheuristik **Particle Swarm Optimization (LSTM-PSO)** dan **Differential Evolution (LSTM-DE)** untuk mencari hyperparameter terbaik.

---

## 🚀 Fitur Utama
1. **Data Collection**: Mengunduh data historis 1-jam (H1) dari Yahoo Finance (`GC=F`) secara otomatis dengan validasi data.
2. **Feature Engineering**: Menghasilkan **15 fitur** dinamis yang terdiri dari:
   - **OHLCV**: Open, High, Low, Close, Volume (5 fitur)
   - **Indikator Teknikal**: EMA-21, EMA-55, RSI-14 (3 fitur)
   - **Fibonacci Proximity**: Jarak Close price ke 7 level Fibonacci Retracement (0.0, 0.236, 0.382, 0.5, 0.618, 0.764, 1.0) dengan rolling window 120 jam (7 fitur).
3. **Sliding Window Multi-step**: Menggunakan window 24 jam ke belakang (`lookback=24`) untuk memprediksi 24 jam ke depan secara langsung (`horizon=24`).
4. **Optimasi Metaheuristik**: Penalaan otomatis hyperparameter (LSTM Units, Dropout, dan Learning Rate) menggunakan algoritma **PSO** dan **DE**.
5. **Keras Callbacks Training**: Dilengkapi dengan `EarlyStopping` (patience=10), `ModelCheckpoint` (menyimpan weights terbaik), dan `ReduceLROnPlateau` (mengurangi learning rate secara dinamis).
6. **Evaluasi Riil (USD)**: Perhitungan metrik evaluasi (MAE, RMSE, MAPE, R²) dilakukan pada harga asli USD setelah dilakukan *inverse scaling*.
7. **Visualisasi Komprehensif**: Menghasilkan kurva loss pelatihan, grafik tren prediksi vs aktual, sampel peramalan multi-step, histogram metrik komparasi, dan tabel hasil evaluasi dalam format gambar.
8. **Prediction Notebook**: Jupyter Notebook interaktif (`prediction.ipynb`) untuk memuat model terbaik dan melakukan simulasi forecasting harga emas ke depan secara real-time.

---

## 📁 Struktur Repositori

```text
gold-forecasting/
├── config.py                 # Konfigurasi global, batas optimasi, & path output
├── data_collector.py         # Modul pengunduhan data Yahoo Finance (yfinance)
├── preprocessing.py          # Pembersihan data (forward fill), split train/test, scaling
├── feature_engineering.py    # Perhitungan EMA, RSI, dan Fibonacci proximity
├── dataset.py                # Pembuatan sequence sliding window (numpy arrays)
├── model.py                  # Definisi arsitektur LSTM Keras & factory function
├── optimizers.py             # Implementasi algoritma optimasi PSO dan DE
├── trainer.py                # Wrapper pelatihan model (model.fit) & callbacks
├── evaluator.py              # Perhitungan metrik MAE, RMSE, MAPE, R2
├── visualizer.py             # Pembuatan plot grafik & tabel visual komparatif
├── main.py                   # Pipeline orchestrator utama (Baseline + PSO + DE)
├── prediction.ipynb          # Notebook interaktif untuk prediksi & forecasting
├── requirements.txt          # Daftar dependensi library python
├── .gitignore                # Daftar file/folder yang diabaikan oleh Git
├── data/                     # Folder penyimpan cache dataset mentah (CSV)
└── outputs/                  # Folder hasil training (model .keras, gambar plot, metrik CSV)
```

---

## 🛠️ Instalasi & Setup

1. **Clone repositori** atau buka folder project:
   ```bash
   cd gold-forecasting
   ```

2. **Buat dan aktifkan virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependensi**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🏃 Cara Menjalankan Pipeline

Cukup jalankan file `main.py` untuk menjalankan seluruh pipeline optimasi dan komparasi secara otomatis dari ujung ke ujung:
```bash
python main.py
```

Pipeline akan melakukan langkah-langkah berikut:
1. Mengunduh data historis GC=F (dari 2024-06-25 s.d hari ini).
2. Melakukan imputation data hilang (forward fill).
3. Melakukan rekayasa 15 fitur secara dinamis.
4. Membagi dataset secara kronologis (80% Train, 20% Test).
5. Melakukan scaling data dengan `MinMaxScaler` (fit hanya pada data Train).
6. Melatih model **LSTM Baseline** hingga 100 epoch.
7. Menjalankan optimasi hyperparameter menggunakan **Particle Swarm Optimization (PSO)** untuk menemukan unit, dropout, dan learning rate terbaik.
8. Menjalankan optimasi hyperparameter menggunakan **Differential Evolution (DE)**.
9. Melatih model final untuk **LSTM-PSO** dan **LSTM-DE** menggunakan hyperparameter optimal yang ditemukan.
10. Mengevaluasi performansi seluruh model pada data uji, menyimpan model `.keras`, mencetak perbandingan metrik, dan menghasilkan chart visual komparatif di folder `outputs/`.

---

## 📓 Notebook Prediksi & Forecasting

Untuk melakukan analisa prediksi interaktif dan forecasting harga emas real-time ke depan:
1. Pastikan virtual environment aktif dan Jupyter Notebook/JupyterLab terpasang (`pip install jupyter`).
2. Jalankan server Jupyter:
   ```bash
   jupyter notebook
   ```
3. Buka dan jalankan file `prediction.ipynb`. Notebook ini akan secara otomatis mendeteksi model-model terbaik di folder `outputs/` untuk membuat prediksi harga uji serta melakukan proyeksi harga emas 24 jam ke depan.

---

## 🔮 Rencana Pengembangan Selanjutnya (Tugas Akhir)
- [ ] **Variabel Makroekonomi**: Menambahkan fitur indeks dolar (DXY), Federal Funds Rate (FFR), dan Consumer Price Index (CPI).
- [ ] **Simulasi Trading**: Menambahkan modul evaluasi performa finansial seperti *Win Rate*, profit/loss ratio, dengan aturan *Take Profit* (TP) dan *Stop Loss* (SL).
