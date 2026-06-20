# Gold Price Forecasting (XAU/USD) using LSTM Baseline

Proyek ini merupakan implementasi model baseline **Long Short-Term Memory (LSTM)** menggunakan **TensorFlow/Keras** untuk memprediksi harga emas (XAU/USD) berdasarkan harga futures GC=F (timeframe H1). Proyek ini disusun sebagai bagian dari tugas akhir (TA) mahasiswa untuk membandingkan model baseline dengan optimasi metaheuristik di masa mendatang.

---

## 🚀 Fitur Utama
1. **Data Collection**: Mengunduh data historis 1-jam (H1) dari Yahoo Finance (`GC=F`) secara otomatis dengan validasi data.
2. **Feature Engineering**: Menghasilkan **17 fitur** yang terdiri dari:
   - **OHLCV**: Open, High, Low, Close, Volume (5 fitur)
   - **Indikator Teknikal**: EMA-21, EMA-55, RSI-14 (3 fitur)
   - **Fibonacci Proximity**: Jarak Close price ke 9 level Fibonacci Retracement (0.0, 0.236, 0.382, 0.5, 0.618, 0.764, 1.0, 1.618, 2.618) rolling window 120 jam (9 fitur).
3. **Sliding Window Multi-step**: Menggunakan window 24 jam ke belakang (`lookback=24`) untuk memprediksi 24 jam ke depan secara langsung (`horizon=24`).
4. **Keras Callbacks Training**: Dilengkapi dengan `EarlyStopping` (patience=10), `ModelCheckpoint` (menyimpan weights terbaik), dan `ReduceLROnPlateau` (mengurangi learning rate secara dinamis).
5. **Evaluasi Riil (USD)**: Perhitungan metrik evaluasi (MAE, RMSE, MAPE, R²) dilakukan pada harga asli USD setelah dilakukan *inverse scaling*.
6. **Visualisasi Komprehensif**: Menghasilkan kurva loss pelatihan, grafik tren prediksi vs aktual, sampel peramalan multi-step, dan tabel hasil evaluasi dalam format gambar.

---

## 📁 Struktur Repositori

```text
gold-forecasting/
├── config.py                 # Konfigurasi global & hyperparameter
├── data_collector.py         # Modul pengunduhan data Yahoo Finance (yfinance)
├── preprocessing.py          # Pembersihan data (forward fill), split train/test, scaling
├── feature_engineering.py    # Perhitungan EMA, RSI, dan Fibonacci proximity
├── dataset.py                # Pembuatan sequence sliding window (numpy arrays)
├── model.py                  # Definisi arsitektur LSTM Keras & deteksi hardware (CPU/GPU)
├── trainer.py                # Wrapper pelatihan model (model.fit) & callbacks
├── evaluator.py              # Perhitungan metrik MAE, RMSE, MAPE, R2
├── visualizer.py             # Pembuatan plot grafik & tabel visual
├── main.py                   # Pipeline orchestrator utama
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

Cukup jalankan file `main.py` untuk menguji seluruh pipeline secara otomatis dari ujung ke ujung:
```bash
python main.py
```

Pipeline akan melakukan langkah-langkah berikut:
1. Mengunduh data historis GC=F (dari 2024-06-25 s.d hari ini).
2. Melakukan imputation data hilang (forward fill).
3. Melakukan rekayasa 17 fitur secara dinamis.
4. Membagi dataset secara kronologis (80% Train, 20% Test).
5. Melakukan scaling data dengan `MinMaxScaler` (fit hanya pada data Train).
6. Melatih model LSTM Baseline hingga 100 epoch (dengan Early Stopping).
7. Melakukan prediksi pada data uji dan melakukan *inverse transform* kembali ke harga USD asli.
8. Mencetak tabel metrik evaluasi di terminal dan menyimpan semua grafik visual ke folder `outputs/`.

---

## 🔮 Rencana Pengembangan Selanjutnya (Tugas Akhir)
- [ ] **Variabel Makroekonomi**: Menambahkan fitur indeks dolar (DXY), Federal Funds Rate (FFR), dan Consumer Price Index (CPI).
- [ ] **Optimasi Hyperparameter**: Menerapkan algoritma metaheuristik **Particle Swarm Optimization (PSO)** dan **Differential Evolution (DE)** untuk melakukan pencarian otomatis struktur dan hyperparameter LSTM (units, dropout, learning rate) menggunakan factory function `build_lstm_from_params` di [model.py](file:///Users/ricoandrianfirmansyah/Documents/Project/personal/kuliah/gold-forecasting/model.py).
- [ ] **Simulasi Trading**: Menambahkan modul evaluasi performa finansial seperti *Win Rate*, profit/loss ratio, dengan aturan *Take Profit* (TP) dan *Stop Loss* (SL).
