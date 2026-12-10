# A-Multi-Level-SHAP-Analysis

Repositori ini berisi notebook, script Python, dokumentasi metodologi, serta artefak hasil eksperimen untuk penelitian klasifikasi status stunting menggunakan dataset SSGI 2024. Fokus project adalah pengembangan dan evaluasi model klasifikasi, interpretasi prediksi menggunakan SHAP, analisis perbedaan kontribusi fitur antarprovinsi, dan pemeriksaan kepentingan fitur melalui grouped permutation importance.

Project ini merupakan **repositori penelitian/eksperimen**, bukan aplikasi prediksi yang sudah dideploy dan bukan alat diagnosis klinis.

## Daftar Isi

- [Gambaran Project](#gambaran-project)
- [Definisi Target](#definisi-target)
- [Alur dan Kelompok Eksperimen](#alur-dan-kelompok-eksperimen)
- [Ringkasan Model Utama](#ringkasan-model-utama)
- [Struktur Repositori](#struktur-repositori)
- [Dataset dan Artefak yang Dibutuhkan](#dataset-dan-artefak-yang-dibutuhkan)
- [Instalasi Dependensi](#instalasi-dependensi)
- [Cara Menjalankan](#cara-menjalankan)
- [Catatan Reproduksibilitas dan Batasan](#catatan-reproduksibilitas-dan-batasan)

## Gambaran Project

File utama yang tersedia:

| File | Fungsi |
|---|---|
| `Experiment_INASS_New_Scenario.ipynb` | Notebook utama yang memuat alur eksperimen dan beberapa skenario pengembangan/validasi model. |
| `SHAP_LightGBM_33_LeakageAware.py` | Script untuk merekonstruksi preprocessing berbasis data training, memuat model LightGBM tersimpan, memvalidasi konfigurasi, lalu menghasilkan analisis SHAP. |
| `reconstruct_baseline_and_grouped_permutation.py` | Script untuk merekonstruksi baseline independent test, memeriksa kesesuaiannya dengan metrik referensi, lalu menghitung single-feature dan grouped permutation importance. |
| `METHODOLOGY.md` | Uraian metodologi penelitian dan prosedur analisis. |
| `EXPERIMENT_LOG.md` | Indeks eksperimen dan ringkasan keterkaitan folder hasil dengan log masing-masing eksperimen. |
| `requirements.txt` | Daftar dependensi Python. |

## Definisi Target

Variabel target yang digunakan adalah `Status`. Pengkodean kelas pada workflow ini:

| Nilai asli `Status` | Kelas | Label biner |
|---|---|---:|
| `1` | Stunting | `1` (kelas positif) |
| `2` | Non-stunting | `0` (kelas negatif) |

Dengan demikian, metrik seperti precision, recall/sensitivity, F1-score, dan confusion matrix dihitung dengan stunting sebagai kelas positif.

## Alur dan Kelompok Eksperimen

Project menyimpan delapan kelompok eksperimen. EXP-07 dan EXP-08 merupakan skenario alternatif tanpa fitur `P1509`, bukan tahapan lanjutan yang menggantikan hasil eksperimen utama.

| ID | Fokus | Folder artefak |
|---|---|---|
| EXP-01 | Pengembangan model dan pemilihan model menggunakan leakage-aware preprocessing serta stratified 5-fold cross-validation | `EXP_LEAKAGE_AWARE_RESULTS/` |
| EXP-02 | Validasi model pada independent test set | `FINAL_MODEL_TEST_VALIDATION/` |
| EXP-03 | Interpretasi SHAP global, lokal, dan regional untuk model LightGBM 33 fitur | `EXP_SHAP_LIGHTGBM_33/` |
| EXP-04 | Analisis regional SHAP dengan pendekatan leakage-aware | `EXP4B_LeakageAware_Regional_SHAP/` |
| EXP-05 | Bootstrap confidence interval dan korelasi peringkat Spearman antarprovinsi | `EXP4C_Bootstrap_CI_RankCorrelation/` |
| EXP-06 | Rekonstruksi baseline dan grouped permutation importance | `Grouped_Permutation_Results/` |
| EXP-07 | Skenario tanpa `P1509`, dengan pemilihan threshold dari OOF predictions dan batas minimum recall | `EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509/` |
| EXP-08 | Skenario tanpa `P1509`, dengan threshold tetap `0.20` tanpa optimasi threshold | `EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509_Threshold_0.20/` |

Detail konfigurasi, daftar artefak, hasil, dan catatan setiap eksperimen tersedia pada `EXPERIMENT_LOG.md` di root dan file `EXPERIMENT_LOG.md` di folder eksperimen terkait.

### Perbedaan skenario EXP-07 dan EXP-08

Kedua skenario menggunakan 44 fitur terpilih dan memilih XGBoost. Perbedaannya terletak pada kebijakan threshold:

| Komponen | EXP-07 | EXP-08 |
|---|---:|---:|
| Fitur `P1509` | Dikeluarkan | Dikeluarkan |
| Jumlah fitur terpilih | 44 | 44 |
| Model terpilih | XGBoost | XGBoost |
| Kebijakan threshold | Dipilih dari OOF predictions | Tetap `0.20` |
| Threshold tersimpan | `0.16` | `0.20` |
| Minimum recall | `0.75` | Tidak diterapkan |
| Recall independent test | 0.766681 | 0.660895 |
| Accuracy independent test | 0.596475 | 0.673854 |
| PR-AUC independent test | 0.405448 | 0.405448 |

Angka di atas merupakan hasil yang tercatat pada artefak masing-masing skenario. Karena kebijakan threshold berbeda, perbandingan metrik klasifikasi pada threshold tersebut perlu dibaca sebagai analisis sensitivitas terhadap kebijakan threshold, bukan sebagai perbandingan yang hanya mengubah satu fitur.

## Ringkasan Model Utama

Konfigurasi pada `EXP_LEAKAGE_AWARE_RESULTS/Experiment_Configuration.json` mencatat model utama sebagai berikut:

| Parameter | Nilai |
|---|---|
| Model terpilih | LightGBM |
| Threshold | `0.20` |
| Jumlah fitur terpilih | 33 |
| Validasi silang | Stratified 5-Fold |
| Batas minimum recall | `0.75` |
| Random state | `42` |

Pada independent test set, hasil validasi yang tersimpan di `FINAL_MODEL_TEST_VALIDATION/Independent_Test_Validation_Metrics.csv` adalah:

| Metrik | Nilai |
|---|---:|
| Jumlah observasi test | 49.303 |
| Accuracy | 0.724723 |
| Precision | 0.390339 |
| Recall / Sensitivity | 0.770376 |
| Specificity | 0.713866 |
| Negative Predictive Value (NPV) | 0.928942 |
| F1-score | 0.518142 |
| ROC-AUC | 0.817613 |
| PR-AUC / Average Precision | 0.517680 |
| Brier score | 0.121069 |
| Threshold | `0.20` |

Confusion matrix:

| Aktual \ Prediksi | Non-stunting | Stunting |
|---|---:|---:|
| Non-stunting | 28.434 (TN) | 11.397 (FP) |
| Stunting | 2.175 (FN) | 7.297 (TP) |

Metrik tersebut adalah hasil untuk konfigurasi model utama EXP-01/EXP-02. Jangan mencampurkannya dengan hasil EXP-07 atau EXP-08 yang menggunakan skenario fitur dan kebijakan threshold berbeda.

## Interpretasi SHAP dan Analisis Regional

### EXP-03 — Global, Local, and Regional SHAP

Folder `EXP_SHAP_LIGHTGBM_33/` menyimpan keluaran interpretasi model, antara lain:

- `Global_SHAP_Importance.csv`, `Global_SHAP_Bar.png`, dan `Global_SHAP_Summary.png` untuk ringkasan kontribusi global;
- waterfall plot lokal untuk contoh TP, TN, FP, dan FN;
- nilai SHAP pada independent test set dalam format CSV dan NPY;
- ringkasan SHAP regional serta audit konfigurasi analisis;
- hasil pemeriksaan ulang metrik dan prediksi independent test.

Audit eksperimen mencatat model LightGBM dengan 33 fitur dan threshold `0.20`. Pada cakupan EXP-03, `P101` muncul dalam keluaran fitur SHAP dan juga digunakan untuk pengelompokan wilayah/provinsi.

Script `SHAP_LightGBM_33_LeakageAware.py` di root disediakan untuk menjalankan kembali analisis SHAP dengan model dan artefak EXP-01. Script ini **bukan** script pelatihan ulang model.

### EXP-04 — Leakage-Aware Regional SHAP

Folder `EXP4B_LeakageAware_Regional_SHAP/` berisi metadata run dan keluaran analisis SHAP regional, seperti nilai individual, ranking fitur, persentase importance, matriks mean absolute SHAP, stabilitas ranking, serta konsistensi Top-10.

Metadata mencatat 33 fitur model dan 36 provinsi. `P101` berperan sebagai kolom wilayah dan juga tercantum dalam keluaran ranking regional eksperimen ini.

### EXP-05 — Bootstrap Confidence Intervals and Rank Correlation

Folder `EXP4C_Bootstrap_CI_RankCorrelation/` berisi hasil bootstrap confidence interval, ringkasan peringkat fitur, korelasi Spearman berpasangan, matriks korelasi/peringkat, workbook hasil, dan visualisasi.

Metadata eksperimen mencatat 32 fitur SHAP, 36 provinsi, 1.000 iterasi bootstrap, dan tingkat confidence 95%. Pada EXP-05, `P101` hanya berfungsi sebagai identifier provinsi dan tidak termasuk ke dalam 32 fitur SHAP.

**Perhatian tentang cakupan fitur:** EXP-03/EXP-04 dan EXP-05 tidak memiliki cakupan fitur yang sepenuhnya sama. Secara khusus, EXP-05 mengecualikan `P101` dari fitur SHAP dan menggunakannya hanya sebagai identifier wilayah. Karena itu, ranking dari eksperimen-eksperimen tersebut tidak boleh dibandingkan seolah-olah dihitung dari set prediktor yang identik.

## EXP-06 — Baseline Reconstruction and Grouped Permutation Importance

Script `reconstruct_baseline_and_grouped_permutation.py` menjalankan dua bagian utama:

1. Merekonstruksi preprocessing dengan parameter yang dipelajari dari data training.
2. Menghitung ulang baseline independent test dan membandingkannya dengan metrik referensi. Permutation importance hanya dijalankan jika pemeriksaan baseline lolos.

Script menggunakan 30 pengulangan (`N_REPEATS=30`), random state `42`, Average Precision sebagai metrik utama, dan ROC-AUC sebagai metrik sekunder. Analisis mencakup fitur individual serta lima grup fitur yang didefinisikan di dalam script.

Folder `Grouped_Permutation_Results/` berisi tabel importance, hasil baseline rekonstruksi, prediksi test, catatan run, dan log eksperimen. Nilai importance dihitung sebagai:

```text
Importance = baseline score - score after permutation
```

Nilai positif berarti skor model menurun setelah fitur atau grup fitur diacak. Grup yang didefinisikan dapat saling tumpang tindih, sehingga nilai importance antargrup tidak bersifat aditif. Permutation importance menunjukkan ketergantungan model pada fitur dalam skema pengujian tersebut, bukan hubungan sebab-akibat.

## Struktur Repositori

Berikut struktur utama project berdasarkan arsip yang disertakan. Isi `.git/` tidak ditampilkan.

```text
A-Multi-Level-SHAP-Analysis/
├── README.md
├── METHODOLOGY.md
├── EXPERIMENT_LOG.md
├── LICENSE
├── requirements.txt
├── Experiment_INASS_New_Scenario.ipynb
├── SHAP_LightGBM_33_LeakageAware.py
├── reconstruct_baseline_and_grouped_permutation.py
├── EXP_LEAKAGE_AWARE_RESULTS/
│   ├── EXPERIMENT_LOG.md
│   ├── Experiment_Configuration.json
│   ├── Final_Selected_Features.json
│   ├── Final_Selected_Model.pkl
│   └── artefak CV, OOF, screening, dan independent test
├── FINAL_MODEL_TEST_VALIDATION/
│   ├── EXPERIMENT_LOG.md
│   ├── metrik dan prediksi validasi
│   └── confusion matrix, ROC, PR, dan calibration plot
├── EXP_SHAP_LIGHTGBM_33/
│   ├── EXPERIMENT_LOG.md
│   ├── hasil SHAP global dan lokal
│   └── hasil SHAP regional dan audit
├── EXP4B_LeakageAware_Regional_SHAP/
│   ├── EXPERIMENT_LOG.md
│   └── tabel, workbook, dan keluaran SHAP regional
├── EXP4C_Bootstrap_CI_RankCorrelation/
│   ├── EXPERIMENT_LOG.md
│   └── hasil bootstrap, ranking, korelasi, dan gambar
├── Grouped_Permutation_Results/
│   ├── Grouped_Permutation_EXPERIMENT_LOG.md
│   └── hasil baseline reconstruction dan permutation
├── EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509/
│   ├── EXPERIMENT_LOG.md
│   └── artefak skenario EXP-07
└── EXP_LEAKAGE_AWARE_RESULTS_WithOutP1509_Threshold_0.20/
    ├── EXPERIMENT_LOG.md
    └── artefak skenario EXP-08
```

## Dataset dan Artefak yang Dibutuhkan

**File dataset tidak disertakan dalam arsip project ini.** Notebook dan script merujuk pada file input berikut, sesuai bagian workflow yang dijalankan:

| File | Kegunaan |
|---|---|
| `Stunting_Raw_Dataset.csv` | Dataset sumber untuk tahap persiapan data pada notebook. |
| `Train_Reconstructed_80.csv` | Data training hasil rekonstruksi/pembagian data. |
| `Test_Reconstructed_20.csv` | Data independent test hasil rekonstruksi/pembagian data. |

Script SHAP juga memerlukan artefak dari eksperimen utama di folder `EXP_LEAKAGE_AWARE_RESULTS/`, yaitu:

- `Final_Selected_Model.pkl`
- `Final_Selected_Features.json`
- `Experiment_Configuration.json`

Script grouped permutation memerlukan file train/test serta tiga artefak model/configuration yang sesuai. File-file tersebut harus berasal dari eksperimen yang sama. Jangan memasangkan model dari satu skenario dengan feature list, konfigurasi, atau dataset dari skenario lain.

Dataset dan file turunan yang berisi data individu harus dikelola sesuai ketentuan akses data, privasi, dan etika penelitian yang berlaku.

## Instalasi Dependensi

Gunakan Python environment yang sesuai, lalu jalankan:

```bash
pip install -r requirements.txt
```

Dependensi pada `requirements.txt` mencakup NumPy, pandas, SciPy, scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, Matplotlib, joblib, dan openpyxl.

Untuk reproduksi yang lebih konsisten, catat versi Python dan versi package yang digunakan pada saat menjalankan eksperimen. File `requirements.txt` saat ini mencantumkan nama package tanpa mengunci nomor versinya.

## Cara Menjalankan

### 1. Menjalankan notebook

1. Buka `Experiment_INASS_New_Scenario.ipynb` di Google Colab atau Jupyter Notebook.
2. Sediakan dataset dan artefak yang dibutuhkan oleh bagian notebook yang akan dijalankan.
3. Periksa kembali path input dan output pada cell konfigurasi.
4. Jalankan cell sesuai urutan dan skenario eksperimen yang ingin direproduksi.
5. Pastikan output disimpan pada folder eksperimen yang sesuai agar tidak tertukar dengan hasil skenario lain.

Notebook memiliki tautan **Open in Colab** pada cell awal. Tautan tersebut mengarah ke notebook pada repository GitHub.

### 2. Menjalankan script SHAP

Letakkan file `Train_Reconstructed_80.csv` dan `Test_Reconstructed_20.csv` di direktori yang sama dengan `SHAP_LightGBM_33_LeakageAware.py`. Pastikan folder `EXP_LEAKAGE_AWARE_RESULTS/` beserta model, feature list, dan configuration file yang dibutuhkan juga tersedia di direktori tersebut.

Jalankan:

```bash
python SHAP_LightGBM_33_LeakageAware.py
```

Script menyimpan hasil ke folder `EXP_SHAP_LIGHTGBM_33/`. Script akan memeriksa ketersediaan file, target, fitur terpilih, variabel yang didefinisikan sebagai leakage, dan kesesuaian jumlah fitur model dengan hasil preprocessing.

### 3. Menjalankan script grouped permutation

Secara default, `reconstruct_baseline_and_grouped_permutation.py` menggunakan `/content` sebagai `BASE_DIR`. Path ini sesuai pola penggunaan di Google Colab. Jika dijalankan secara lokal, ubah `BASE_DIR` dan pastikan file train/test serta artefak model berada pada lokasi yang ditentukan script.

Jalankan:

```bash
python reconstruct_baseline_and_grouped_permutation.py
```

Script akan menyimpan hasil ke `Grouped_Permutation_Results/`. **Jangan menghapus validation gate**: apabila baseline hasil rekonstruksi tidak sesuai dengan metrik referensi, script menghentikan proses sebelum permutation importance dilakukan.

## Catatan Reproduksibilitas dan Batasan

- Gunakan model, feature list, configuration, data split, preprocessing, dan output yang berasal dari run eksperimen yang sama.
- Independent test set digunakan untuk evaluasi akhir, bukan untuk memilih fitur, memilih model, atau mengoptimalkan threshold.
- Parameter preprocessing harus dipelajari dari data training, bukan dari gabungan training dan test.
- Catat model, threshold, jumlah/daftar fitur, random state, dan data split untuk setiap skenario.
- EXP-07 dan EXP-08 adalah skenario alternatif tanpa `P1509`; jangan menyamakan hasilnya dengan konfigurasi model utama.
- Threshold yang berbeda dapat mengubah accuracy, precision, recall, F1, dan confusion matrix meskipun probabilitas model sama.
- Perbedaan cakupan fitur antara EXP-03/EXP-04 dan EXP-05 harus diperhatikan ketika membandingkan ranking regional.
- SHAP menjelaskan kontribusi fitur terhadap keluaran model; SHAP tidak membuktikan hubungan kausal.
- Permutation importance mengukur perubahan performa setelah pengacakan fitur pada model dan data yang diuji; hasilnya bukan efek kausal.
- Grup permutation dapat tumpang tindih dan pengacakan dapat menghasilkan kombinasi fitur yang tidak realistis.
- Simpangan baku antarulangan permutation merupakan variasi antarulangan, bukan confidence interval populasi.
- Arsip ini menyimpan hasil eksperimen, tetapi tidak menyertakan dataset mentah maupun reconstructed train/test CSV. Reproduksi penuh memerlukan akses ke data input dan artefak yang cocok.
