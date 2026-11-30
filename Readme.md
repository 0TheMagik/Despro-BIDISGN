# BISINDO T-Glass

Sistem penerjemah BISINDO dengan alur:

```text
ESP32-CAM → HP Android → Cloud Model → T-Glass
```

ESP32-CAM menangkap gambar tangan. HP menjalankan Hand Landmarker secara lokal,
mengirim data landmark ke Cloud Model, menyusun hasil prediksi menjadi teks, lalu
mengirim teks ke T-Glass untuk ditampilkan.

---

## 1. Alur kerja sistem

```text
ESP32-CAM
  └─ mengambil gambar
  └─ menyediakan stream MJPEG melalui Wi-Fi
        ↓
HP Android
  └─ membaca stream ESP32-CAM
  └─ menjalankan MediaPipe Hand Landmarker
  └─ menghasilkan 126 keypoint per frame
  └─ mengumpulkan sequence 90 frame
  └─ mengirim sequence ke Cloud Model
        ↓
Cloud Model
  └─ menjalankan model CNN-LSTM BISINDO
  └─ mengembalikan label dan confidence
        ↓
HP Android
  └─ menunggu prediksi stabil
  └─ menggabungkan huruf/kata menjadi teks
  └─ mengirim POST /text ke T-Glass
        ↓
T-Glass V2
  └─ menerima JSON {"text":"..."}
  └─ berpindah ke mode ISYARAT
  └─ menampilkan teks di layar
```

### Pembagian tugas perangkat

| Perangkat | Tugas |
|---|---|
| ESP32-CAM | Mengambil gambar dan menyediakan stream video |
| HP Android | Hand Landmarker, pengumpulan sequence, decoder teks, pengiriman data |
| Cloud Model | Inferensi CNN-LSTM dan pengembalian label BISINDO |
| T-Glass | Menerima dan menampilkan teks |

ESP32-CAM tidak menjalankan AI. Cloud tidak menerima gambar kamera pada alur
ini; Cloud menerima sequence keypoint dari HP.

Setelah aplikasi Android terpasang, **laptop tidak diperlukan saat operasi
deteksi isyarat**. Laptop hanya diperlukan untuk upload firmware, membuat APK,
atau debugging.

---

## 2. Struktur folder penting

```text
Camera/CameraWebServer/              Firmware ESP32-CAM
firmware/TGlass_BISINDO_test2/       Firmware T-Glass V2
android_app/                          Source aplikasi Android
Deployment/hand_landmarker.task       Asset Hand Landmarker untuk HP
Deployment/model/                     Service/model Cloud BISINDO
Deployment/glass_bridge.py            Bridge speech-to-text lama
```

---

## 3. Persiapan jaringan

ESP32-CAM, HP, dan T-Glass harus berada pada jaringan lokal yang sama dan dapat
saling mengakses.

```text
ESP32-CAM ─┐
           ├─ Wi-Fi lokal ─ HP ─ Internet ─ Cloud Model
T-Glass ───┘
```

HP harus dapat mengakses:

1. ESP32-CAM melalui Wi-Fi lokal;
2. T-Glass melalui Wi-Fi lokal;
3. Cloud Model melalui internet.

Hindari Wi-Fi/hotspot yang mengaktifkan **AP isolation/client isolation** karena
fitur itu dapat memblokir komunikasi antarperangkat.

---

## 4. Upload firmware ESP32-CAM

Folder firmware:

```text
Camera/CameraWebServer/
```

Langkah:

1. Buka `Camera/CameraWebServer/CameraWebServer.ino` di Arduino IDE.
2. Buka `board_config.h` dan pastikan model kamera sesuai board. Default-nya:
   `CAMERA_MODEL_AI_THINKER`.
3. Ubah SSID dan password Wi-Fi di `CameraWebServer.ino`.
4. Pilih board dan port ESP32-CAM yang sesuai.
5. Upload firmware.
6. Buka Serial Monitor pada baud rate `115200`.

Jika berhasil, Serial Monitor menampilkan IP, misalnya:

```text
Camera Ready! Use 'http://192.168.0.10' to connect
```

Catat IP tersebut. URL stream untuk aplikasi Android adalah:

```text
http://192.168.0.10:81/stream
```

Ganti IP dengan IP aktual dari Serial Monitor.

### Tes ESP32-CAM

Dari browser HP yang berada di jaringan yang sama, buka:

```text
http://IP_ESP32_CAM
```

Jika halaman kamera muncul, koneksi dasar berhasil. Browser hanya digunakan
untuk tes; aplikasi Android yang akan membaca stream saat penggunaan sebenarnya.

---

## 5. Upload firmware T-Glass V2

Folder sketch:

```text
firmware/TGlass_BISINDO_test2/
```

Buka:

```text
firmware/TGlass_BISINDO_test2/TGlass_BISINDO_test2.ino
```

Sebelum upload, periksa konfigurasi berikut di bagian atas sketch:

```cpp
static const char *WIFI_SSID = "...";
static const char *WIFI_PASSWORD = "...";
static const char *SPEECH_BRIDGE_URL = "http://IP_LAPTOP:8765";
```

Untuk Arduino IDE, gunakan konfigurasi utama:

- Board: `ESP32S3 Dev Module`;
- Arduino-ESP32 core: versi `2.0.x` sesuai library;
- USB CDC On Boot: `Enabled`;
- PSRAM: `QSPI PSRAM`;
- Partition Scheme: `Huge APP`;
- Serial Monitor: `115200` baud.

Setelah upload, cari IP T-Glass di Serial Monitor:

```text
[Wi-Fi] Tersambung. IP T-Glass: 192.168.0.200
```

### Tes T-Glass

Dari browser HP atau laptop buka:

```text
http://IP_TGLASS/health
```

Hasil yang diharapkan:

```json
{"status":"ok","device":"tglass-v2"}
```

Untuk tes teks manual dari PowerShell:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://IP_TGLASS/text `
  -ContentType "application/json" `
  -Body '{"text":"TES DARI LAPTOP"}'
```

Firmware akan menerima teks, otomatis berpindah ke mode ISYARAT, dan menampilkan
teks tersebut.

---

## 6. Membuat dan memasang aplikasi Android

Folder aplikasi:

```text
android_app/
```

`android_app` adalah source code, bukan file yang langsung dibuka di HP. Source
tersebut harus dibuat menjadi APK terlebih dahulu.

### Persyaratan build

Install di laptop:

- Android Studio;
- JDK 17;
- Android SDK 35;
- Android SDK Build-Tools;
- Android SDK Platform-Tools.

### Membuka project

1. Buka Android Studio.
2. Pilih **Open**.
3. Pilih folder `android_app`.
4. Tunggu Gradle Sync selesai.

### Membuat debug APK

Di Android Studio pilih:

```text
Build → Build Bundle(s) / APK(s) → Build APK(s)
```

Atau dari PowerShell setelah Android SDK sudah tersedia:

```powershell
cd android_app
.\gradlew.bat assembleDebug
```

File hasilnya:

```text
android_app/app/build/outputs/apk/debug/app-debug.apk
```

### Apakah `app-debug.apk` sama dengan aplikasi yang dipakai?

Ya. `app-debug.apk` memakai source code dan alur pemrosesan yang sama dengan
aplikasi target:

```text
ESP32-CAM → Hand Landmarker HP → Cloud Model → T-Glass
```

Perbedaannya hanya:

- debug APK ditujukan untuk pengujian;
- belum dioptimalkan untuk rilis;
- belum ditandatangani sebagai release APK;
- dapat menampilkan informasi error lebih banyak.

Jadi `app-debug.apk` dapat dipasang dan digunakan untuk uji sistem nyata.

### Install ke HP

Cara melalui Android Studio:

1. Aktifkan **Developer Options** di HP.
2. Aktifkan **USB Debugging**.
3. Hubungkan HP ke laptop menggunakan USB.
4. Pilih HP sebagai device Android Studio.
5. Klik **Run**.

Cara manual:

1. Salin `app-debug.apk` ke HP.
2. Buka file APK di HP.
3. Izinkan instalasi dari sumber tersebut jika diminta.
4. Tekan **Install**.

---

## 7. Konfigurasi aplikasi Android

Buka aplikasi **BISINDO T-Glass**. Isi tiga URL berikut.

### URL stream ESP32-CAM

```text
http://IP_ESP32_CAM:81/stream
```

Contoh:

```text
http://192.168.0.10:81/stream
```

### Base URL Cloud Model

```text
https://despro-bidisgn-model-1031455690132.asia-southeast2.run.app
```

Masukkan base URL saja, tanpa `/predict`. Aplikasi akan memanggil endpoint:

```text
POST /predict
```

### Base URL T-Glass

```text
http://IP_TGLASS
```

Contoh:

```text
http://192.168.0.200
```

Masukkan base URL saja, tanpa `/text`. Aplikasi akan mengirim ke:

```text
POST /text
```

Setelah ketiga URL diisi, tekan **Mulai**.

---

## 8. Cara kerja aplikasi Android secara detail

1. `MjpegStreamReader` membuka URL stream ESP32-CAM.
2. Setiap gambar JPEG diambil dari stream dan dikirim ke pipeline HP.
3. `HandLandmarkerProcessor` menjalankan MediaPipe Hand Landmarker di HP.
4. Maksimal dua tangan diproses.
5. Setiap tangan memiliki 21 landmark dengan koordinat `x`, `y`, dan `z`.
6. Total fitur per frame:

```text
2 tangan × 21 landmark × 3 koordinat = 126 fitur
```

7. HP menyimpan rolling sequence 90 frame.
8. Sequence dikirim ke Cloud Model sebagai JSON `instances`.
9. Cloud melakukan inferensi CNN-LSTM dan mengembalikan label serta confidence.
10. HP menunggu prediksi stabil sesuai batas confidence.
11. Huruf digabung, sedangkan label kata diberi spasi.
12. Teks lengkap dikirim ke T-Glass:

```http
POST http://IP_TGLASS/text
Content-Type: application/json

{"text":"SELAMAT PAGI"}
```

13. T-Glass menyimpan teks dan otomatis berpindah ke mode ISYARAT.

---

## 9. Pengujian bertahap

Uji dari yang paling sederhana agar mudah menemukan masalah.

### Tes 1 — ESP32-CAM

Buka dari browser HP:

```text
http://IP_ESP32_CAM
```

Pastikan halaman kamera dapat dibuka.

### Tes 2 — Stream

Gunakan URL berikut pada aplikasi:

```text
http://IP_ESP32_CAM:81/stream
```

Pastikan HP dan ESP32-CAM berada di Wi-Fi yang sama.

### Tes 3 — T-Glass

Buka:

```text
http://IP_TGLASS/health
```

Kemudian uji `POST /text` secara manual dari laptop jika diperlukan.

### Tes 4 — Cloud Model

Pastikan Cloud Model memiliki endpoint:

```text
GET /health
GET /labels
POST /predict
```

### Tes 5 — Aplikasi Android

1. Isi tiga URL.
2. Tekan **Mulai**.
3. Pastikan status menyebut Hand Landmarker berjalan di HP.
4. Arahkan tangan ke ESP32-CAM.
5. Tahan gestur sampai prediksi stabil.
6. Pastikan label muncul di aplikasi.
7. Pastikan teks muncul di T-Glass.

---

## 10. Browser, laptop, dan aplikasi Android

### Browser HP

Browser hanya digunakan untuk tes:

- halaman ESP32-CAM;
- stream ESP32-CAM;
- endpoint `/health` T-Glass.

Browser bukan aplikasi pemroses BISINDO.

### Laptop

Laptop digunakan untuk:

- upload firmware;
- membuat APK;
- debugging Serial Monitor;
- deployment atau pemeliharaan Cloud Model.

Laptop tidak diperlukan saat aplikasi Android menjalankan deteksi isyarat.

### HP Android

HP menjalankan bagian pemrosesan utama sebelum cloud:

- membaca gambar;
- Hand Landmarker;
- pengumpulan sequence;
- pengiriman ke cloud;
- decoder teks;
- pengiriman ke T-Glass.

---

## 11. Speech-to-text

Speech-to-text adalah jalur terpisah dari deteksi bahasa isyarat.

Pada firmware saat ini, alurnya masih:

```text
Mikrofon T-Glass
  → T-Glass merekam PCM
  → POST /api/speech
  → Deployment/glass_bridge.py di laptop
  → SpeechRecognition
  → hasil teks kembali ke T-Glass
```

Untuk jalur speech-to-text, laptop yang menjalankan `glass_bridge.py` masih
diperlukan. Jalur deteksi bahasa isyarat tidak membutuhkan `glass_bridge.py`.

Menjalankan bridge:

```powershell
python -m pip install -r requirements-speech.txt
python Deployment/glass_bridge.py
```

---

## 12. Batasan dan catatan penting

- `app-debug.apk` belum boleh dianggap sebagai release production APK.
- Build dan pengujian fisik Android, ESP32-CAM, Cloud Model, dan T-Glass secara
  bersamaan belum diklaim berhasil dari repository ini.
- T-Glass memiliki batas teks firmware 400 byte.
- Layar T-Glass kecil, sehingga teks yang panjang dapat memerlukan paging atau
  pemenggalan tampilan pada tahap berikutnya.
- ESP32-CAM, HP, dan T-Glass membutuhkan jaringan yang saling dapat dijangkau.
- Jika IP perangkat berubah, URL di aplikasi Android harus diperbarui.
- Jika muncul `SDK location not found`, Android SDK belum terpasang atau belum
  dikonfigurasi di komputer build.
- Jika aplikasi gagal memuat Hand Landmarker, pastikan asset
  `Deployment/hand_landmarker.task` ikut terpaket dalam APK.
