# ESP32-CAM

Firmware ini membuat ESP32-CAM menjadi sumber video untuk aplikasi Android BISINDO.
ESP32-CAM tidak menjalankan Hand Landmarker atau model AI. Tugasnya hanya mengambil
video dan menyediakan stream MJPEG melalui Wi-Fi.

## Upload firmware

1. Buka `CameraWebServer.ino` di Arduino IDE.
2. Pastikan model kamera di `board_config.h` sesuai board. Default repository adalah
   `CAMERA_MODEL_AI_THINKER`.
3. Ubah SSID dan password Wi-Fi di `CameraWebServer.ino`.
4. Pilih board ESP32 yang sesuai, port, lalu upload.
5. Buka Serial Monitor pada 115200 baud.

Jika berhasil, Serial Monitor menampilkan IP kamera, misalnya:

```text
Camera Ready! Use 'http://192.168.0.10' to connect
```

URL yang digunakan aplikasi Android adalah:

```text
http://192.168.0.10:81/stream
```

Ganti IP dengan IP yang tercetak pada Serial Monitor.

## Tes kamera

Dari browser HP atau laptop yang berada di jaringan yang sama:

- `http://IP_ESP32_CAM` untuk halaman kamera;
- `http://IP_ESP32_CAM:81/stream` untuk stream MJPEG.

Browser hanya digunakan untuk tes. Saat sistem digunakan, aplikasi Android yang
membaca stream tersebut.

## Catatan jaringan

HP harus dapat mengakses ESP32-CAM. Hindari jaringan Wi-Fi yang mengaktifkan
AP/client isolation karena perangkat dalam jaringan tersebut tidak dapat saling
berkomunikasi.
