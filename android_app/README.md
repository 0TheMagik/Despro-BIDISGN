# BISINDO Android client

This Android app is the phone-side client for the intended ESP32-CAM flow. It
accepts an MJPEG stream URL, runs MediaPipe Hand Landmarker on the phone, sends
90-frame keypoint sequences to the Cloud model API, then sends the recognized
text to T-Glass using `POST /text`.

The ESP32-CAM firmware is intentionally not included here; configure its MJPEG
URL in the app after that firmware is merged. A typical stream URL may look
like `http://<ESP32-CAM-IP>:81/stream`, but use the actual URL provided by the
camera firmware.

## Open and run

1. Open this `android_app` folder in Android Studio and let Gradle sync. The
   included Windows wrapper is `gradlew.bat`; the project requires JDK 17 and
   Android SDK 35.
2. Connect an Android phone to the same Wi-Fi/hotspot as the ESP32-CAM and
   T-Glass.
3. Enter:
   - the ESP32-CAM MJPEG stream URL;
   - the Cloud model base URL (the app calls `/predict`);
   - the T-Glass base URL (the app calls `/text`).
4. Press **Mulai**. The app extracts 126 raw landmark features per frame,
   keeps a rolling sequence of 90 frames, and sends the sequence to the model.
5. The model's prediction is committed to text after two stable predictions
   above the configured confidence threshold. The complete text is sent to
   T-Glass whenever a label or text control changes.

The `hand_landmarker.task` asset is referenced from the repository's existing
`Deployment` directory; Gradle packages that asset into the Android app.
The model API performs its configured resampling and normalization.

This initial client has not been built with Android Gradle or tested against a
physical ESP32-CAM, Cloud endpoint, or T-Glass. The development environment
used to create it does not have Gradle or an Android SDK installed.
