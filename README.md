# Reno14 FreshCam v24.0 (HW Tele+ Anti-Blocco con Pipeline Multi-Frame Oppo + AI GPU)

- **Pipeline Notte di Oppo riconvertita in `HW Tele+`:** invece di restare relegata agli scatti notturni, l'unica estensione hardware multi-frame esposta da ColorOS (`ExtensionMode.NIGHT` su camera logica `ID0`) ora potenzia il **teleobiettivo da `3.5x` in su anche nella normale modalità Foto** (e nella scheda dedicata **`Tele HW+`** in basso).
- **Pillola a 1 tocco `HW Tele+ ON` / `Tele Std` in alto:** permette confronti immediati fianco a fianco tra Tele con pipeline Oppo e Tele ottico standard senza cambiare menu.
- **Risolti i blocchi continui dell'estensione HW:**
  - Salvataggio diretto tramite `ImageCapture.OutputFileOptions` → `MediaStore` (percorso CTS nativo, eliminato il path `ImageProxy` che mandava in stallo l'HAL ColorOS).
  - Deduplicazione della sessione (`BindSignature`): cambiare zoom (`3.5x ↔ 7x`) mentre `HW Tele+` è attivo non smonta né ricrea più la `CameraExtensionSession`.
  - Rimossi `CAPTURE_MODE_MAXIMIZE_QUALITY` e conflitti Flash sull'estensione, aggiunto osservatore `zoomState` per applicare con precisione `3.5x`, **Watchdog automatico da 9,5s** (sblocca e ripristina se l'HAL stalla) e **cooldown 350ms** tra scatti consecutivi.
- **Include tutto il motore GPU veloce della v23 (`GlPhotoEnhancer.kt`):** AI Locale su GPU Mali (~0,2s, spenta all'avvio).

- **v25:** Timeout adattivo anti-blocco per `HW Tele+` esteso a **18s** (3.5x–10x) e **28s** (20x+ in poca luce) per completare le pose lunghe multi-frame di Oppo senza interruzioni premature.

- **v26:** Supporto opzionale integrato per il modello **EDSR 2x (`pl_f28b5.tflite`, `960x540 -> 1920x1080`, FLOAT32)** tramite `org.tensorflow:tensorflow-lite:2.16.1`, selezionabile come preset opzionale (`TFLite 2x`) e disattivato all'avvio.

- **v27:** Supporto opzionale integrato per **Real-ESRGAN-x4plus (`real_esrgan_x4plus.tflite`, `128x128 -> 512x512`, FLOAT32 `0.0..1.0`)** tramite griglia 3x3 di riquadri, mantenendo `pl_f28b5.tflite` (`TFLite 2x`) e la disattivazione all'avvio.

- **v28:** Aggiunti i chip selezionabili **TFLite 2x** (`pl_f28b5.tflite`) ed **ESRGAN 4x** (`real_esrgan_x4plus.tflite`) nel pannello AI Locale così da poterli attivare esplicitamente oltre a `AI Alta`.

- **v29:** Caricamento TFLite tramite `AssetFileDescriptor` + `FileChannel.map` (risparmio RAM su 64 MB) e diagnostica rapida in banner in caso di errore runtime.

- **v30:** Separazione netta tra `ESRGAN 4x` (`real_esrgan_x4plus.tflite`) e `TFLite 2x` (`pl_f28b5.tflite`) senza fallback incrociato su `pl_f28b5.tflite` quando si seleziona `ESRGAN 4x`.

- **v31:** Mappatura tramite cache + `FileChannel.map` (senza allocazione diretta in RAM da ~64 MB) e `numThreads = 2` per maggiore stabilità su modelli Real-ESRGAN grandi.
