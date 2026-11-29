# Reno14 FreshCam v24.0 (HW Tele+ Anti-Blocco con Pipeline Multi-Frame Oppo + AI GPU)

- **Pipeline Notte di Oppo riconvertita in `HW Tele+`:** invece di restare relegata agli scatti notturni, l'unica estensione hardware multi-frame esposta da ColorOS (`ExtensionMode.NIGHT` su camera logica `ID0`) ora potenzia il **teleobiettivo da `3.5x` in su anche nella normale modalità Foto** (e nella scheda dedicata **`Tele HW+`** in basso).
- **Pillola a 1 tocco `HW Tele+ ON` / `Tele Std` in alto:** permette confronti immediati fianco a fianco tra Tele con pipeline Oppo e Tele ottico standard senza cambiare menu.
- **Risolti i blocchi continui dell'estensione HW:**
  - Salvataggio diretto tramite `ImageCapture.OutputFileOptions` → `MediaStore` (percorso CTS nativo, eliminato il path `ImageProxy` che mandava in stallo l'HAL ColorOS).
  - Deduplicazione della sessione (`BindSignature`): cambiare zoom (`3.5x ↔ 7x`) mentre `HW Tele+` è attivo non smonta né ricrea più la `CameraExtensionSession`.
  - Rimossi `CAPTURE_MODE_MAXIMIZE_QUALITY` e conflitti Flash sull'estensione, aggiunto osservatore `zoomState` per applicare con precisione `3.5x`, **Watchdog automatico da 9,5s** (sblocca e ripristina se l'HAL stalla) e **cooldown 350ms** tra scatti consecutivi.
- **Include tutto il motore GPU veloce della v23 (`GlPhotoEnhancer.kt`):** AI Locale su GPU Mali (~0,2s, spenta all'avvio).
