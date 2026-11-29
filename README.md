# Reno14 FreshCam v22.0 (Fix Blocco Minuti / Zero-OOM, AI Locale 4-Core < 1s)

- **Risolto il blocco "tanti minuti a lavorare e poi niente":**
  - Eliminati i 6 array 12MP in RAM (~300-650 MB) e le milioni di allocazioni `intArrayOf` nel ciclo pixel che mandavano Android in GC thrashing / `OutOfMemoryError`.
  - Eliminata la raffica multi-scatto `takePicture` ricorsiva che poteva mandare in stallo l'HAL MediaTek.
  - Nuovo motore **4-Core Parallelo a fasce (128 righe)** con mappe compatte (< 250 KB totali), **< 16 MB di RAM extra**, priorità normale (non più strozzato su `THREAD_PRIORITY_BACKGROUND`) e decodifica JPEG fuori dal Main Thread: elabora 12 MP in **~0.3–0.7 secondi** con `finally` garantito (lo spinner non può mai rimanere bloccato).
- **Trasparenza sul Cloud:** rimosso l'endpoint morto di Hugging Face `swin2SR` (non più supportato gratuitamente da HF); mantenuto solo `Endpoint Personalizzato` (spento all'avvio) con salvataggio automatico e pulsante `Testa connessione`.
