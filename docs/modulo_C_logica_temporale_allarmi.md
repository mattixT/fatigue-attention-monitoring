# Modulo B & C — Estrazione Feature, Logica Temporale ed Allarmi

**Progetto:** Driver Fatigue & Attention Monitoring  
**Esame:** AI-Lab  
**Data di implementazione:** 02/06/2026  
**File coinvolti:** `src/detector.py`, `src/utils.py`, `src/main.py`, `src/config.py`

---

## 1. Obiettivo del Modulo

L'obiettivo primario di questo modulo combinato è **estrarre le feature biometriche del volto in tempo reale ed applicare un'analisi temporale robusta per abbattere i falsi positivi**, come richiesto espressamente dalle specifiche d'esame.

Un controllo istantaneo delle metriche geometriche (es. se EAR < soglia ad ogni singolo frame) provocherebbe moltissimi falsi allarmi durante i normali battiti di ciglia fisiologici (che durano mediamente 150-400 ms, ovvero circa 5-12 frame a 30 FPS).

La combinazione del **Modulo B** (Estrazione Feature) e del **Modulo C** (Logica Temporale ed Allarmi) risolve questo problema strutturale:
1. **Rilevamento geometrico stabile (Modulo B):** Estrazione dei landmark facciali di occhi e bocca e calcolo delle metriche EAR (Eye Aspect Ratio) e MAR (Mouth Aspect Ratio).
2. **Filtraggio temporale (Modulo C):** Memorizzazione dei valori storici in code a scorrimento (`collections.deque`) e conteggio dei frame consecutivi fuori soglia per discriminare i transitori rapidi (es. battito di ciglia) dalle anomalie prolungate (es. colpo di sonno o sbadiglio).
3. **Allertamento sicuro e non bloccante (Modulo C):** Riproduzione di allarmi acustici e visivi mediante una pipeline multithreading asincrona e cross-platform nativa (compatibile al 100% con Windows e macOS).

---

## 2. Architettura Geometrica (Modulo B - `src/detector.py`)

Il modulo `detector.py` definisce la classe `FaceMeshDetector`, che incapsula la libreria **MediaPipe Face Mesh** di Google (configurata per tracciare i landmark raffinati attorno ad occhi e labbra).

### Riscalamento in Pixel ed Eliminazione della Distorsione Geometrica
Una scelta progettuale fondamentale ed altamente accademica riguarda il riscalamento delle coordinate:
- MediaPipe restituisce coordinate normalizzate nel range $[0.0, 1.0]$ rispetto a larghezza e altezza del frame.
- Poiché i frame video standard sono rettangolari (aspect ratio standard 4:3 o 16:9), calcolare la distanza euclidea direttamente su coordinate normalizzate introduce una distorsione sistematica (un pixel sull'asse X non equivale fisicamente a un pixel sull'asse Y).
- **Soluzione:** Moltiplichiamo ciascun landmark per le dimensioni fisiche del frame ($W$ e $H$) prima del calcolo della distanza:
  $$x_{pixel} = x \cdot W, \quad y_{pixel} = y \cdot H, \quad z_{pixel} = z \cdot W$$
  Questo garantisce un calcolo dell'EAR e del MAR geometricamente puro e indipendente dall'inquadratura della webcam.

---

### Formule Geometriche Applicate

#### 1. Eye Aspect Ratio (EAR)
L'EAR viene calcolato per ciascun occhio utilizzando la distanza euclidea tridimensionale ($\|\cdot\|$) tramite la formula standard (Soukupová & Čech, 2016):

$$EAR = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}$$

```
            p2     p3
          o-----o-----o
       p1 |           | p4   <- Distanza Orizzontale (p1 - p4)
          o-----o-----o
            p6     p5
            
    <- Distanze Verticali (p2-p6) e (p3-p5) ->
```

Gli indici dei landmark estratti da MediaPipe Face Mesh sono:
*   **Occhio Sinistro:**
    *   Orizzontale ($p_1, p_4$): `(362, 263)`
    *   Verticale 1 ($p_2, p_6$): `(385, 380)`
    *   Verticale 2 ($p_3, p_5$): `(387, 373)`
*   **Occhio Destro:**
    *   Orizzontale ($p_1, p_4$): `(33, 133)`
    *   Verticale 1 ($p_2, p_5$): `(159, 145)`
    *   Verticale 2 ($p_3, p_6$): `(158, 153)`

Viene calcolato l'EAR medio dei due occhi per una maggiore robustezza alle occlusioni:
$$EAR_{medio} = \frac{EAR_{sinistro} + EAR_{destro}}{2.0}$$

#### 2. Mouth Aspect Ratio (MAR)
Per identificare l'atto dello sbadiglio, viene calcolato il MAR adattandolo a tre coppie verticali interne per ottenere una metrica estremamente solida alle variazioni labiali:

$$MAR = \frac{\|v_1^{top} - v_1^{bot}\| + \|v_2^{top} - v_2^{bot}\| + \|v_3^{top} - v_3^{bot}\|}{3 \cdot \|h^{left} - h^{right}\|}$$

Gli indici utilizzati sono:
*   **Coppia Orizzontale ($h^{left}, h^{right}$):** `(78, 308)` (angoli esterni delle labbra)
*   **Coppia Verticale 1 (Centrale, $v_1$):** `(13, 14)`
*   **Coppia Verticale 2 (Sinistra, $v_2$):** `(81, 178)`
*   **Coppia Verticale 3 (Destra, $v_3$):** `(311, 402)`

---

## 3. Logica Temporale ed Allarmi (Modulo C)

### Abbattimento dei Falsi Positivi con Finestra Temporale (`src/main.py`)
Il sistema utilizza code a scorrimento a lunghezza fissa (`collections.deque`) e contatori sequenziali per applicare la seguente logica decisionale:

```
[Frame Corrente] 
       │
       ├──► Calcola EAR medio e MAR
       │
       ├──► Condizione Fatica: EAR < 0.25 ?
       │          ├──► SI: Incrementa ear_consec_counter
       │          │          └──► Se consec_counter >= 15 frame (~0.5s):
       │          │                     └──► ATTIVA ALLARME FATICA & AUDIO
       │          └──► NO: Azzera ear_consec_counter & disattiva allarme
       │
       └──► Condizione Sbadiglio: MAR > 0.65 ?
                  ├──► SI: Incrementa mar_consec_counter
                  │          └──► Se consec_counter >= 20 frame (~0.67s):
                  │                     └──► ATTIVA ALLARME SBADIGLIO & AUDIO
                  └──► NO: Azzera mar_consec_counter & disattiva allarme
```

Questo approccio garantisce che:
*   Un **battito di ciglia fisiologico** (durata ~150-300ms) non accumulerà mai 15 frame consecutivi fuori soglia, venendo azzerato non appena l'occhio si riapre.
*   Una **parola pronunciata** o un movimento labiale rapido non accumulerà mai 20 frame consecutivi di MAR alto, evitando di innescare falsi allarmi di sbadiglio.

---

### Riproduzione Audio Asincrona e Multithreading (`src/utils.py`)
Per evitare micro-scatti nell'acquisizione del video durante l'emissione del suono (OpenCV si bloccherebbe per tutta la durata del beep, circa 300 ms, riducendo la fluidità a soli 3 FPS), la riproduzione è gestita in **multithreading asincrono**:
1. All'attivazione dell'allarme, viene lanciato un thread demone parallelo (`threading.Thread(..., daemon=True)`).
2. Viene implementato un **Lock thread-safe** (`threading.Lock`) e un flag di stato `_alarm_active`. Se l'allarme sta già suonando, ulteriori chiamate concorrenti vengono ignorate per non saturare la CPU o accumulare ritardi acustici fastidiosi.
3. Il thread riproduce il suono in modalità bloccante specifica per l'OS host, per poi resettare il flag al termine del Beep.

---

### Compatibilità Cross-Platform Windows & macOS (`src/utils.py`)
Per garantire il funzionamento accademico su entrambe le piattaforme di valutazione senza modifiche al codice, utilizziamo la libreria nativa `platform` per intercettare il sistema operativo a runtime ed eseguire comandi specifici senza dipendenze bloccanti esterne:

*   **Su Windows:** Si importa condizionalmente la libreria nativa `winsound` ed esegue `winsound.Beep(frequency, duration_ms)`.
*   **Su macOS:** Si utilizza il modulo nativo `subprocess` per invocare il comando di sistema `afplay` riproducendo un suono ad altissima udibilità nativo del sistema Apple (`/System/Library/Sounds/Ping.aiff`).
*   **Fallback Linux/Generico:** Scrittura su `stdout` del carattere speciale ASCII Bell (`\a`), che innesca il segnale acustico del terminale di sistema.

---

## 4. Interfaccia Grafica Premium (HUD) a Schermo

L'applicazione presenta un'interfaccia a schermo (Heads Up Display) di livello industriale per visualizzare le metriche in modo trasparente e professionale:
*   **Fascia Superiore HUD:** Mostra lo stato del sistema: `STATO: CONDUCENTE VIGILE` (Verde), `STATO: COLPO DI SONNO!` (Rosso lampeggiante) o `STATO: SBADIGLIO RILEVATO` (Arancione).
*   **Riquadro Metriche Fisiche:**
    *   **Barra di Progresso EAR:** Mostra l'apertura oculare con indicatore verticale bianco per la soglia. Se l'EAR scende sotto la soglia, la barra diventa rossa.
    *   **Barra di Progresso MAR:** Barra di apertura della bocca con indicatore verticale per la soglia. Diventa arancione quando supera il valore critico.
    *   **Contatori frame:** Visualizza in tempo reale i frame consecutivi accumulati (es. `12/15` o `18/20`), permettendo di monitorare l'avvicinamento all'innesco dell'allarme.
*   **Grafici ad Andamento Temporale in Tempo Reale:** Due grafici a scorrimento lineare sul lato destro mostrano gli ultimi 100 valori storici di EAR e MAR, tracciando una linea orizzontale bianca per la soglia ed evidenziando visivamente la discesa del segnale durante le anomalie.
*   **Indicatori Visuali sul Volto:** Disegna piccoli pallini colorati direttamente sui landmark di occhi e labbra (Verde per stato vigile, Rosso/Arancione in allarme) per testimoniare l'accuratezza del Face Mesh di MediaPipe.
*   **Visualizzazione FPS Reali:** Stampa in basso a sinistra i frame per secondo effettivi del loop per verificare il corretto throughput ed efficienza computazionale.

---

## 5. Come Eseguire e Testare i Moduli

1. Assicurarsi di aver installato le dipendenze:
   ```bash
   pip3 install -r requirements.txt
   ```
2. Avviare l'applicazione principale:
   ```bash
   python3 src/main.py
   ```
3. **Test Funzionali da eseguire:**
   *   **Normale blinking:** Sbattere le palpebre normalmente. Verificare che l'indicatore EAR a schermo scenda sotto la linea di soglia e la barra diventi rossa, ma il contatore `Frame Chiusura` si resetti immediatamente a `0` alla riapertura, **senza emettere alcun allarme sonoro** (abbattimento dei falsi positivi).
   *   **Colpo di sonno:** Chiudere gli occhi per più di mezzo secondo. Verificare che il contatore raggiunga `15/15`, si attivi il banner rosso a schermo `PERICOLO: FATICA RILEVATA!`, compaia una cornice rossa intorno all'intera finestra e venga riprodotto l'allarme acustico asincrono.
   *   **Sbadiglio:** Aprire vistosamente la bocca per circa un secondo. Verificare che il contatore raggiunga `20/20`, si attivi il banner arancione a schermo `ATTENZIONE: SBADIGLIO RILEVATO!` con allarme sonoro dedicato a frequenza più bassa.
   *   **Assenza volto:** Allontanarsi dall'inquadratura. Il sistema segnalerà istantaneamente `STATO: VOLTO NON RILEVATO` con un rettangolo perimetrale giallo lampeggiante di avviso.
