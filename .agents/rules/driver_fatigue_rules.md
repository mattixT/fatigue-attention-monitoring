---
trigger: always_on
---

# Istruzioni di Sviluppo per l'Agente AI - Driver Fatigue & Attention Monitoring

## 1. Contesto e Obiettivo del Progetto
Questo è un progetto universitario per l'esame di AI-Lab sviluppato da un gruppo di 4 studenti. L'obiettivo è realizzare un sistema di Computer Vision in grado di monitorare lo stato di attenzione di un guidatore in tempo reale, rilevando colpi di sonno (tramite chiusura occhi) e distrazioni (tramite sbadigli o rotazione della testa).

Il focus principale richiesto dal professore è lo **studio sperimentale per abbattere i falsi positivi**. Dobbiamo quindi implementare e confrontare due approcci:
1. **Approccio Geometrico con Finestra Temporale:** Calcolo istantaneo delle metriche (EAR/MAR) filtrato attraverso un buffer temporale (coda di frame) per distinguere un battito di ciglia fisiologico da un colpo di sonno.
2. **Approccio di Machine Learning:** Classificazione della sequenza temporale dei movimenti tramite un modello leggero (es. Random Forest o SVM con Scikit-Learn) addestrato sulle coordinate dei landmark.

---

## 2. Vincoli di Ambiente e Compatibilità OS (CRITICO)
*   **Ambiente di Sviluppo Attuale:** Sto programmando su un **MacBook Air (Apple Silicon)** utilizzando l'IDE Antigravity e Python 3.10/3.11.
*   **Requisito di Valutazione (Cross-Platform):** In sede di esame, il progetto verrà testato e valutato anche su macchine **Windows**. Il codice generato deve essere nativamente compatibile con entrambi i sistemi operativi senza richiedere modifiche manuali o commenti/decommenti di righe di codice.

### Regole per l'Agente per garantire la compatibilità:
*   **Gestione File Path:** Non usare mai stringhe fisse con lo slash `/` o il backslash `\`. Usa sempre la libreria nativa `pathlib.Path`.
*   **Gestione Audio/Allarmi:** Non utilizzare librerie specifiche per un solo OS (come `winsound`). Utilizza la libreria `platform` per intercettare l'OS a runtime ed eseguire i rispettivi comandi nativi (es. `afplay` su macOS e `winsound` importato condizionalmente o segnali acustici generici su Windows).

---

## 3. Standard di Codice e Documentazione Rigorosa
Dato che il progetto deve essere studiato, compreso e presentato da tutti e 4 i membri del gruppo, il codice deve essere estremamente didattico e leggibile.

**Direttiva tassativa per l'Agente AI:**
*   Ogni volta che generi una funzione, devi inserire una **Docstring esplicativa** che chiarisca l'input, l'output e lo scopo accademico della funzione.
*   Ogni riga di codice importante (es. formule matematiche, inizializzazione di MediaPipe, manipolazione dei frame di OpenCV, gestione dei buffer temporali) deve essere preceduta da un **commento dettagliato in italiano** che spieghi la logica retrostante.

---

## 4. Linee Guida per i Moduli di Codice da Generare

Quando ti chiederò di scrivere le componenti del progetto, tieni a mente la seguente struttura logica:

### Modulo A: Acquisizione e Pre-processing (OpenCV)
*   Aprire la webcam in modo efficiente.
*   Convertire i frame da BGR a RGB per MediaPipe.
*   Garantire la fluidità ridimensionando l'input se necessario.

### Modulo B: Estrazione Feature (MediaPipe Face Mesh)
*   Isolare gli indici dei landmark specifici per l'occhio destro, l'occhio sinistro e le labbra.
*   Scrivere le funzioni geometriche per calcolare l'**EAR (Eye Aspect Ratio)** e il **MAR (Mouth Aspect Ratio)** utilizzando la distanza euclidea di NumPy/Scipy.

### Modulo C: Logica Temporale ed Allarmi (Il core del progetto)
*   Implementare una struttura dati a coda (`collections.deque`) a lunghezza fissa per memorizzare la cronologia recente dei valori EAR/MAR.
*   Scrivere la logica basata su soglie temporali (es. *"Se l'EAR medio degli ultimi $N$ frame è inferiore a $X$, attiva lo stato di allerta"*).

### Modulo D: Logging e Statistiche (Parte Sperimentale)
*   Funzioni per salvare i vettori di dati estratti durante i test in file `.csv` strutturati, utili a generare i grafici di accuratezza con `matplotlib` richiesti nella relazione finale.