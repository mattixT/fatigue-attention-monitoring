# Modulo E - Machine Learning e Studio Comparativo

Questo documento costituisce la guida ufficiale per i membri del gruppo riguardo l'esecuzione della Fase 2 del progetto: la raccolta strutturata dei dati, l'addestramento del modello Random Forest e lo Studio Comparativo per la riduzione dei falsi positivi.

---

## 1. Il Ruolo dell'`Auto Collector`

Per raccogliere i dati necessari ad addestrare l'Intelligenza Artificiale, utilizziamo uno script dedicato chiamato `src/auto_collector.py`. 
Questo script funziona come un **teleprompter (suggeritore)**: mostra a schermo delle istruzioni giganti (es. "GUIDA NORMALE" o "SBADIGLIA ORA") indicando al soggetto cosa deve simulare in quel preciso istante.

### La Magia del Triplo Logging
La genialità dell'`auto_collector` è che per ogni singolo frame catturato dalla webcam, registra contemporaneamente tre livelli di informazione nel file CSV:
1. **La Verità Assoluta (Ground Truth):** La colonna `label` (0, 1, 2 o 3) decisa dal teleprompter. Questa è la realtà dei fatti.
2. **La Risposta dell'Approccio Geometrico:** Lo script esegue silenziosamente in background le formule geometriche (le soglie if/else viste nel Modulo C). Se queste regole fisse "credono" ci sia un colpo di sonno, lo script salva un `1` nella colonna `fatigue_alarm`. Questa è la *predizione* del nostro vecchio approccio.
3. **I Dati Grezzi:** I valori esatti di EAR, MAR, e Orientamento della Testa, che serviranno per addestrare il nuovo modello.

---

## 2. Guida Pratica alla Raccolta Dati

Ogni membro del gruppo deve effettuare le proprie sessioni seguendo questa procedura:

1. **Avvio dello Script:**
   Da terminale, posizionarsi nella root del progetto ed eseguire:
   ```bash
   python src/auto_collector.py
   ```
2. **Esecuzione:**
   Il programma aprirà la webcam. Seguite scrupolosamente le istruzioni rosse o verdi che compaiono al centro dello schermo. Quando vi viene chiesto di sbadigliare, fatelo in modo naturale.
3. **Salvataggio:**
   Al termine della scaletta, la webcam si chiuderà da sola e un file CSV verrà generato automaticamente nella cartella `data/`.
4. **Quantità Necessaria:**
   Bastano **1 o 2 registrazioni per ogni membro del gruppo**. Lasciate i file `session_*.csv` generati all'interno della cartella `data/`.

*Nota sul Bilanciamento:* Lo script di default genera circa un 60% di dati "Normali" e un 40% di "Anomalie". Questo sbilanciamento è **voluto e ottimale**, perché insegna al Machine Learning che la guida attenta è lo stato di "default", abbattendo nativamente i falsi positivi.

---

## 3. L'Approccio Machine Learning

Una volta che tutti i membri hanno depositato i loro CSV in `data/`, si passa all'addestramento dell'Intelligenza Artificiale vera e propria.

### Estrazione delle Finestre Temporali (`dataset.py`)
Non possiamo passare singoli fotogrammi statici alla rete, altrimenti non saprebbe distinguere un battito di ciglia (veloce) da un colpo di sonno (lento). Il file `dataset.py` risolve il problema trasformando il dataset: per ogni istante, calcola la **media e la deviazione standard (varianza)** dell'EAR e del MAR calcolati sugli ultimi 15 frame (circa mezzo secondo). Il modello, quindi, imparerà a classificare il *movimento* e non la posa.

### Addestramento della Random Forest (`train_model.py`)
Per creare l'intelligenza:
```bash
python src/train_model.py
```
Questo script carica il dataset, lo divide in un set di addestramento e uno di test, e allena un algoritmo `RandomForestClassifier`. A fine esecuzione, stamperà a schermo l'accuratezza totale e salverà il "cervello" risultante nel file `models/rf_model.pkl`.

---

## 4. Lo Studio Comparativo (Il Cuore della Relazione)

L'obiettivo accademico richiesto dal professore è confrontare i due approcci (Geometrico/Soglie Fisse vs Machine Learning) e dimostrare che il secondo abbatte i falsi positivi.
Avendo usato l'`auto_collector`, questo passaggio diventa facilissimo.

Per ottenere i grafici per il paper scientifico basterà lanciare:
```bash
python src/visualization.py
```

I file generati nella cartella `plots/` permetteranno di effettuare la seguente analisi nella relazione:

1. **Analisi Geometrica (Il problema):** Analizzando le colonne `fatigue_alarm` e `yawn_alarm` rispetto alla colonna `label` nel CSV, si noterà che l'Approccio Geometrico produce dei Falsi Positivi. Questo accade perché una soglia fissa (es. EAR < 0.2) non si adatta a fisionomie diverse (es. occhi naturalmente piccoli).
2. **Analisi Machine Learning (La soluzione):** Mostrando la `confusion_matrix.png` generata dal Random Forest, si evincerà come l'apprendimento su base statistica e temporale abbia drasticamente ridotto gli errori.
3. **Dimostrazione Visiva:** Il grafico `temporal_series_example.png` potrà essere inserito nel paper per mostrare concretamente al professore l'andamento reale dell'EAR e del MAR nel tempo durante i comportamenti critici.

---

## 5. La Demo Finale (Live Inference)

Al momento dell'esame davanti al professore, **NON** dovrete usare l'`auto_collector` né generare nuovi grafici. Per la dimostrazione dal vivo utilizzerete l'applicativo finale e pulito: `src/main.py`. 

Questo script è stato volutamente alleggerito: non salva più alcun file CSV nella cartella `data/` per non "sporcare" il progetto e si concentra esclusivamente sull'inferenza in tempo reale, garantendo la massima fluidità per mostrare l'interfaccia a schermo e far suonare gli allarmi.

Il sistema è dotato di un "Doppio Interruttore" da riga di comando per permettervi di dimostrare praticamente al professore la teoria scritta nella relazione:

1. **La Modalità Fallace (CV Base):**
   Eseguite `python src/main.py --mode cv`.
   Fate sedere davanti alla webcam il membro del gruppo con gli occhi più "difficili" (es. naturalmente piccoli, a mandorla, o con occhiali spessi). Questa modalità si basa su regole fisse assolute (es. `EAR < 0.20`). Mostrate al professore come il sistema possa generare Falsi Positivi se la fisionomia di base è sotto soglia, dimostrando il limite dell'approccio geometrico classico.

2. **La Soluzione e il Trionfo (Machine Learning):**
   Spegnete la precedente premendo `q` e avviate la "killer app": `python src/main.py --mode ml`.
   Ora il sistema carica il vostro `rf_model.pkl`. Fate notare al professore che **ora l'IA non sta valutando la grandezza assoluta dell'occhio, ma studia il suo movimento (Deviazione Standard e Media) su finestre scorrevoli di 15 frame**. L'IA ha imparato che se l'EAR è 0.19 ma la Varianza è zero, non è un colpo di sonno, ma è solo il normale occhio a riposo di quella persona. L'allarme scatterà unicamente quando il modello riconosce la *dinamica temporale* del cedere al sonno o dello sbadigliare. In questo modo avrete dimostrato scientificamente e visivamente l'abbattimento dei Falsi Positivi.
