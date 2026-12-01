# Progetto: confronto tra algoritmi di classificazione e riduzione dimensionale

Agisci come un data scientist e sviluppatore Python esperto di machine learning. Progetta e realizza un progetto riproducibile che confronti metodi di classificazione e di riduzione dimensionale su un dataset pubblico.

## Obiettivi

1. Seleziona un dataset open data disponibile online, con una variabile target adatta a un problema di classificazione. Preferisci un dataset accessibile in modo riproducibile tramite un URL o una libreria Python. Indica la fonte, la licenza (se disponibile), le caratteristiche principali e le ragioni della scelta.
2. Confronta i seguenti metodi:
   - Support Vector Machine (SVM)
   - Naive Bayes
   - Principal Component Analysis (PCA)
   - Quadratic Discriminant Analysis (QDA)
   - Fisher Discriminant Analysis (FDA)
   - Regularized Discriminant Analysis (RDA)
3. Rendi esplicito il ruolo di ciascun metodo: PCA è una tecnica non supervisionata di riduzione dimensionale, non un classificatore. Confrontala come tecnica di trasformazione e, quando appropriato, includila in pipeline con classificatori. Specifica chiaramente ogni variante o implementazione adottata per FDA e RDA e cita le eventuali librerie aggiuntive necessarie.
4. Genera grafici scatter leggibili che mostrino i dati originali e le rappresentazioni ottenute con i metodi. Per dati con più di due feature, usa una proiezione bidimensionale appropriata e spiega la scelta. Distingui le visualizzazioni esplorative dalle prestazioni misurate sui dati di test.

## Requisiti di implementazione

- Usa Python e le librerie più adatte, mantenendo il progetto semplice da installare ed eseguire.
- Scrivi codice modulare, con nomi di variabili, funzioni, classi e file in inglese. Mantieni in italiano la documentazione destinata all'utente.
- Gestisci correttamente feature numeriche e categoriche, valori mancanti e variabili target, spiegando le decisioni prese.
- Separa i dati in training e test in modo stratificato quando appropriato. Usa pipeline per preprocessing e modelli, così da prevenire data leakage; adatta trasformazioni e iperparametri solo sui dati di training.
- Fissa e documenta i seed necessari per rendere i risultati riproducibili.
- Valuta i modelli con metriche adatte al dataset, includendo almeno accuracy, precision, recall e F1-score. Specifica la media usata per metriche multiclasse e presenta i risultati in una tabella comparativa.
- Segnala eventuali limiti dei metodi, problemi di convergenza o incompatibilità con le caratteristiche del dataset; non nascondere gli errori con valori predefiniti fuorvianti.
- Salva grafici e risultati in una cartella di output creata automaticamente. Aggiungi titoli, etichette degli assi, legenda e unità o varianza spiegata ove pertinenti.

## Struttura e documentazione

Fornisci tutti i file necessari per eseguire il progetto, indicando chiaramente la struttura delle cartelle. Includi:

- gli script Python necessari;
- un file delle dipendenze, per esempio `requirements.txt` o una configurazione equivalente;
- test automatizzati per i comportamenti principali, compresa l'esecuzione delle pipeline e la produzione dei risultati attesi;
- un README in italiano con prerequisiti, installazione, descrizione dei dati e dei metodi, struttura del progetto, risultati e limiti.

Nel README riporta i comandi completi per creare e attivare un ambiente virtuale su Windows, macOS e Linux, installare le dipendenze, eseguire l'analisi e lanciare i test. Se esistono differenze tra sistemi operativi, documentale.

## Verifica e modalità di lavoro

- Esegui i test e gli altri controlli pertinenti. Riporta i comandi eseguiti e l'esito; dichiara esplicitamente eventuali controlli non eseguiti e il motivo.
- Non inventare risultati: se l'ambiente non consente di scaricare il dataset o eseguire il progetto, segnala il limite e fornisci istruzioni verificabili per ripetere l'analisi.
- Prima di iniziare, individua eventuali requisiti mancanti che impediscano una scelta tecnica corretta. In tal caso, poni domande mirate e attendi le risposte; altrimenti, dichiara brevemente le assunzioni adottate e procedi.
- Concludi con una sintesi dei file creati, dei risultati principali e dei comandi per riprodurli.
