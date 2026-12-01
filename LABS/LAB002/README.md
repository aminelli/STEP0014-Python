# Confronto di metodi di classificazione sul dataset Wine

Il progetto confronta SVM, Naive Bayes, QDA, FDA e RDA e mostra inoltre come una riduzione PCA a due componenti si comporta insieme a SVM. È realizzato con Python e scikit-learn.

## Dataset e fonte

Si utilizza il dataset **Wine** del repository UCI Machine Learning Repository: [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine), DOI [10.24432/C5PC7J](https://doi.org/10.24432/C5PC7J). Contiene 178 campioni, 13 misure chimiche continue e tre classi di vino. Il dataset non contiene valori mancanti. È distribuito con licenza [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Per evitare dipendenze dalla rete durante l'analisi, lo script carica la copia inclusa in `sklearn.datasets.load_wine`, indicata nella documentazione di scikit-learn come copia del dataset UCI modificata per il formato standard. Citazione: Aeberhard, S. e Forina, M. (1992), *Wine*, UCI Machine Learning Repository.

## Metodi e scelte

- **SVM**: classificatore RBF con standardizzazione.
- **Naive Bayes**: Gaussian Naive Bayes con standardizzazione.
- **QDA**: Quadratic Discriminant Analysis con `reg_param=0.05` per stabilizzare le covarianze.
- **FDA**: Linear Discriminant Analysis di scikit-learn, implementazione discriminante lineare basata sul criterio di Fisher.
- **RDA**: classificatore discriminante quadratico implementato nel progetto. `alpha` interpola le covarianze specifiche di classe con la covarianza pooled; `gamma` regolarizza verso una matrice identità scalata. I valori iniziali sono rispettivamente 0.25 e 0.05.
- **PCA + SVM**: pipeline che standardizza i dati, li riduce a due componenti PCA e applica SVM. PCA da sola è una trasformazione non supervisionata, non un classificatore.

Il test set è stratificato (25%, seed 42). Scaler, PCA e FDA sono adattati esclusivamente ai dati di training. Tutti i modelli sono valutati sullo stesso test set. Precision, recall e F1-score sono riportati sia con media macro sia pesata per supporto. Gli iperparametri sono impostati a valori di riferimento e non selezionati sul test set.

I grafici di proiezione mostrano i campioni di test. Il grafico delle predizioni rappresenta i risultati di ogni modello nella stessa proiezione PCA bidimensionale, per facilitarne il confronto visivo; tranne la pipeline PCA + SVM, i modelli sono addestrati sulle 13 feature, non su quelle due coordinate. La proiezione grafica non sostituisce le metriche calcolate sulle predizioni.

## Struttura

```text
.
├── README.md
├── requirements.txt
├── app.py
├── templates/
│   └── dashboard.html
├── wine_analysis.py
├── estimators.py
├── onnx_export.py
└── tests/
    ├── test_app.py
    └── test_wine_analysis.py
```

La cartella `outputs/` viene creata automaticamente da `wine_analysis.py` e contiene:

- `metrics.csv`: metriche di test per ciascun modello;
- `feature_projections.png`: prime due feature originali, PCA e FDA;
- `model_predictions.png`: classi predette dai modelli, visualizzate nella proiezione PCA comune;
- `confusion_matrix_<modello>.png`: matrice di confusione sul test set per ciascuno dei sei modelli;
- `confusion_metrics.json`: report dettagliato consumato dalla dashboard;
- `confusion_summary.csv`: metriche complessive e medie macro, micro e pesate;
- `confusion_class_metrics.csv`: conteggi e coefficienti one-vs-rest per ogni classe e modello;
- `feature_importance.json`: importanza e ruolo delle feature per algoritmo;
- `feature_importance.csv`: graduatoria piatta per modello e feature, con media e deviazione standard dell'importanza;
- `models/`: sei pipeline addestrate in formato Joblib (`.joblib`), la sottocartella `onnx/` con i modelli ONNX ottimizzati e `manifest.json` con dataset, split, feature, classi e metadati dei modelli.

L'esportazione ONNX copre tutti i sei algoritmi, compresa RDA tramite un grafo ONNX dedicato. La quantizzazione dinamica INT8 viene applicata agli operatori compatibili; per gli altri modelli l'esportazione mantiene FP32 e registra il motivo nel manifest. Il modello quantizzato viene conservato solo se le predizioni sul test set coincidono con quelle del modello scikit-learn; altrimenti viene usata la versione FP32. Tutti i grafi vengono ottimizzati e validati con ONNX Runtime prima del salvataggio. I file `.onnx` sono direttamente utilizzabili con ONNX Runtime.

Dalle matrici vengono calcolati accuracy ed errore globali, balanced accuracy, MCC multiclasse e Cohen's kappa; medie macro, micro e pesate di precision, recall, F1, F0.5, F2 e Jaccard; e, per ogni classe, TP, FP, FN, TN, supporto, prevalenza, precision/PPV, recall/sensibilità, specificità, F1, F0.5, F2, Jaccard, NPV, FPR, FNR, FDR, FOR, accuracy one-vs-rest, balanced accuracy, G-mean, indice di Youden, markedness e MCC one-vs-rest. Le medie macro e pesate trattano un coefficiente non definito come zero, in linea con la politica zero-division usata per gli aggregati; il valore per-classe resta vuoto nel CSV e viene mostrato come N/D nell'interfaccia. Le matrici sono conteggi grezzi, quindi tutte le misure sono riferite allo stesso test set. Metriche basate sui punteggi o sulle probabilità, come ROC-AUC, PR-AUC, log-loss e Brier score, non sono ricavabili dalla sola matrice di confusione e richiedono le predizioni probabilistiche originali.

## Importanza delle feature

Per tutti e sei i modelli viene calcolata la **permutation importance** sulle feature originali del test set, usando la diminuzione dell'F1 macro come criterio e 30 permutazioni riproducibili per feature (seed 42). Per ogni feature sono salvati il calo medio del punteggio, la deviazione standard delle permutazioni e la posizione in graduatoria. Il calo è calcolato come F1 macro di riferimento meno F1 dopo la permutazione: un valore positivo indica che il modello dipende dalla feature, mentre un valore negativo indica che la permutazione ha migliorato il punteggio e va interpretato con cautela. Questi valori misurano dipendenza predittiva, non causalità né la direzione dell'effetto.

La stessa misura model-agnostic rende confrontabili gli algoritmi, compresa la pipeline PCA + SVM: in quel caso ogni feature originale viene permutata prima della standardizzazione e della proiezione PCA. La dashboard mostra una barra con segno, media e deviazione standard, una graduatoria tabellare e una breve descrizione di come ciascun algoritmo usa le feature. I risultati si possono scaricare da `feature_importance.csv`. La stima dipende dallo split di test piccolo e da possibili correlazioni tra feature, che possono distribuire l'importanza tra variabili correlate; non è una misura causale o una garanzia di generalizzazione.

## Installazione

È richiesto Python 3.10 o successivo. Dalla cartella del progetto, crea e attiva un ambiente virtuale. Installa i pacchetti usando il `pip` dell'ambiente, non quello globale. I comandi di esecuzione qui sotto puntano esplicitamente all'interprete virtuale.

### Windows (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Se PowerShell impedisce l'attivazione degli script, usa il prompt dei comandi:

```bat
py -3 -m venv .venv
.venv\Scripts\activate.bat
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS e Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

## Esecuzione e test

Con l'ambiente virtuale attivo:

```bash
python wine_analysis.py
python -m pytest -q
```

Su Windows, se non vuoi attivare l'ambiente o desideri verificare l'interprete usato, esegui direttamente:

```powershell
.\.venv\Scripts\python.exe .\wine_analysis.py
.\.venv\Scripts\python.exe -m pytest -q
```

### Dashboard web Flask

Dopo aver installato le dipendenze ed eseguito l'analisi almeno una volta:

```bash
python app.py
```

Su Windows, se non hai attivato `.venv`, avvia esplicitamente l'interprete dell'ambiente:

```powershell
.\.venv\Scripts\python.exe .\app.py
```

Apri [http://127.0.0.1:5000](http://127.0.0.1:5000) nel browser. La dashboard mostra metriche aggregate, grafici esplorativi, matrici di confusione selezionabili, coefficienti complessivi e per classe, oltre all'importanza delle feature selezionabile per algoritmo. I report CSV sono scaricabili direttamente dalla pagina. Per arrestare il server premi `Ctrl+C` nel terminale. Per aggiornare i dati, riesegui `python wine_analysis.py` e ricarica la pagina.

Per scegliere una cartella di output diversa:

```bash
python wine_analysis.py --output-dir risultati
```

Lo script stampa una sintesi delle metriche nel terminale e salva i risultati, i grafici, i report e i modelli nella cartella scelta. Per caricare un modello dal codice Python, usa `load_saved_model` da `wine_analysis.py`, ad esempio `load_saved_model(Path("outputs/models"), "RDA")`; il modello restituito espone `predict` e le altre API scikit-learn. Mantieni disponibile il progetto (in particolare `estimators.py`, che contiene l'implementazione RDA) quando ricarichi i modelli.

Gli artefatti Joblib usano la serializzazione basata su pickle: carica esclusivamente file generati da te o da una fonte attendibile, perché un file non attendibile può eseguire codice durante il caricamento. Per l'inferenza ONNX usa ONNX Runtime; l'input deve contenere le 13 feature nell'ordine indicato nel manifest. I test verificano il classificatore RDA, le metriche ricavate dalle matrici, i report per tutti i modelli, il salvataggio e ricaricamento delle pipeline, l'esportazione ONNX quantizzata/ottimizzata, le route Flask e la generazione dei file attesi.

## Limiti

Wine è un dataset piccolo e relativamente ben separabile; i risultati non sono una stima della prestazione su dati di produzione. Il confronto usa una singola divisione training/test e parametri fissi, non una validazione incrociata né una ricerca degli iperparametri. Le feature sono tutte numeriche, quindi la gestione di variabili categoriche non è necessaria per questo dataset. FDA è limitata a due dimensioni discriminanti per le tre classi.
