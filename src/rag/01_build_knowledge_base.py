import json
import re
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

DOCS_DIR = Path("data/rag_docs")
INDEX_DIR = Path("data/rag_index")

BUILTIN_DOCS = {
    "01_trenord_condizioni_trasporto.md": """# Condizioni Generali di Trasporto Trenord — Titoli di Viaggio, Convalida e Circolazione

## 1. Validità e Convalida dei Titoli di Viaggio
I biglietti ferroviari di corsa semplice Trenord acquistati su supporto cartaceo devono essere obbligatoriamente convalidati prima della salita a bordo tramite le apposite validatrici in stazione. I biglietti digitali acquistati online o tramite App Trenord hanno validità vincolata al giorno e, ove previsto (biglietti a fascia oraria o treno specifico), alla finestra temporale selezionata.
In caso di guasto delle validatrici in stazione, il viaggiatore è tenuto a presentarsi spontaneamente al personale di bordo all'atto della salita per la regolarizzazione senza sovrapprezzo.

## 2. Modifica dell'Itinerario e Utilizzo di Altri Treni per Perturbazioni
Qualora, a causa di ritardi, soppressioni o interruzioni di linea imputabili all'impresa ferroviaria o al gestore dell'infrastruttura (RFI / Ferrovienord), il viaggiatore non possa proseguire il viaggio secondo l'itinerario originario o perda una coincidenza garantita, Trenord autorizza l'utilizzo di treni alternativi della stessa impresa (anche di categoria superiore regionale/RegioExpress) senza pagamento di alcuna differenza tariffaria, nonché l'eventuale rientro gratuito alla stazione di partenza.

## 3. Trasporto Bagagli, Biciclette e Animali
Il trasporto del bagaglio a mano è gratuito purché collocato negli appositi spazi senza arrecare intralcio. Le biciclette pieghevoli chiuse sono ammesse gratuitamente su tutti i treni Trenord; le biciclette tradizionali sono ammesse nei limiti dei posti attrezzati disponibili, previo acquisto del supplemento bici giornaliero ove richiesto dalla tariffa regionale STIBM o Trenord.
""",
    "02_indennizzi_rimborsi_ue_art.md": """# Diritti dei Passeggeri, Rimborsi e Indennizzi (Regolamento UE 2021/782 e Delibere ART)

## 1. Rinuncia al Viaggio e Rimborso Integrale (Ritardo >= 60 minuti o Soppressione)
Ai sensi dell'art. 18 del Regolamento (UE) 2021/782 e delle Condizioni di Trasporto, quando si prevede ragionevolmente che l'arrivo alla destinazione finale subisca un ritardo pari o superiore a 60 minuti rispetto all'orario previsto dal contratto di trasporto, oppure in caso di soppressione del treno, il passeggero ha diritto di scegliere immediatamente tra:
- Il rimborso integrale del biglietto alle condizioni alle quali è stato acquistato, per la parte o le parti di viaggio non effettuate e per le parti già effettuate se il viaggio non risulta più utile ai fini del programma originario, oltre al ritorno gratuito al punto di partenza non appena possibile;
- La prosecuzione del viaggio o il reinstradamento verso la destinazione finale a condizioni di trasporto equivalenti, non appena possibile o in una data successiva a scelta del passeggero.

## 2. Indennizzo per Ritardo all'Arrivo su Biglietti Singoli (25% e 50%)
Senza perdere il diritto al trasporto, il passeggero che subisce un ritardo tra il luogo di partenza e il luogo di destinazione finale indicato sul biglietto ha diritto a un indennizzo minimo pari a:
- **25% del prezzo del biglietto** per un ritardo compreso tra **60 e 119 minuti**;
- **50% del prezzo del biglietto** per un ritardo pari o superiore a **120 minuti**.
L'indennizzo è corrisposto entro un mese dalla presentazione della domanda. Non sono corrisposti indennizzi di importo inferiore alla soglia minima di **4,00 euro**.

## 3. Indennizzo Mensile per Titolari di Abbonamento (Bonus / Indennizzo ART)
Ai sensi della Delibera ART n. 106/2018 e della normativa regionale lombarda, i titolari di abbonamento mensile o annuale Trenord / IO VIAGGIO hanno diritto a un indennizzo automatico o su richiesta qualora, nel mese di riferimento e sulla direttrice/tratta indicata nell'abbonamento, la percentuale di treni soppressi o con ritardo superiore a 15 minuti superi la soglia contrattuale di affidabilità stabilita dal Contratto di Servizio con Regione Lombardia. L'indennizzo per abbonamento è pari ad almeno il 10% del valore mensile dell'abbonamento (o 30% per abbonamenti ferroviari Trenord a tariffa regionale al superamento dell'indice di inaffidabilità della direttrice).

## 4. Cause di Forza Maggiore ed Esclusioni (Art. 19 Reg. UE 2021/782)
Il passeggero non ha diritto all'indennizzo per ritardo se è stato informato del ritardo prima dell'acquisto del biglietto oppure se l'impresa ferroviaria dimostra che il ritardo, la perdita della coincidenza o la soppressione sono stati causati direttamente da:
- Circostanze straordinarie non connesso con l'esercizio ferroviario (es. condizioni meteorologiche estreme, gravi catastrofi naturali);
- Comportamento di terzi che l'impresa non poteva evitare (es. persone sui binari, investimento, furto di cavi, emergenze a bordo);
- Colpa del passeggero.
Nota: Gli scioperi del personale dell'impresa ferroviaria NON costituiscono causa di esonero dall'indennizzo.
""",
    "03_scioperi_fasce_garanzia_assistenza.md": """# Scioperi, Fasce di Garanzia e Assistenza ai Viaggiatori in Lombardia

## 1. Fasce Orarie di Garanzia nei Giorni Feriali
In caso di sciopero del personale ferroviario (Trenord, RFI o Trenitalia) proclamato nei giorni feriali (dal lunedì al venerdì), sono garantiti i servizi minimi essenziali nelle seguenti fasce orarie:
- **Fascia mattutina:** dalle ore **06:00 alle ore 09:00**;
- **Fascia serale:** dalle ore **18:00 alle ore 21:00**.
Viaggiano regolarmente i treni inclusi nell'elenco ufficiale dei treni garantiti pubblicato da Trenord con partenza prevista dall'origine all'interno delle fasce 06:00–09:00 e 18:00–21:00. Nei giorni festivi e domenicali, per gli scioperi nazionali o regionali del trasporto regionale, non sono previste fasce orarie di garanzia ma solo eventuali servizi minimi espressamente indicati nei comunicati ufficiali.

## 2. Collegamenti Aeroportuali Malpensa Express durante gli Scioperi
In caso di sciopero che coinvolga il personale Trenord, i collegamenti aeroportuali **Malpensa Express** (Milano Cadorna / Milano Centrale / Milano Porta Garibaldi – Malpensa Aeroporto T1 e T2) possono essere sostituiti, qualora non effettuati su ferro, da autobus sostitutivi senza fermate intermedie tra Milano Cadorna (Via Paleocapa 1) e Malpensa Aeroporto T1, nonché tra Stabio e Malpensa per i collegamenti transfrontalieri TILO S50.

## 3. Obblighi di Assistenza in Caso di Ritardo >= 60 Minuti
In caso di ritardo all'arrivo o alla partenza superiore a 60 minuti (anche in presenza di cause di forza maggiore), l'impresa ferroviaria e il gestore della stazione devono offrire gratuitamente ai passeggeri:
- Pasti e bevande in quantità ragionevole in funzione dei tempi di attesa, se disponibili sul treno o in stazione o ragionevolmente fornibili;
- Sistemazione in albergo o altro alloggio e trasporto tra la stazione e il luogo di sistemazione qualora risulti necessario un soggiorno di una o più notti;
- Trasporto alternativo dal treno bloccato in linea fino alla stazione, a un punto di partenza alternativo o alla destinazione finale del servizio.
""",
    "04_metodologia_dataset_rete_lombarda.md": """# Documentazione Tecnica Dataset e Modelli Analitici — Lombardy Rail Delays

## 1. Perimetro Temporale e Fonti Dati
Il database analitico (`lombardy_rail.duckdb`) copre **382 giorni** dal **1° novembre 2025 al 17 novembre 2026**, integrando:
- Orario programmato GTFS ufficiale Trenord (60 direttrici commerciali, 494 fermate di rete);
- Rilevazioni reali TrainStats (`1.448.525 corse` con transito in Lombardia, `18.268.372 eventi fermata`);
- Comunicato infomobilità RFI e Trenitalia (`7.326 avvisi unici`, di cui `2.782 rilevanti per la Lombardia`).
Sono documentati due giorni con gap di raccolta dati (`has_data_gap = TRUE`): `2026-06-28` (archivio sorgente corrotto) e `2026-07-07` (file giornaliero mancante), sistematicamente esclusi dalle stime causali.

## 2. Definizioni Operative
- **Soglia di puntualità:** Una corsa o fermata è considerata regolare se il ritardo è $\le 5\text{ minuti}$ (`arr_delay_min <= 5`), e in ritardo (`delayed`) se $> 5\text{ minuti}$.
- **Propagazione su arco ($u \to v$):** $\Delta d = d_{\text{arr}}(v) - d_{\text{dep}}(u)$. Misura l'amplificazione o l'assorbimento del ritardo lungo la tratta tra due fermate consecutive.
- **Impatto Olimpiadi Milano Cortina 2026:** Valutato tramite modello *Difference-in-Differences (DiD)* con errori standard robusti HC3 confrontando i corridoi olimpici (direttrici Valtellina verso Colico/Sondrio/Tirano e collegamenti Malpensa Express) rispetto ai corridoi pendolari di controllo nei periodi Pre-Olimpiadi, Olimpiadi (`2026-02-06` – `2026-02-22`), Paralimpiadi (`2026-03-06` – `2026-03-15`) e Post-Olimpiadi.
- **Survival Analysis (Kaplan-Meier e Cox PH):** Modella il numero di fermate consecutive necessarie affinché un treno con ritardo iniziale $\ge 10\text{ min}$ rientri sotto la soglia di puntualità ($\le 5\text{ min}$), trattando come *right-censored* le corse che terminano la corsa o vengono soppresse ancora in ritardo.
"""
}


def chunk_markdown(text: str, source_name: str, max_chars: int = 750, overlap: int = 120):
    sections = re.split(r"(?m)^##\s+", text)
    doc_title_match = re.search(r"(?m)^#\s+(.+)$", sections[0])
    doc_title = doc_title_match.group(1).strip() if doc_title_match else source_name

    chunks = []
    for sec in sections:
        lines = [l.strip() for l in sec.strip().splitlines() if l.strip()]
        if not lines:
            continue
        if lines[0].startswith("# "):
            sec_title = "Introduzione"
            body = "\n".join(lines[1:])
        else:
            sec_title = lines[0]
            body = "\n".join(lines[1:])
        if not body:
            continue

        start = 0
        while start < len(body):
            end = min(len(body), start + max_chars)
            if end < len(body):
                nl = body.rfind("\n", start + max_chars // 2, end)
                sp = body.rfind(" ", start + max_chars // 2, end)
                cut = nl if nl != -1 else (sp if sp != -1 else end)
                end = cut
            piece = body[start:end].strip()
            if piece:
                chunks.append({
                    "source": source_name,
                    "doc_title": doc_title,
                    "section": sec_title,
                    "text": piece,
                    "search_text": f"{doc_title} | {sec_title}\n{piece}",
                })
            if end >= len(body):
                break
            start = max(start + 1, end - overlap)
    return chunks


def extract_pdf_text(pdf_path: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        if txt.strip():
            pages.append(f"## Pagina {i}\n{txt.strip()}")
    return f"# {pdf_path.stem}\n\n" + "\n\n".join(pages)


def main():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    for fname, content in BUILTIN_DOCS.items():
        p = DOCS_DIR / fname
        if not p.exists():
            p.write_text(content.strip() + "\n", encoding="utf-8")

    all_chunks = []
    for fpath in sorted(DOCS_DIR.iterdir()):
        if fpath.suffix.lower() in (".md", ".txt"):
            raw = fpath.read_text(encoding="utf-8", errors="ignore")
            all_chunks.extend(chunk_markdown(raw, fpath.name))
        elif fpath.suffix.lower() == ".pdf":
            raw = extract_pdf_text(fpath)
            all_chunks.extend(chunk_markdown(raw, fpath.name))

    df = pd.DataFrame(all_chunks)
    df.insert(0, "chunk_id", range(1, len(df) + 1))

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        max_features=15000,
    )
    matrix = vectorizer.fit_transform(df["search_text"].tolist())

    df.to_parquet(INDEX_DIR / "chunks.parquet", index=False)
    joblib.dump({"vectorizer": vectorizer, "matrix": matrix}, INDEX_DIR / "tfidf_index.joblib")

    print(f"Indicizzati {len(df)} chunk normativi da {df['source'].nunique()} documenti in {INDEX_DIR}.")

    # Test rapido retrieval
    q = "indennizzo ritardo 60 minuti biglietto abbonamento trenord"
    q_vec = vectorizer.transform([q])
    scores = (matrix @ q_vec.T).toarray().ravel()
    top_idx = scores.argsort()[::-1][:3]
    print(f"\n=== TEST RETRIEVAL: '{q}' ===")
    for rank, idx in enumerate(top_idx, start=1):
        row = df.iloc[idx]
        print(f"  [{rank}] score={scores[idx]:.3f} | {row['source']} > {row['section']}")
        print(f"      {row['text'][:140].replace(chr(10), ' ')}...")


if __name__ == "__main__":
    main()
