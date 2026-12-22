# Campus Lost & Found Matcher

Describe a lost item to rank similar found-item reports from a fictional campus. Each result shows the words that contributed to its score, so you can see why it matched.

**Python · scikit-learn · Streamlit**

## Run the demo

From this folder, with Python 3.11 or later:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. In the browser, select **Try an example**, then switch between **TF-IDF** and **Keyword overlap** to compare the rankings.

## How it works

Keyword overlap scores each report by the number of distinct words it shares with the query. TF-IDF gives more weight to terms that appear in fewer reports and ranks by cosine similarity. Both methods index the title, description, and location. A report only appears if it shares an indexed word with the query.

## Evaluation

Run `python evaluate.py` to reproduce the results on 14 labeled queries against 10 fictional reports.

| Method | Correct first | Correct in top three |
| --- | ---: | ---: |
| Keyword overlap | 12/14 | 12/14 |
| TF-IDF | 12/14 | 12/14 |

Both methods achieved the same score on this small, hand-written set. Both missed “navy rain shade with timber grip” for a wooden-handle umbrella and “power adapter with a woven cord” for a laptop charger. Those examples show a limitation of word overlap when a query uses different vocabulary. The set illustrates behavior and is too small to estimate real campus performance.


## Automated tests

Run `python -m unittest -v` from this folder to verify ranking, explanatory terms, unknown and empty queries, and the published evaluation on the fixed fictional dataset.
