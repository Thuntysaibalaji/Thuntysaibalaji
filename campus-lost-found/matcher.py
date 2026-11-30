"""Rank fictional found-item reports by the words they share with a query."""

import json
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

REPORTS = json.loads(Path(__file__).with_name("reports.json").read_text(encoding="utf-8"))
DOCUMENTS = [
    " ".join(report[field] for field in ("title", "description", "location"))
    for report in REPORTS
]


class Matcher:
    def __init__(self, method="tfidf"):
        self.vectorizer = {
            "tfidf": TfidfVectorizer(stop_words="english"),
            "keyword": CountVectorizer(binary=True, stop_words="english"),
        }[method]
        self.index = self.vectorizer.fit_transform(DOCUMENTS)
        self.terms = self.vectorizer.get_feature_names_out()

    def search(self, query, limit=5):
        query_vector = self.vectorizer.transform([query])
        scores = (self.index @ query_vector.T).toarray().ravel()
        # Python's stable sort preserves report order for equal scores.
        ranked = sorted(range(len(REPORTS)), key=lambda row: -scores[row])
        results = []
        for row in ranked[:limit]:
            if scores[row] <= 0:
                break
            contributions = self.index[row].multiply(query_vector).tocoo()
            terms = sorted(
                zip(contributions.col, contributions.data),
                key=lambda item: (-item[1], self.terms[item[0]]),
            )
            results.append({
                **REPORTS[row],
                "score": float(scores[row]),
                "terms": [str(self.terms[index]) for index, _ in terms],
            })
        return results
