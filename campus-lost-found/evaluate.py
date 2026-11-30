"""Compare retrieval methods on a fixed set of fictional example queries."""

from matcher import Matcher

CASES = [
    ("black folding umbrella wooden handle", "f01"),
    ("black umbrella with a red strap", "f02"),
    ("silver steel bottle with hiking sticker", "f03"),
    ("silver bottle blue sleeve engineering", "f04"),
    ("white wireless earbuds case purple cover", "f05"),
    ("white charging case yellow keyring", "f06"),
    ("blue spiral notebook triangle", "f07"),
    ("calculus notebook blue spiral fox", "f08"),
    ("laptop charger braided cable", "f09"),
    ("laptop charger orange tape", "f10"),
    ("navy rain shade with timber grip", "f01"),
    ("power adapter with a woven cord", "f09"),
    ("wooden folding umbrella red strap", "f02"),
    ("umbrella black strap handle library", "f01"),
]


def evaluate(method):
    matcher = Matcher(method)
    ranks = []
    for query, expected in CASES:
        matches = matcher.search(query, limit=3)
        ranks.append(next(
            (rank for rank, match in enumerate(matches, start=1) if match["id"] == expected),
            0,
        ))
    top_one = ranks.count(1)
    top_three = sum(rank > 0 for rank in ranks)
    return top_one, top_three


if __name__ == "__main__":
    for method in ("keyword", "tfidf"):
        top_one, top_three = evaluate(method)
        print(f"{method}: top-1 {top_one}/{len(CASES)}, top-3 {top_three}/{len(CASES)}")
