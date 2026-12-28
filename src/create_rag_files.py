import requests
from datetime import date
from pathlib import Path

OUT = Path("knowledge_base")
OUT.mkdir(exist_ok=True)

TITLES = [
   "Wool", "Silk", "Linen", "Hemp fiber", "Jute fiber"
]

def fetch(title):
    r = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query", "format": "json", "formatversion": 2,
            "prop": "extracts", "explaintext": 1, "redirects": 1,
            "titles": title,
        },
        headers={"User-Agent": "ISEP-student-project/1.0"},
        timeout=30,
    )
    page = r.json()["query"]["pages"][0]
    return page.get("title", title), page.get("extract", "")

for t in TITLES:
    title, text = fetch(t)
    if not text:
        print("missing:", t)
        continue
    header = (
        f"Title: {title}\n"
        f"Source: https://en.wikipedia.org/wiki/{title.replace(' ', '_')}\n"
        f"Retrieved: {date.today()}\n"
        f"License: CC BY-SA 4.0 (Wikipedia contributors)\n\n"
    )
    (OUT / f"{title.replace(' ', '_')}.txt").write_text(header + text, encoding="utf-8")
    print("saved:", title)