import json
import os
import random
import re
import time
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

OUTPUT_PATH = "data/human_paragraphs.jsonl"
TARGET_COUNT = 50  # Increase to 5000+ once tested
HEADERS = {"User-Agent": "AISlopDetectorProject/1.0 (learning project)"}


def clean_text(text: str) -> str:
    # Remove citation brackets like [1], [23] and extra whitespace
    text = re.sub(r"\[\d+\]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def fetch_random_paragraphs() -> list[str]:
    url = "https://en.wikipedia.org/wiki/Special:Random"
    resp = requests.get(url, headers=HEADERS, timeout=10)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    paragraphs = []

    for p in soup.select("div.mw-parser-output > p"):
        text = clean_text(p.get_text())
        # Keep substantial paragraphs (40 to 250 words)
        word_count = len(text.split())
        if 40 <= word_count <= 250:
            paragraphs.append(text)

    # Pick up to 2 random paragraphs per page to keep topics diverse
    return random.sample(paragraphs, min(2, len(paragraphs)))


def main():
    os.makedirs("data", exist_ok=True)
    collected = 0

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f, tqdm(total=TARGET_COUNT) as pbar:
        while collected < TARGET_COUNT:
            try:
                paras = fetch_random_paragraphs()
                for text in paras:
                    if collected >= TARGET_COUNT:
                        break
                    record = {"id": collected, "human_text": text}
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    collected += 1
                    pbar.update(1)
                time.sleep(0.2)  # Be polite to Wikipedia's servers
            except Exception as e:
                print(f"Skipping page due to error: {e}")

    print(f"Saved {collected} human paragraphs to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
