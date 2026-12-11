import json
import os
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

INPUT_PATH = "data/human_paragraphs.jsonl"
OUTPUT_PATH = "data/dataset.jsonl"
MODEL = "gpt-5-nano"  # Swap to any cheap, fast model you have access to


def generate_ai_rewrite(human_text: str) -> str:
    # Pass 1: Extract key facts into a brief summary
    summary_resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Extract the key facts from the paragraph as concise bullet points."},
            {"role": "user", "content": human_text},
        ],
    )
    summary = summary_resp.choices[0].message.content

    # Pass 2: Write a fresh encyclopedic paragraph from the summary alone
    rewrite_resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Write a single, informative encyclopedic paragraph based only on these notes."},
            {"role": "user", "content": summary},
        ],
    )
    return rewrite_resp.choices[0].message.content.strip()


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as infile:
        rows = [json.loads(line) for line in infile]

    with open(OUTPUT_PATH, "w", encoding="utf-8") as outfile:
        for row in tqdm(rows, desc="Generating AI pairs"):
            try:
                ai_text = generate_ai_rewrite(row["human_text"])

                # Save as labeled training rows (0 = Human, 1 = AI)
                outfile.write(json.dumps({"text": row["human_text"], "label": 0}, ensure_ascii=False) + "\n")
                outfile.write(json.dumps({"text": ai_text, "label": 1}, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"Error on id {row['id']}: {e}")

    print(f"Finished! Labeled dataset saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
