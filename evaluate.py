#!/usr/bin/env python3
import argparse
import base64
import csv
import os
import re
import time
import requests


API_KEY_FILE = "api.key"


# -----------------------------
# Load API Key
# -----------------------------
def load_api_key(path: str = API_KEY_FILE) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


# -----------------------------
# Convert image to Base64
# -----------------------------
def image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# -----------------------------
# Label normalization
# -----------------------------
def canonical_label(s: str):
    s = (s or "").strip().lower()
    if not s:
        return ("text", "")

    if s in ("yes", "no"):
        return ("yn", s)

    m = re.search(r"-?\d+(\.\d+)?", s)
    if m:
        token = m.group(0)
        try:
            return ("num", float(token)) if "." in token else ("num", int(token))
        except:
            pass

    return ("text", s)


def labels_match(gt: str, pred: str) -> bool:
    k1, v1 = canonical_label(gt)
    k2, v2 = canonical_label(pred)

    if k1 == "num" and k2 == "num":
        return v1 == v2
    if k1 == "yn" and k2 == "yn":
        return v1 == v2
    return v1 == v2


# -----------------------------
# Query OpenRouter
# -----------------------------
def ask_openrouter_image(model: str, image_path: str, question: str, api_key: str):
    img_b64 = image_to_base64(image_path)

    SYSTEM_PROMPT = (
        "You are a strict vision evaluation model.\n"
        "You must output ONLY:\n"
        "- 'yes' or 'no' for yes/no questions, OR\n"
        "- a bare number for numeric questions.\n"
        "No punctuation. No extra words. No explanations.\n"
        "If unsure, guess but follow format EXACTLY."
    )

    url = "https://openrouter.ai/api/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "http://localhost",   # required placeholder
        "X-Title": "VisionEval"               # optional metadata
    }

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {
                        "type": "image",
                        "image_url": f"data:image/jpeg;base64,{img_b64}"
                    }
                ],
            },
        ],
        "max_tokens": 512,
    }

    r = requests.post(url, json=payload, headers=headers)
    if r.status_code != 200:
        raise RuntimeError(f"OpenRouter API Error: {r.status_code} - {r.text}")

    data = r.json()

    try:
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        raise RuntimeError(f"Invalid response format: {data}") from e


# -----------------------------
# Main Evaluation Loop
# -----------------------------
def run_eval(csv_path, images_dir, output_csv, model, sleep_seconds=0.0, max_rows=None):
    api_key = load_api_key()

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    required = {"Image_name", "Question", "Answer"}
    if not required.issubset(rows[0].keys()):
        raise ValueError(f"CSV must contain columns: {required}")

    results = []
    num_total = 0
    num_correct = 0

    for idx, row in enumerate(rows):
        if max_rows and idx >= max_rows:
            break

        image_name = row["Image_name"]
        question = row["Question"]
        gt = row["Answer"]

        image_path = os.path.join(images_dir, image_name)

        if not os.path.exists(image_path):
            row.update({"model_answer": "", "correct": "", "error": "image not found"})
            results.append(row)
            continue

        print(f"[{idx+1}/{len(rows)}] {image_name} – asking OpenRouter...")

        try:
            pred = ask_openrouter_image(model, image_path, question, api_key)
            correct = labels_match(gt, pred)

            num_total += 1
            if correct:
                num_correct += 1

            row.update({"model_answer": pred, "correct": int(correct), "error": ""})

        except Exception as e:
            row.update({"model_answer": "", "correct": "", "error": str(e)})

        results.append(row)

        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    # Write results
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    if num_total > 0:
        acc = num_correct / num_total * 100.0
        print(f"\nDone. Evaluated {num_total} samples.")
        print(f"Accuracy = {num_correct}/{num_total} = {acc:.2f}%")
        print(f"Saved results to: {output_csv}")
    else:
        print("No successful evaluations!")


def main():
    parser = argparse.ArgumentParser("OpenRouter Vision Evaluation")
    parser.add_argument("--csv", default="/home/ansh/VADAR/annotations_fit.csv")
    parser.add_argument("--images-dir", default="/home/ansh/VADAR/fit_data")
    parser.add_argument("--output-csv", default="openrouter_eval_results_claude.csv")
    parser.add_argument("--model", default="anthropic/claude-opus-4.5")  
    parser.add_argument("--sleep", type=float, default=0)
    parser.add_argument("--max-rows", type=int, default=None)

    args = parser.parse_args()

    run_eval(
        csv_path=args.csv,
        images_dir=args.images_dir,
        output_csv=args.output_csv,
        model=args.model,
        sleep_seconds=args.sleep,
        max_rows=args.max_rows,
    )


if __name__ == "__main__":
    main()
