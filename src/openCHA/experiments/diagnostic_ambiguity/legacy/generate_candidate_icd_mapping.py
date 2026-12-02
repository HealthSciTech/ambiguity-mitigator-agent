"""Generate development-time candidate ICD/category mappings with an LLM.

This script normalizes varied diagnosis strings to candidate assignments. Its
raw output is not the evaluation authority without the subsequent UMLS 2025AA
and author checks documented for the frozen release. The evaluator reads only
the frozen lookup under 'src/openCHA/data/symptom_diagnosis/'.

Resolve each unique diagnosis name to ONE canonical (category, icd10_code) pair.

Why this exists: the two pipelines that already produced ICD10/category labels
disagreed on ~47% of rows for the SAME diagnosis. This script resolves each
unique name exactly ONCE and caches the result, so every file that references
"Acute viral pharyngitis" -- as ground truth or as a prediction -- gets the
identical code, everywhere.

Usage:
    export ANTHROPIC_API_KEY=...      # if using --provider claude
    export OPENAI_API_KEY=...         # if using --provider gpt
    export OPENROUTER_API_KEY=...     # if using --provider openrouter

    python3 resolve_icd_category.py \
        --input unique_diagnosis_names.csv \
        --output diagnosis_lookup.csv \
        --provider claude \
        --model claude-opus-4-8 \
        --workers 8

Resumable: progress is checkpointed to <output>.cache.jsonl after every
resolved name, so if it's interrupted (rate limit, crash, ctrl-C) just
re-run the same command and it picks up where it left off.
"""

import argparse
import csv
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Fixed to match the taxonomy already used in your ground-truth category labels.
# Keeping this closed prevents the model from inventing new category names that
# won't match anything downstream.
ALLOWED_CATEGORIES = [
    "Upper Respiratory Infection",
    "Lower Respiratory",
    "Cardiovascular",
    "Urinary Tract",
    "Neurological/Psychiatric",
    "Endocrine/Metabolic",
    "Musculoskeletal",
    "Dermatological",
    "Haematological",
    "Dental",
    "Other",
]

ICD10_PATTERN = re.compile(r"^[A-Z][0-9]{2}(\.[0-9A-Z]{1,4})?$")

SYSTEM_PROMPT = f"""You are a clinical coding assistant. Given a diagnosis name, return the single
most standard/common ICD-10-CM code for that diagnosis, and classify it into exactly
one of these categories (use this exact spelling, no others):
{json.dumps(ALLOWED_CATEGORIES)}

Rules:
- If the diagnosis does not specify a causative organism or subtype, prefer the
  "unspecified" code in that ICD-10 family over a more specific one.
- Only use a "due to other specified organism" style code if a SPECIFIC named
  organism/cause is present in the diagnosis text (not just a broad class like "viral").
- Respond with ONLY a JSON object, no prose, no markdown fences:
  {{"icd10": "<code>", "category": "<one of the allowed categories>"}}
"""


def build_prompt(diagnosis_name: str) -> str:
    return f'Diagnosis: "{diagnosis_name}"'


def call_claude(diagnosis_name, model, api_key):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=model,
        max_tokens=200,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(diagnosis_name)}],
    )
    return resp.content[0].text


def call_openai_compatible(diagnosis_name, model, api_key, base_url=None):
    # Works for both native OpenAI and OpenRouter -- OpenRouter just needs base_url set.
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        max_tokens=200,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(diagnosis_name)},
        ],
    )
    return resp.choices[0].message.content


def parse_response(raw_text: str):
    """Extract {"icd10": ..., "category": ...} from the model's reply, tolerating stray text/fences."""
    text = raw_text.strip()
    # strip markdown fences if the model added them anyway
    text = re.sub(r"^```(json)?|```$", "", text, flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object found in response: {raw_text!r}")
    obj = json.loads(match.group(0))
    icd10 = str(obj["icd10"]).strip()
    category = str(obj["category"]).strip()
    if category not in ALLOWED_CATEGORIES:
        raise ValueError(f"category {category!r} not in allowed taxonomy")
    if not ICD10_PATTERN.match(icd10):
        raise ValueError(f"icd10 {icd10!r} doesn't look like a valid ICD-10-CM code")
    return icd10, category


def resolve_one(diagnosis_name, provider, model, api_key, base_url, max_retries=3):
    last_err = None
    for attempt in range(max_retries):
        try:
            if provider == "claude":
                raw = call_claude(diagnosis_name, model, api_key)
            else:  # gpt or openrouter -- both OpenAI-compatible
                raw = call_openai_compatible(diagnosis_name, model, api_key, base_url)
            icd10, category = parse_response(raw)
            return {"diagnosis_name": diagnosis_name, "icd10": icd10, "category": category, "error": ""}
        except Exception as e:
            last_err = str(e)
            time.sleep(1.5 * (attempt + 1))  # simple backoff
    return {"diagnosis_name": diagnosis_name, "icd10": "", "category": "", "error": last_err}


def load_cache(cache_path: Path):
    done = {}
    if cache_path.exists():
        with open(cache_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done[rec["diagnosis_name"]] = rec
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with a diagnosis_name column")
    ap.add_argument("--output", required=True, help="Where to write the final lookup CSV")
    ap.add_argument("--provider", choices=["claude", "gpt", "openrouter"], required=True)
    ap.add_argument("--model", required=True,
                     help="e.g. claude-opus-4-8 (claude) | gpt-5.5 (gpt) | anthropic/claude-opus-4.8 (openrouter)")
    ap.add_argument("--workers", type=int, default=6, help="concurrent requests")
    args = ap.parse_args()

    if args.provider == "claude":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        base_url = None
    elif args.provider == "gpt":
        api_key = os.environ.get("OPENAI_API_KEY")
        base_url = None
    else:  # openrouter
        api_key = os.environ.get("OPENROUTER_API_KEY")
        base_url = "https://openrouter.ai/api/v1"

    if not api_key:
        sys.exit(f"Missing API key env var for provider={args.provider}")

    names = []
    with open(args.input) as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["diagnosis_name"].strip()
            if name:
                names.append(name)
    names = sorted(set(names))
    print(f"{len(names)} unique diagnosis names to resolve")

    cache_path = Path(args.output + ".cache.jsonl")
    done = load_cache(cache_path)
    todo = [n for n in names if n not in done or done[n].get("error")]
    print(f"{len(names) - len(todo)} already resolved (cached), {len(todo)} remaining")

    cache_lock = threading.Lock()
    cache_file = open(cache_path, "a")

    def worker(name):
        result = resolve_one(name, args.provider, args.model, api_key, base_url)
        with cache_lock:
            cache_file.write(json.dumps(result) + "\n")
            cache_file.flush()
        return result

    if todo:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(worker, name): name for name in todo}
            completed = 0
            for fut in as_completed(futures):
                fut.result()
                completed += 1
                if completed % 50 == 0:
                    print(f"  resolved {completed}/{len(todo)}")

    cache_file.close()

    # Merge cache -> final output, re-reading so retried names use their latest cache entry
    final = load_cache(cache_path)
    n_errors = sum(1 for r in final.values() if r.get("error"))
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["diagnosis_name", "icd10", "category", "error"])
        writer.writeheader()
        for name in names:
            rec = final.get(name, {"diagnosis_name": name, "icd10": "", "category": "", "error": "not resolved"})
            writer.writerow(rec)

    print(f"wrote {args.output} -- {len(names)} names, {n_errors} still have errors after {ap.parse_args().__dict__.get('workers')} workers")
    if n_errors:
        print("Re-run the same command to retry only the failed/missing ones (cache makes this cheap).")


if __name__ == "__main__":
    main()
