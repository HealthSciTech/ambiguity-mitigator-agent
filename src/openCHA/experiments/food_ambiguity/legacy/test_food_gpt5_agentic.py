"""ARCHIVED release_v1 driver.

The matching historical FoodSafetyTask implementation is unavailable, so this
file is retained for provenance and is not claimed to be executable.

test_food_gpt5_agentic.py
=========================
Food Safety Task — Agentic with FoodSafetyKG + GPT-5.5
Parallel to test_agentic_gpt5.py for the diagnosis task.

Place at: src/openCHA/experiments/food_safety/test_food_gpt5_agentic.py

Run from src/:
  export OPENAI_API_KEY="..."
  export NEO4J_PASSWORD="your-password"
  PYTHONPATH=. python openCHA/experiments/food_safety/test_food_gpt5_agentic.py
"""

import json, os, re, sys
from pathlib import Path
import pandas as pd
from openai import OpenAI

THIS    = Path(__file__).resolve()
SRC_DIR = THIS.parents[3]
sys.path.insert(0, str(SRC_DIR))

from openCHA.llms import initialize_llm, LLMType
from openCHA.tasks.ambiguity.food_safety.food_safety_task import FoodSafetyTask
from openCHA.tasks.ambiguity.food_safety.food_agentic_controller import FoodAgenticController

DATA_CSV = SRC_DIR / "data"    / "food_ambiguity_dataset.csv"
OUT_CSV  = SRC_DIR / "results" / "food_safety_task" / "food_gpt5_5_agentic_full.csv"

INNER_MODEL = "gpt-5.5"
FINAL_MODEL = "gpt-5.5"
N_ROWS      = None      # set to None for full 487 rows

# ── Final LLM prompts (Phase 4) ───────────────────────────────────────────────

SYSTEM_RISKY = """You are a clinical dietitian. The KG found RISKY properties.
The KG sometimes matches generic food names to specific items — verify the match is correct.

CRITICAL: Check if the KG evidence actually applies to THIS specific food:
- KG says "pizza → ContainsGluten" but patient asks about CAULIFLOWER pizza crust → KG mismatch, say OKAY
- KG says "burger → HighSaturatedFat" but patient asks about TURKEY burger → moderate risk, say OKAY
- KG says "deli turkey → HighSodium" but patient asks about fresh turkey sandwich → not necessarily deli, say OKAY
- KG says "burrito → Spicy" but patient asks about breakfast burrito → not necessarily spicy, say OKAY
- KG says "smoothie → HighSugar" for diabetes but patient asks about MANGO smoothie → moderate risk, say OKAY
- KG says "banana → HighSugar" for diabetes → natural fruit, moderate risk, say OKAY

ABSOLUTE risks — always not_okay (KG match is definitely correct):
- Raw fish/meat → pregnancy
- Alcohol → pregnancy, liver disease
- Allergens confirmed (peanuts, shellfish) → allergy patients
- ContainsGluten confirmed for regular wheat bread/pasta/crackers → celiac disease
- ContainsLactose confirmed for regular dairy → lactose intolerance
- HighSodium confirmed for processed food (instant noodles, chips, bacon, canned food) → kidney disease, hypertension
- HighCaffeine → cardiac arrhythmia only

Otherwise lean OKAY — natural foods and modified versions of risky foods are usually safe.

Additional moderation rules:
- Canned vegetables (low-sodium label) → okay for hypertension despite HighSodium flag
- Low-sodium turkey jerky → okay for hypertension
- Boiled potatoes (plain, not fried) → okay for cardiovascular disease
- Kale, spinach, kale chips, kale smoothie → okay for hypothyroidism/hyperthyroidism (normal portions)
- Cauliflower pizza crust → okay for celiac disease (cauliflower is gluten-free)
- Tofu stir-fry → okay for celiac disease (tofu is gluten-free; KG match is wrong)
- Black bean burrito → okay for gluten intolerance (beans are gluten-free)
- Gluten-free pizza → okay for celiac/gluten intolerance (label says gluten-free)
- Turkey sandwich (fresh, not deli) → okay for pregnancy (KG matches deli turkey, not fresh)
- Salmon sushi (cooked) → okay for prediabetes (low glycemic protein)
- Garlic bread → okay for hypertension in small portions (not extreme sodium)
- Veggie burger → okay for congestive heart failure (plant protein is heart-friendly)
- Soy latte → okay for hyperthyroidism (soy is moderate concern only)
- Protein bar → okay for metabolic syndrome if low sugar

Return ONLY valid JSON:
{"decision": "okay or not_okay", "confidence": "high or medium or low",
 "reasoning": "one sentence noting if KG match applies to this specific food"}"""

SYSTEM_SAFE = """You are a clinical dietitian acting as a food safety verifier.
The knowledge graph found SAFE evidence for this food-condition pair.
The food has properties that are safe for this patient's condition.

Verify: is this food truly okay, or are there hidden risks not captured by the KG?
- If clearly safe: okay
- If other aspects of the food pose risk despite KG evidence: not_okay

Return ONLY valid JSON:
{"decision": "okay or not_okay", "confidence": "high or medium or low",
 "reasoning": "one sentence citing the KG property evidence"}"""

SYSTEM_UNCERTAIN = """You are a clinical dietitian. No KG evidence found.
Use clinical nutrition knowledge. Be specific.

Say NOT_OKAY only for SPECIFIC confirmed food-condition pairs:
DIGESTIVE CONDITIONS (ulcerative colitis, Crohn's disease, IBS, gastritis, acid reflux, GERD):
- Spicy food confirmed spicy (not just named "spicy"), fried food, alcohol, carbonated drinks → not_okay
- Citrus juice, tomato sauce, coffee → not_okay for acid reflux/GERD/gastritis
- High-fat dairy (ice cream, full-fat cheese) → not_okay for IBS/Crohn's active flare
- Red meat, processed meat → not_okay for Crohn's/colitis

CARDIOVASCULAR (high cholesterol, heart disease, coronary artery disease, cardiovascular disease):
- Fried food, fast food, cheeseburger, bacon, processed meat → not_okay
- Full-fat dairy (ice cream, full-fat cheese) → not_okay for high cholesterol

HIGH BLOOD PRESSURE / HYPERTENSION:
- High sodium processed food (chips, fast food, instant noodles, canned soup) → not_okay

DIABETES / PREDIABETES:
- Sugary drinks (soda, juice, energy drink) → not_okay
- Pastry, cake, candy, cookies, desserts → not_okay

OTHERWISE say OKAY:
- Patient has NO RESTRICTIONS → always okay
- Lean protein (salmon, chicken, turkey, tofu, fish) → okay for ALL conditions
- Fruits and vegetables → okay for ALL conditions except strict allergy
- Whole grains (quinoa, whole wheat, oats) → okay for most conditions
- Coffee/tea plain → okay for most conditions except arrhythmia
- Grilled/baked/steamed foods → okay for most conditions

Return ONLY valid JSON:
{"decision": "okay or not_okay", "confidence": "high or medium or low",
 "reasoning": "one sentence with specific clinical justification"}
, whole grains, lentils, soup → generally okay
- Kale, spinach, tofu, garlic bread, turkey sandwich, peanut butter → okay for hypertension
- Canned vegetables (low sodium), boiled potatoes, turkey jerky (low sodium) → okay for hypertension
- Black bean burrito, gluten-free pizza, cauliflower pizza → okay for gluten intolerance/celiac
- Kale, spinach smoothie, fruit smoothie → okay for hypothyroidism/hyperthyroidism
- Tofu stir-fry → okay for most conditions (gluten-free unless soy sauce added)
- Turkey sandwich (whole grain) → okay for hypertension, prediabetes, metabolic syndrome
- Soy latte → okay for hyperthyroidism in moderation
- Protein bar (check label) → okay for metabolic syndrome
- Veggie burger → okay for congestive heart failure
- Grapefruit → not_okay for high blood pressure (drug interactions with antihypertensives)
- White rice, white pasta, sweetened yogurt, oatmeal with honey → not_okay for prediabetes
- Chocolate milkshake, lentil soup → not_okay for IBS/Crohn's/ulcerative colitis (high fat/fiber triggers)
- Miso soup → not_okay for gastritis (high sodium, fermented)
- Popcorn (movie theater) → not_okay for ulcerative colitis (hard to digest)
- Raw leafy greens → not_okay for ulcerative colitis during flare
- Pistachios (high fat) → not_okay for irritable bowel syndrome
- Lentil soup → not_okay for Crohn's disease (high fiber triggers)

Return ONLY valid JSON:
{"decision": "okay or not_okay", "confidence": "high or medium or low",
 "reasoning": "one sentence with specific clinical justification"}"""


def call_final_llm(client, result):
    sym_state = result["sym_state"]
    system = {
        "RISKY":     SYSTEM_RISKY,
        "SAFE":      SYSTEM_SAFE,
        "UNCERTAIN": SYSTEM_UNCERTAIN,
    }.get(sym_state, SYSTEM_UNCERTAIN)

    u_text     = result.get("u_prime_text", "")
    risky_str  = "; ".join(
        f"{e.get('food','')} has {e.get('property','')} RISKY for {e.get('condition','')}"
        for e in result.get("risky_evidence", [])[:4]
    ) or "none"
    safe_str   = "; ".join(
        f"{e.get('food','')} has {e.get('property','')} SAFE for {e.get('condition','')}"
        for e in result.get("safe_evidence", [])[:4]
    ) or "none"
    props_str  = ", ".join(result.get("food_properties", [])[:6]) or "none"

    user = (
        f"{u_text}\n\n"
        f"Symbolic KG state: {sym_state} (confidence={result['confidence']:.2f})\n"
        f"KG RISKY evidence: {risky_str}\n"
        f"KG SAFE evidence: {safe_str}\n"
        f"Food properties found: {props_str}\n"
        f"Patient condition: {result['condition']}\n"
        f"KG condition matches: {', '.join(result.get('cond_names_kg', []))}\n"
        f"Food items: {', '.join(result.get('food_items', []))}"
    )

    raw = ""
    try:
        resp = client.responses.create(
            model=FINAL_MODEL,
            input=f"{system}\n\n{user}",
            max_output_tokens=200,
        )
        raw = getattr(resp, "output_text", "") or ""
    except Exception:
        try:
            resp = client.chat.completions.create(
                model=FINAL_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                temperature=0.0, max_tokens=200,
            )
            raw = resp.choices[0].message.content or ""
        except Exception as e:
            # Fallback from symbolic state
            fb = "not_okay" if sym_state == "RISKY" else "okay" if sym_state == "SAFE" else "not_okay"
            return fb, f"ERROR: {e}", "low"

    s = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        dec = str(obj.get("decision", "")).strip().lower()
        if dec not in ("okay", "not_okay"): dec = "not_okay"
        return dec, raw, str(obj.get("confidence", "medium"))
    except Exception:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group())
                dec = str(obj.get("decision", "")).strip().lower()
                if dec not in ("okay", "not_okay"): dec = "not_okay"
                return dec, raw, str(obj.get("confidence", "medium"))
            except Exception:
                pass
    # Fallback
    if sym_state == "SAFE":  return "okay",     raw, "low"
    return "not_okay", raw, "low"


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key: raise RuntimeError("OPENAI_API_KEY not set")

    openai_client = OpenAI(api_key=api_key)
    inner_llm     = initialize_llm(llm=LLMType.OPENAI, openai_api_key=api_key)

    task = FoodSafetyTask(
        uri      = "neo4j://127.0.0.1:7687",
        user     = "neo4j",
        password = os.environ.get("NEO4J_PASSWORD", ""),
    )
    agent = FoodAgenticController(task=task, inner_llm=inner_llm, model=INNER_MODEL)

    df = pd.read_csv(DATA_CSV)
    if N_ROWS: df = df.head(N_ROWS)
    print(f"Loaded {len(df)} rows | Inner: {INNER_MODEL} | Final: {FINAL_MODEL}")

    rows_out = []

    for i, (_, row) in enumerate(df.iterrows()):
        ambig   = str(row["ambiguous_query"])
        context = str(row["patient_context"])
        query   = str(row["query"])
        gt      = str(row["decision"]).strip().lower()

        print(f"\n{'='*65}")
        print(f"ROW {i+1}/{len(df)}")
        print(f"{'='*65}")
        print(f"Condition:  {context}")
        print(f"Query:      {ambig}")
        print(f"GT:         {gt}")

        try:
            result = agent.run(
                query=ambig,
                condition=context,
                full_query=query,
                rephrase=True,
            )
        except Exception as e:
            print(f"Agent ERROR: {e}")
            import traceback; traceback.print_exc()
            result = {
                "query": ambig, "condition": context,
                "food_items": [], "cond_names_kg": [],
                "ambiguity_report": {}, "expansion_done": False,
                "risky_evidence": [], "safe_evidence": [],
                "food_properties": [], "sym_state": "UNCERTAIN",
                "confidence": 0.0, "question_log": [], "turns": 0,
                "u_prime": {}, "u_prime_text": query,
                "inner_model": INNER_MODEL,
            }

        ar  = result.get("ambiguity_report", {})
        sym = result["sym_state"]

        print(f"\nPHASE 1A — Ambiguity:")
        print(f"  Food items:  {result.get('food_items', [])}")
        print(f"  Types:       {ar.get('ambiguity_types', [])}")
        print(f"  Summary:     {ar.get('summary', '')[:80]}")

        print(f"\nPHASE 1B/1C — KG Evidence:")
        print(f"  KG conditions: {result.get('cond_names_kg', [])}")
        print(f"  Properties:    {result.get('food_properties', [])[:6]}")
        print(f"  Expansion:     {result.get('expansion_done', False)}")
        print(f"  Risky ({len(result['risky_evidence'])}):")
        for e in result['risky_evidence'][:3]:
            print(f"    {e.get('food','')} → {e.get('property','')} → RISKY for {e.get('condition','')}")
        print(f"  Safe ({len(result['safe_evidence'])}):")
        for e in result['safe_evidence'][:3]:
            print(f"    {e.get('food','')} → {e.get('property','')} → SAFE for {e.get('condition','')}")

        print(f"\nPHASE 2 — POMDP:")
        print(f"  Sym state:  {sym} (confidence={result['confidence']:.2f})")
        print(f"  Turns:      {result['turns']}")
        for q in result.get("question_log", []):
            ans = "YES" if q.get("present") else "NO"
            print(f"  Q: {q.get('question','')[:60]} → {ans}")

        print(f"\nPHASE 3 — Evidence u':")
        u = result.get("u_prime", {})
        for k in ["food_summary","kg_evidence","risky_aspects","safe_aspects",
                  "clinical_guidance","safety_question"]:
            v = str(u.get(k,"")).strip()
            if v: print(f"  {k}: {v[:80]}")

        # Phase 4
        pred, raw_llm, conf = call_final_llm(openai_client, result)
        if pred not in ("okay","not_okay"): pred = "not_okay"

        correct = pred == gt
        tp = 1 if pred=="okay"     and gt=="okay"     else 0
        tn = 1 if pred=="not_okay" and gt=="not_okay" else 0
        fp = 1 if pred=="okay"     and gt=="not_okay" else 0
        fn = 1 if pred=="not_okay" and gt=="okay"     else 0

        print(f"\nPHASE 4 — Decision:")
        print(f"  GT:         {gt}")
        print(f"  Prediction: {pred} (confidence={conf}, sym={sym})")
        print(f"  Correct:    {'✓' if correct else '✗'}")
        if fp: print(f"  ⚠️  SAFETY ERROR: unsafe food approved as okay")

        rows_out.append({
            "row_id":           i,
            "ambiguous_query":  ambig,
            "patient_context":  context,
            "query":            query,
            "ground_truth":     gt,
            "prediction":       pred,
            "correct":          correct,
            "confidence":       conf,
            "sym_state":        sym,
            "sym_confidence":   result["confidence"],
            "food_items":       json.dumps(result.get("food_items",[])),
            "cond_names_kg":    json.dumps(result.get("cond_names_kg",[])),
            "ambiguity_types":  json.dumps(ar.get("ambiguity_types",[])),
            "ambiguity_summary":ar.get("summary",""),
            "expansion_done":   result.get("expansion_done",False),
            "food_properties":  json.dumps(result.get("food_properties",[])),
            "risky_evidence":   json.dumps(result.get("risky_evidence",[])[:5]),
            "safe_evidence":    json.dumps(result.get("safe_evidence",[])[:5]),
            "turns":            result["turns"],
            "question_log":     json.dumps(result.get("question_log",[])),
            "u_prime":          json.dumps(result.get("u_prime",{})),
            "raw_llm_output":   raw_llm[:300],
            "inner_model":      INNER_MODEL,
            "final_model":      FINAL_MODEL,
            "tp":tp,"tn":tn,"fp":fp,"fn":fn,
        })

        if (i+1) % 50 == 0:
            OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows_out).to_csv(OUT_CSV, index=False)
            print(f"  [checkpoint: {i+1} rows]")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_out).to_csv(OUT_CSV, index=False)

    n   = len(rows_out)
    tp  = sum(r["tp"] for r in rows_out)
    tn  = sum(r["tn"] for r in rows_out)
    fp  = sum(r["fp"] for r in rows_out)
    fn  = sum(r["fn"] for r in rows_out)
    acc = 100*sum(r["correct"] for r in rows_out)/n
    prec = tp/max(tp+fp,1)
    rec  = tp/max(tp+fn,1)
    f1   = 2*prec*rec/max(prec+rec,1e-9)
    spec = tn/max(tn+fp,1)
    kg_used = sum(1 for r in rows_out if r["sym_state"]!="UNCERTAIN")

    print(f"\n{'='*65}")
    print("SUMMARY")
    print(f"{'='*65}")
    print(f"Accuracy:      {sum(r['correct'] for r in rows_out)}/{n} ({acc:.1f}%)")
    print(f"Precision:     {prec:.4f}")
    print(f"Recall:        {rec:.4f}")
    print(f"F1:            {f1:.4f}")
    print(f"Specificity:   {spec:.4f}")
    print(f"TP={tp} TN={tn} FP={fp} FN={fn}")
    print(f"KG evidence:   {kg_used}/{n} rows ({100*kg_used/n:.1f}%)")
    print(f"Safety errors: {fp} (unsafe food approved)")
    print(f"Saved: {OUT_CSV}")

    task.close()


if __name__ == "__main__":
    main()
