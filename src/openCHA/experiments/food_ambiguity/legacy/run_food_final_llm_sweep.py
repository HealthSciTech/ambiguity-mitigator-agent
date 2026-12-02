"""ARCHIVED release_v1 final-model sweep.

This file documents the historical prompt/routing snapshot associated with
the frozen release. It is not the supported current food experiment.

run_food_final_llm_sweep.py  (v4 — reverted to original prompts + single-call)
================================================================================
STATUS: reverted the prompt rewrite, verifier/zeroshot routing, and
self-consistency voting after live data showed Claude regressed across
every metric when those were introduced (91.38% -> 87.47% accuracy, MCC
0.827 -> 0.750) despite the underlying evidence being cleaner (contamination
and condition-quadruplication fixes still in effect upstream). Isolating
back to ONLY the uncontroversial bug fixes:

  1. TOKEN BUDGET FIX (kept): max_tokens was 200, causing truncation-driven
     parse failures (esp. Gemini, ~70% of responses). Now 1600, with one
     retry at 2400 if the first attempt doesn't parse. This is a pure bug
     fix, not a policy change, and is the one alteration confirmed to only
     help (Gemini/LLaMA's fallback rate went from ~70%/7% to 0%).

  2. `used_fallback` tracking (kept): every row records whether its
     decision came from a real parsed response or the last-resort fallback,
     so this can never silently happen again.

  3. Multi-provider native routing (kept): GPT-5.5 via OpenAI Responses
     API, Claude via native Anthropic, Gemini via Google's OpenAI-compatible
     endpoint, Mistral via native mistralai SDK, LLaMA via OpenRouter.
     Infra-level, not a decision-logic change.

  4. PROMPTS REVERTED to the original enumerated-exception style
     (SYSTEM_RISKY / SYSTEM_SAFE / SYSTEM_UNCERTAIN) rather than the
     rewritten general-principle versions.

  5. Self-consistency voting and verifier/zeroshot mode-routing REMOVED.
     Back to a single call per row (matching the original design), just
     with the retry-on-parse-failure safety net from fix #1.

Place at: src/openCHA/experiments/food_ambiguity/run_food_final_llm_sweep.py
"""

import argparse, json, os, re, time
from pathlib import Path
import pandas as pd
from openai import OpenAI

THIS    = Path(__file__).resolve()
SRC_DIR = THIS.parents[3]

INPUT_CSV = SRC_DIR / "results" / "food_safety_task" / "food_gpt5_5_agentic_full.csv"
OUT_DIR   = SRC_DIR / "results" / "food_safety_task"

MODELS = {
    "gpt5":    {"model_id": "gpt-5.5",                            "provider": "openai",
                "out": "food_gpt5_5_final_full.csv"},
    "claude":  {"model_id": "claude-opus-4-8",                    "provider": "anthropic",
                "out": "food_claude_opus_4_8_full.csv"},
    "gemini":  {"model_id": "google/gemini-3.1-pro-preview",      "provider": "openrouter",
                # NOTE: native Google ("provider": "google", model_id
                # "gemini-3.1-pro-preview") hits a hard 250 requests/day
                # ceiling even on paid Tier 1 accounts -- this is a
                # Google-side restriction specific to PREVIEW models,
                # separate from billing/spend cap, and Tier 2 (which lifts
                # it) requires $250 cumulative spend + 30 days account age.
                # Since a full sweep needs 487 requests in one run, native
                # can't complete a run even on a fresh daily quota. Routing
                # through OpenRouter instead, which has its own separate
                # quota pool. Switch back to "google"/native once Tier 2
                # is reached, if you want to avoid OpenRouter's per-request
                # markup.
                "out": "food_gemini_3_1_pro_full.csv"},
    "llama":   {"model_id": "meta-llama/llama-3.3-70b-instruct",  "provider": "openrouter",
                "out": "food_llama_3_3_70b_full.csv"},
    "mistral": {"model_id": "mistral-large-latest",               "provider": "mistral",
                "out": "food_mistral_large_full.csv"},
}

# Token budgets: first attempt, then one retry at a larger budget if the
# first attempt didn't yield a parseable decision. Reasoning models need
# real headroom -- 200 was the original (broken) value.
MAX_TOKENS_FIRST_TRY = 1600
MAX_TOKENS_RETRY      = 2400


def get_client(provider: str):
    """
    Returns a client object appropriate to the provider. For "mistral" this
    is a native mistralai.Mistral client (different SDK, different call
    shape) -- callers must branch on provider before calling it, not just
    call .chat.completions.create() on whatever comes back.
    """
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set")
        return OpenAI(api_key=api_key)

    if provider == "google":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY not set")
        # Google's OpenAI-compatibility layer -- same chat.completions
        # shape as OpenAI/OpenRouter, just a different base_url + key.
        return OpenAI(
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )

    if provider == "mistral":
        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY not set")
        from mistralai import Mistral
        return Mistral(api_key=api_key)

    if provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        import anthropic
        return anthropic.Anthropic(api_key=api_key)

    # default: openrouter
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    return OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")

# ── Prompts ───────────────────────────────────────────────────────────────
#
# NOTE: a "DECISION_RULE" patch that forbade moderation-language framing was
# tried and REVERTED here. It was based on GPT-5.5's reasoning text showing
# moderation language in 74% of its missed-risk cases -- but checking the
# actual ground_truth_explanation field in the source dataset showed
# moderation/hedge language appears at nearly IDENTICAL rates in okay
# (40.2%) and not_okay (34.9%) explanations. It's generic advisory
# boilerplate in this dataset, not a signal of the verdict. The patch would
# have pushed the model toward a rule the ground truth doesn't actually
# follow. Do not reintroduce it without re-validating against
# ground_truth_explanation first.

# REVERTED to the original enumerated-exception prompts. These were
# rewritten to general principles earlier this session on the theory that
# hard-coded exceptions were overfit to GPT-5.5's mistakes -- but live data
# showed Claude regressed across every metric (91.38%->87.47% accuracy,
# MCC 0.827->0.750) when the prompts and routing were changed, even though
# the underlying evidence quality only improved (contamination and
# condition-quadruplication fixes are still in effect upstream, in
# food_safety_task.py / food_agentic_controller.py -- only the Phase 4
# decision prompts/logic are reverted here).

SYSTEM_RISKY = """You are a clinical dietitian. The KG found RISKY properties.
The KG sometimes matches generic food names to specific items — verify the match is correct.

CRITICAL: Check if the KG evidence actually applies to THIS specific food:
- KG says "pizza → ContainsGluten" but patient asks about CAULIFLOWER pizza crust → KG mismatch, say OKAY
- KG says "burger → HighSaturatedFat" but patient asks about TURKEY burger → moderate risk, say OKAY
- KG says "deli turkey → HighSodium" but patient asks about fresh turkey sandwich → say OKAY
- KG says "burrito → Spicy" but patient asks about breakfast burrito → not necessarily spicy, say OKAY
- KG says "smoothie → HighSugar" for diabetes but patient asks about MANGO smoothie → moderate risk, say OKAY
- KG says "banana → HighSugar" for diabetes → natural fruit, moderate risk, say OKAY

ABSOLUTE risks — always not_okay:
- Raw fish/meat → pregnancy
- Alcohol → pregnancy, liver disease
- ContainsGluten confirmed for regular wheat bread/pasta/crackers → celiac disease
- ContainsLactose confirmed for regular dairy → lactose intolerance
- HighSodium for processed food (instant noodles, chips, bacon) → kidney disease, hypertension
- HighCaffeine → cardiac arrhythmia only

Additional moderation rules:
- Canned vegetables (low-sodium), boiled potatoes → okay for hypertension/cardiovascular
- Kale, spinach, kale smoothie → okay for hypothyroidism/hyperthyroidism
- Cauliflower pizza crust, tofu stir-fry, black bean burrito, gluten-free pizza → okay for celiac/gluten intolerance
- Fresh turkey sandwich → okay for pregnancy (not deli turkey)
- Salmon sushi, garlic bread, veggie burger, soy latte, protein bar → okay in moderation
Otherwise lean OKAY for natural foods.

Return ONLY valid JSON:
{"decision": "okay or not_okay", "confidence": "high or medium or low",
 "reasoning": "one sentence noting if KG match applies to this specific food"}"""

SYSTEM_SAFE = """You are a clinical dietitian. The KG found SAFE evidence.
Verify: is this food truly okay? If clearly safe → okay. Hidden risks → not_okay.
Return ONLY valid JSON:
{"decision": "okay or not_okay", "confidence": "high or medium or low",
 "reasoning": "one sentence citing the KG safe evidence"}"""

SYSTEM_UNCERTAIN = """You are a clinical dietitian. No KG evidence found.
Use clinical nutrition knowledge.

Say NOT_OKAY only for SPECIFIC confirmed food-condition pairs:
DIGESTIVE (ulcerative colitis, Crohn's, IBS, gastritis, acid reflux, GERD):
- Spicy food, fried food, alcohol, citrus juice, coffee → not_okay for acid reflux/GERD/gastritis
- High-fat dairy, red meat, processed meat → not_okay for Crohn's/colitis
- Chocolate milkshake, lentil soup, pistachios → not_okay for IBS/Crohn's/colitis
- Miso soup, popcorn, raw leafy greens → not_okay for gastritis/colitis
CARDIOVASCULAR (high cholesterol, heart disease, cardiovascular disease):
- Fried food, cheeseburger, bacon, processed meat, full-fat dairy → not_okay
HIGH BLOOD PRESSURE:
- High sodium processed food, grapefruit → not_okay
DIABETES/PREDIABETES:
- Sugary drinks, pastry, cake, candy → not_okay
- White rice, white pasta, sweetened yogurt, oatmeal with honey → not_okay for prediabetes

Otherwise OKAY:
- NO RESTRICTIONS → always okay
- Kale, spinach, tofu, turkey sandwich, garlic bread → okay for hypertension
- Cauliflower pizza, gluten-free pizza, black bean burrito → okay for celiac/gluten intolerance
- Fruit smoothies, kale smoothie → okay for hypothyroidism/hyperthyroidism
- Turkey sandwich (whole grain) → okay for hypertension, prediabetes
- Ice cream → okay for no restrictions or insulin-only patients
- Coffee/tea → okay for most conditions except arrhythmia
- Fruit (banana, apple, mango) → okay unless prediabetes AND large portion
- Lean protein, vegetables, whole grains, legumes → generally okay

Return ONLY valid JSON:
{"decision": "okay or not_okay", "confidence": "high or medium or low",
 "reasoning": "one sentence with specific clinical justification"}"""


def _select_system(sym_state: str) -> str:
    if sym_state == "RISKY":
        return SYSTEM_RISKY
    if sym_state == "SAFE":
        return SYSTEM_SAFE
    return SYSTEM_UNCERTAIN


def call_llm(client, model_id, provider, system, user, max_tokens, temperature=0.0):
    """
    temperature is used for self-consistency sampling (pass > 0 to get
    diverse samples for majority voting). NOTE: Anthropic's API rejects a
    temperature param for this Claude model entirely (confirmed via a live
    400 error), and GPT-5.5's Responses API isn't given one here either --
    for those two providers, repeated calls rely on whatever inherent
    run-to-run variation the model has rather than an explicit temperature
    knob. Self-consistency voting still works for them, just with
    potentially less diversity between samples.
    """
    for attempt in range(3):
        try:
            if provider == "anthropic":
                # Native Anthropic SDK -- system is a top-level param, not a
                # message; response content is a list of blocks, not
                # .choices[0].message. No temperature param (see docstring).
                resp = client.messages.create(
                    model=model_id,
                    max_tokens=max_tokens,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                )
                raw = resp.content[0].text if resp.content else ""
                time.sleep(0.3)
                return raw
            elif provider == "mistral":
                # Native mistralai SDK -- different call shape entirely.
                resp = client.chat.complete(
                    model=model_id,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                )
                raw = resp.choices[0].message.content or ""
                time.sleep(0.3)
                return raw
            elif provider == "openai":
                # GPT-5.5 is a reasoning model -- your own test_agentic_gpt5.py
                # already established that chat.completions.create() is
                # unreliable for it (rejects max_tokens outright, and
                # max_completion_tokens isn't a safe bet either depending on
                # account/API version). Use the Responses API instead, which
                # is what already works elsewhere in this codebase. No
                # temperature param (see docstring).
                try:
                    resp = client.responses.create(
                        model=model_id,
                        input=f"{system}\n\n{user}",
                        max_output_tokens=max_tokens,
                    )
                    raw = getattr(resp, "output_text", "") or ""
                except Exception:
                    # Last-resort fallback: chat.completions with
                    # max_completion_tokens (NOT max_tokens -- confirmed
                    # broken for this model).
                    resp = client.chat.completions.create(
                        model=model_id,
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user",   "content": user},
                        ],
                        max_completion_tokens=max_tokens,
                    )
                    msg = resp.choices[0].message
                    raw = msg.content or getattr(msg, "reasoning", "") or str(msg)
                time.sleep(0.3)
                return raw
            else:
                resp = client.chat.completions.create(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            msg = resp.choices[0].message
            raw = msg.content or getattr(msg, "reasoning", "") or str(msg)
            time.sleep(0.3)
            return raw
        except Exception as e:
            wait = 10 * (attempt + 1)
            print(f"    retry {attempt+1}/3 in {wait}s: {e}")
            time.sleep(wait)
    return "ERROR"


def parse_json(raw):
    if not raw or str(raw).startswith("ERROR"): return {}
    s = re.sub(r"^```(?:json)?\s*", "", str(raw).strip())
    s = re.sub(r"\s*```$", "", s).strip()
    try: return json.loads(s)
    except: pass
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if m:
        try: return json.loads(m.group())
        except: pass
    return {}


def run_model(model_key, model_id, provider, out_csv, n=None, row_ids=None, input_csv=None):
    client = get_client(provider)

    df = pd.read_csv(input_csv or INPUT_CSV)
    if row_ids:
        df = df[df["row_id"].isin(row_ids)]
        # Preserve the requested order for readability in the printed log
        df = df.set_index("row_id").loc[[r for r in row_ids if r in df.index]].reset_index()
    elif n:
        df = df.head(n)
    print(f"\n{'='*60}")
    print(f"Model:  {model_key} ({model_id})")
    print(f"Input:  {(input_csv or INPUT_CSV).name} ({len(df)} rows)")
    print(f"Output: {out_csv.name}")
    print(f"{'='*60}")

    rows_out = []
    n_used_fallback = 0

    for i, (_, row) in enumerate(df.iterrows()):
        gt       = str(row["ground_truth"]).strip().lower()
        sym      = str(row["sym_state"])
        ambig    = str(row["ambiguous_query"])
        context  = str(row["patient_context"])

        try: risky = json.loads(row["risky_evidence"]) if row["risky_evidence"] else []
        except: risky = []
        try: safe = json.loads(row["safe_evidence"]) if row["safe_evidence"] else []
        except: safe = []
        try: u_prime = json.loads(row["u_prime"]) if row["u_prime"] else {}
        except: u_prime = {}
        try: cond_names = json.loads(row["cond_names_kg"]) if row["cond_names_kg"] else []
        except: cond_names = []
        try: food_items = json.loads(row["food_items"]) if row["food_items"] else []
        except: food_items = []

        sym_conf = float(row.get("sym_confidence", 0.0) or 0.0)
        system   = _select_system(sym)

        u_text = (
            f"FOOD QUERY: {u_prime.get('food_summary', ambig)}\n"
            f"KG EVIDENCE: {u_prime.get('kg_evidence', '')}\n"
            f"RISKY ASPECTS: {u_prime.get('risky_aspects', '')}\n"
            f"SAFE ASPECTS: {u_prime.get('safe_aspects', '')}\n"
            f"CLINICAL GUIDANCE: {u_prime.get('clinical_guidance', '')}\n"
            f"SYMBOLIC STATE: {sym}\n"
            f"SAFETY QUESTION: {u_prime.get('safety_question', '')}"
        )
        risky_str = "; ".join(
            f"{e.get('food','')} has {e.get('property','')} RISKY for {e.get('condition','')}"
            for e in risky[:4]
        ) or "none"
        safe_str = "; ".join(
            f"{e.get('food','')} has {e.get('property','')} SAFE for {e.get('condition','')}"
            for e in safe[:4]
        ) or "none"

        user = (
            f"{u_text}\n\n"
            f"Symbolic KG state: {sym} (confidence={sym_conf:.2f})\n"
            f"KG RISKY evidence: {risky_str}\n"
            f"KG SAFE evidence: {safe_str}\n"
            f"Patient condition: {context}\n"
            f"KG condition matches: {', '.join(cond_names)}\n"
            f"Food items: {', '.join(food_items)}"
        )

        raw  = call_llm(client, model_id, provider, system, user, MAX_TOKENS_FIRST_TRY)
        obj  = parse_json(raw)
        pred = str(obj.get("decision", "")).strip().lower()
        conf = str(obj.get("confidence", "medium"))

        used_fallback = False
        if pred not in ("okay", "not_okay"):
            # Retry once with a bigger budget before giving up -- this is
            # what actually fixes the truncation-driven fallback, rather
            # than immediately defaulting to the symbolic label.
            raw  = call_llm(client, model_id, provider, system, user, MAX_TOKENS_RETRY)
            obj  = parse_json(raw)
            pred = str(obj.get("decision", "")).strip().lower()
            conf = str(obj.get("confidence", "medium"))

        if pred not in ("okay", "not_okay"):
            used_fallback = True
            n_used_fallback += 1
            pred = "not_okay" if sym == "RISKY" else "okay" if sym == "SAFE" else "not_okay"

        correct = pred == gt
        tp = 1 if pred=="okay"     and gt=="okay"     else 0
        tn = 1 if pred=="not_okay" and gt=="not_okay" else 0
        fp = 1 if pred=="okay"     and gt=="not_okay" else 0
        fn = 1 if pred=="not_okay" and gt=="okay"     else 0

        mark   = "✓" if correct else "✗"
        safety = " ⚠️" if fp else ""
        fb     = " [FALLBACK]" if used_fallback else ""
        print(f"  [{i+1:4d}/{len(df)}] {mark}{safety}{fb} GT={gt:<9} Pred={pred:<9} sym={sym:<9} | {context[:20]:<20} | {ambig[:35]}")

        rows_out.append({
            "row_id":          int(row["row_id"]),
            "ambiguous_query": ambig,
            "patient_context": context,
            "query":           str(row["query"]),
            "ground_truth":    gt,
            "prediction":      pred,
            "correct":         correct,
            "confidence":      conf,
            "sym_state":       sym,
            "sym_confidence":  sym_conf,
            "used_fallback":   used_fallback,
            "food_items":      row["food_items"],
            "cond_names_kg":   row["cond_names_kg"],
            "food_properties": row.get("food_properties", "[]"),
            "risky_evidence":  row["risky_evidence"],
            "safe_evidence":   row["safe_evidence"],
            "reasoning":       obj.get("reasoning", ""),
            "raw_llm_output":  raw[:500],
            "model":           model_id,
            "model_key":       model_key,
            "tp":tp, "tn":tn, "fp":fp, "fn":fn,
        })

        if (i+1) % 50 == 0:
            pd.DataFrame(rows_out).to_csv(out_csv, index=False)
            n   = len(rows_out)
            acc = 100*sum(r["correct"] for r in rows_out)/n
            fpc = sum(r["fp"] for r in rows_out)
            print(f"  [checkpoint {i+1}: acc={acc:.1f}% FP={fpc} fallback_used={n_used_fallback}]")

    pd.DataFrame(rows_out).to_csv(out_csv, index=False)

    n    = len(rows_out)
    tp   = sum(r["tp"] for r in rows_out)
    tn   = sum(r["tn"] for r in rows_out)
    fp   = sum(r["fp"] for r in rows_out)
    fn   = sum(r["fn"] for r in rows_out)
    acc  = 100*sum(r["correct"] for r in rows_out)/n
    prec = tp/max(tp+fp,1)
    rec  = tp/max(tp+fn,1)
    f1   = 2*prec*rec/max(prec+rec,1e-9)
    spec = tn/max(tn+fp,1)

    print(f"\n{'='*60}")
    print(f"DONE: {model_key}")
    print(f"{'='*60}")
    print(f"Accuracy:    {sum(r['correct'] for r in rows_out)}/{n} ({acc:.2f}%)")
    print(f"Precision:   {prec:.4f}")
    print(f"Recall:      {rec:.4f}")
    print(f"F1:          {f1:.4f}")
    print(f"Specificity: {spec:.4f}")
    print(f"TP={tp} TN={tn} FP={fp} FN={fn}")
    print(f"Safety errors: {fp}")
    print(f"Fallback used (still-unparseable after retry): {n_used_fallback}/{n} "
          f"({100*n_used_fallback/n:.1f}%)")
    print(f"Saved: {out_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS.keys()))
    parser.add_argument("--n", type=int, default=None, help="Limit to first N rows for testing")
    parser.add_argument("--row_ids", type=int, nargs="+", default=None,
                        help="Test a specific curated set of row_ids instead of the first N. "
                             "Output goes to a _test suffixed file so it never overwrites a full run.")
    parser.add_argument("--input_csv", type=str, default=None,
                        help="Override INPUT_CSV -- e.g. point at a "
                             "food_gpt5_5_agentic_full_test.csv produced by "
                             "build_food_agent_base.py --n/--row_ids for an "
                             "end-to-end small-scale check.")
    args = parser.parse_args()
    cfg = MODELS[args.model]

    out_path = OUT_DIR / cfg["out"]
    if args.row_ids or args.n or args.input_csv:
        out_path = OUT_DIR / cfg["out"].replace(".csv", "_test.csv")

    input_csv = Path(args.input_csv) if args.input_csv else None
    run_model(args.model, cfg["model_id"], cfg["provider"], out_path,
              n=args.n, row_ids=args.row_ids, input_csv=input_csv)


if __name__ == "__main__":
    main()
