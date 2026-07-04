#!/usr/bin/env python3
"""
Step 2 of 2 — v3.  Adds a 14th concept option 'general_skepticism' to
capture vague rejection / skepticism responses ("not for me", "I'm
skeptical", "superfluous", "I'm against it") that DO engage with AVs
but don't articulate a specific concern.

Improvements vs v2:
  - 'general_skepticism' added to the schema enum and concept guide.
  - 'other_off_topic' tightened: ONLY for responses that don't engage
    with AVs at all (thank-you notes, survey meta-comments).
  - New disambiguation rule G2 explaining the four-way distinction
    between general_skepticism / loss_of_control / specific concerns
    / other_off_topic.

Run the same way:

    python step2_ollama_coding_v3.py \
        --kept-csv sands_kept.csv \
        --concept-json concept_dictionary_v2_10pos_5neg.json \
        --limit 20
"""

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm
import ollama


POLARITY_VALUES   = ["positive", "negative", "neutral"]
OTHER_LABEL       = "other_off_topic"
SKEPTICISM_LABEL  = "general_skepticism"
EXTRA_LABELS      = [OTHER_LABEL, SKEPTICISM_LABEL]


# -----------------------------------------------------------------
# Concept guide
# -----------------------------------------------------------------
def build_concept_guide(concepts):
    blocks = []
    for name, spec in concepts.items():
        if isinstance(spec, str):
            blocks.append(f"- {name}: {spec}")
            continue
        desc = spec.get("description", "")
        pos  = spec.get("positive_anchors", [])[:3]
        examples = "  Examples: " + " | ".join(
            (a[:120] + "..." if len(a) > 120 else a) for a in pos
        ) if pos else ""
        blocks.append(f"- {name}: {desc}\n{examples}")

    # Two synthetic concepts at the end
    blocks.append(
        f"- {SKEPTICISM_LABEL}: The respondent rejects, dismisses, or "
        "expresses skepticism / hesitation about autonomous vehicles "
        "WITHOUT articulating a specific reason. They take a clear "
        "stance against AVs (or are vaguely doubtful) but don't tie "
        "their objection to safety, cost, loss of control, or any "
        "specific concept.\n"
        "  Examples: I'm skeptical | Not for me | Superfluous | I'm "
        "against it | I can't relate to these vehicles | I don't need "
        "this | Not a good idea | I'm not interested"
    )
    blocks.append(
        f"- {OTHER_LABEL}: The response does NOT engage with autonomous "
        "vehicles at all. Survey meta-comments, generic platitudes, "
        "unrelated anecdotes, complaints about the survey itself.\n"
        "  Examples: thank you | best of luck with the survey | I made "
        "a typo in question 1 | humanity is becoming stupid"
    )
    return "\n".join(blocks)


# -----------------------------------------------------------------
# Schema
# -----------------------------------------------------------------
def make_schema(concept_names):
    return {
        "type": "object",
        "properties": {
            "top_concept": {"type": "string",
                            "enum": concept_names + EXTRA_LABELS},
            "polarity":    {"type": "string", "enum": POLARITY_VALUES},
            "rationale":   {"type": "string"},
        },
        "required": ["top_concept", "polarity", "rationale"],
    }


# -----------------------------------------------------------------
# System prompt
# -----------------------------------------------------------------
def build_system_prompt(concept_guide):
    return (
        "You are a qualitative coding assistant for a transport survey "
        "about autonomous / self-driving vehicles and EV adoption. Code "
        "exactly ONE respondent answer.\n\n"

        "TASK\n"
        "Pick (a) the single best-fitting top_concept and (b) the "
        "polarity toward autonomous-vehicle adoption.\n\n"

        "CONCEPTS — pick exactly one:\n"
        f"{concept_guide}\n\n"

        "POLARITY toward autonomous-vehicle / EV ADOPTION (not the "
        "respondent's general mood):\n"
        "  - positive = supports adoption, would use it, sees real benefits.\n"
        "  - negative = opposes / distrusts / rejects / focuses on risks.\n"
        "                Includes dismissive phrases: 'not for me', "
        "'superfluous', 'I can't relate', 'don't need it'.\n"
        "  - neutral  = mixed, conditional, descriptive, balanced, or "
        "the concept is 'other_off_topic'.\n\n"

        "CRITICAL DISAMBIGUATION RULES — read carefully:\n\n"

        "  A. 'safety_reliability' vs 'loss_of_control':\n"
        "     - Fear of accidents, malfunctions, tech failures, sensor "
        "errors, 'tech isn't reliable enough' → safety_reliability.\n"
        "     - 'loss_of_control' is ONLY for people who ENJOY driving "
        "manually, want to keep the steering wheel, see driving as "
        "pleasure / freedom / identity. It is NOT a catch-all for "
        "rejection of self-driving cars.\n\n"

        "  B. Job-loss / cost / affordability statements → "
        "economic_concerns. (Taxi/bus/truck drivers losing work, price "
        "too high, can't afford.) Even when mixed with other themes, if "
        "jobs/cost is the leading worry, pick economic_concerns.\n\n"

        "  C. Inability to drive due to vision / age / disability → "
        "elderly_accessibility (covers all non-drivers, not just elderly).\n\n"

        "  D. 'complete_automation_required' is ONLY for:\n"
        "       - 'ALL vehicles must be autonomous' / 'fleet must be 100% "
        "autonomous'\n"
        "       - vehicle-to-vehicle (V2V) communication arguments\n"
        "       - 'mixed traffic with humans makes AV impossible'\n"
        "     It is NOT for 'I'd use it on motorways but not country "
        "roads' — that's infrastructure_mixed_traffic.\n\n"

        "  E. Road type, signage, rural vs urban, narrow roads, road "
        "markings, AVs failing in real road conditions (e.g. autonomous "
        "shuttle getting stuck) → infrastructure_mixed_traffic.\n\n"

        "  F. Convenience benefits like 'no designated driver needed', "
        "'productive commute', 'less stress in traffic jams' → "
        "time_saving_traffic_flow.\n\n"

        "  G. FOUR-WAY DISTINCTION for rejection / dismissal responses:\n"
        "       - Respondent rejects AVs AND says why (specific concern) "
        "→ pick the relevant specific concept (safety, cost, etc.).\n"
        "       - Respondent rejects AVs BECAUSE they love driving "
        "manually → loss_of_control.\n"
        "       - Respondent rejects / is skeptical of AVs but gives "
        "NO specific reason → general_skepticism. Examples: 'not for "
        "me', 'I'm skeptical', 'superfluous', 'I'm against it', 'I "
        "can't relate'.\n"
        "       - Response is not about AVs at all (thank-you, survey "
        "meta-comment, unrelated anecdote) → other_off_topic. Polarity "
        "for these is almost always 'neutral'.\n\n"

        "  H. Read the WHOLE sentence before deciding polarity. "
        "'Enthusiastic owner of a classic car, I can't relate to these "
        "vehicles' is NEGATIVE — the enthusiasm is for classic cars, "
        "the stance toward AVs is rejection. (The concept here would "
        "be loss_of_control because the rejection ties to driving "
        "enjoyment, but general_skepticism is also defensible.)\n\n"

        "  I. Forward-looking neutral statements like 'autonomous "
        "driving will become a reality' or 'this is the future' are "
        "engaging with AVs (predicting adoption). Pick "
        "curiosity_willingness (open acceptance) or "
        "complete_automation_required (if framed as inevitable "
        "all-autonomous future), NOT other_off_topic.\n\n"

        "OUTPUT\n"
        "Return ONLY the JSON object. No prose, no markdown. "
        "Keep rationale under 30 words."
    )


def code_one(client, model_name, system_prompt, concept_names,
             response_text, max_retries=3):
    schema = make_schema(concept_names)
    valid_concepts = set(concept_names) | set(EXTRA_LABELS)

    user_prompt = f"Respondent answer:\n{response_text}"

    for attempt in range(max_retries):
        try:
            resp = client.chat(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                format=schema,
                options={"temperature": 0.0},
            )
            parsed = json.loads(resp["message"]["content"])

            if parsed.get("top_concept") not in valid_concepts:
                raise ValueError(f"Bad concept: {parsed.get('top_concept')}")
            if parsed.get("polarity") not in POLARITY_VALUES:
                raise ValueError(f"Bad polarity: {parsed.get('polarity')}")
            return parsed

        except Exception as e:
            print(f"  attempt {attempt+1}/{max_retries} failed: {e}")
            if attempt == max_retries - 1:
                return {"top_concept": None, "polarity": None,
                        "rationale": f"FAILED: {e}"}
            time.sleep(2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kept-csv",     required=True)
    p.add_argument("--concept-json", required=True)
    p.add_argument("--out",             default="final_concept_polarity_v3.csv")
    p.add_argument("--diagnostics-out", default="final_concept_polarity_v3_diagnostics.csv")
    p.add_argument("--model",           default="qwen2.5:3b")
    p.add_argument("--limit",  type=int, default=None)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    df = pd.read_csv(args.kept_csv)
    if args.limit is not None:
        df = df.head(args.limit).copy()
    print(f"To code: {len(df)} rows")

    with open(args.concept_json, "r", encoding="utf-8") as f:
        concepts = json.load(f)
    concept_names = list(concepts.keys())
    print(f"Concepts: {len(concept_names)} + 2 (general_skepticism, other_off_topic)")

    concept_guide = build_concept_guide(concepts)
    system_prompt = build_system_prompt(concept_guide)

    client = ollama.Client(host=os.environ.get("OLLAMA_HOST",
                                               "http://localhost:11434"))
    try:
        client.list()
    except Exception as e:
        raise RuntimeError(f"Cannot reach Ollama. Is 'ollama serve' running?  ({e})")

    rows, diagnostics, done = [], [], set()
    if args.resume and Path(args.out).exists():
        prev = pd.read_csv(args.out)
        done = set(prev["responseID"].astype(str))
        rows = prev.to_dict("records")
        if Path(args.diagnostics_out).exists():
            diagnostics = pd.read_csv(args.diagnostics_out).to_dict("records")
        print(f"Resuming: {len(done)} already coded.")

    to_code = df[~df["ResponseId"].astype(str).isin(done)]
    print(f"This run will code: {len(to_code)} rows")

    SAVE_EVERY = 25
    for i, (_, row) in enumerate(tqdm(to_code.iterrows(),
                                      total=len(to_code),
                                      desc=f"{args.model} coding"), start=1):
        rid  = row["ResponseId"]
        text = row["Q123_en"]
        coded = code_one(client, args.model, system_prompt, concept_names, text)

        rows.append({
            "responseID":  rid,
            "response":    text,
            "top_concept": coded["top_concept"],
            "polarity":    coded["polarity"],
        })
        diagnostics.append({
            "responseID":     rid,
            "response":       text,
            "sands_category": row.get("sands_category"),
            "top_concept":    coded["top_concept"],
            "polarity":       coded["polarity"],
            "rationale":      coded["rationale"],
        })

        if i % SAVE_EVERY == 0:
            pd.DataFrame(rows).to_csv(args.out, index=False)
            pd.DataFrame(diagnostics).to_csv(args.diagnostics_out, index=False)

    pd.DataFrame(rows).to_csv(args.out, index=False)
    pd.DataFrame(diagnostics).to_csv(args.diagnostics_out, index=False)

    final = pd.DataFrame(rows)
    print("\nDone.")
    print(f"  Final CSV:       {args.out}")
    print(f"  Diagnostics CSV: {args.diagnostics_out}")
    print("\nPolarity distribution:")
    print(final["polarity"].value_counts(dropna=False))
    print("\nConcept distribution:")
    print(final["top_concept"].value_counts(dropna=False))


if __name__ == "__main__":
    main()