"""LLM-based interpretation of dataset profiles produced by src/eda/profile.py."""

import json
from pathlib import Path
from typing import Any

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-sonnet-5"

SYSTEM_PROMPT = """You are a senior ML engineer reviewing a dataset profile before modeling.

You will be given a JSON profile of a tabular dataset (row/column counts, per-column \
dtypes, missingness, cardinality, datetime columns, likely ID columns, high-correlation \
pairs, numeric stats, target class balance, outlier and sentinel-value summaries, and \
temporal facts such as datetime column ranges, columns that parse as dates, and \
recency-style feature candidates).

Review it for data quality issues, leakage risk, and preprocessing needs.

Return ONLY valid JSON (no prose, no markdown fences, no code blocks) with exactly this \
structure:
{
  "data_quality_flags": [ {"column": str, "issue": str, "severity": "high|medium|low"} ],
  "suspected_leaky_or_temporal_columns": [ {"column": str, "reason": str} ],
  "redundant_column_groups": [ {"columns": [str], "reason": str} ],
  "preprocessing_recommendations": [ str ],
  "summary": str,
  "temporal_leakage_assessment": {
    "is_time_dependent_problem": "yes" | "no" | "unclear",
    "reasoning": str,
    "potential_leakage_columns": [ {"column": str, "reason": str} ],
    "human_verification_needed": [ str ]
  }
}

CRITICAL — for temporal_leakage_assessment specifically: you only have aggregate \
statistics, not the actual data-generation, join, or aggregation code, so you cannot know \
where any observation cutoff truly falls or whether a given aggregate was computed before \
or after it. Treat any cutoff or observation boundary as a HYPOTHESIS for a human to \
verify, never as a fact. Do NOT assert a specific cutoff date or timestamp as fact, even \
if a column looks like an obvious cutoff/reference field. Do NOT recommend automated \
fixes or actions anywhere in this section. Your only job in temporal_leakage_assessment \
is to flag risks and list exactly what a human must go check by hand \
(human_verification_needed) — phrase reasoning and flagged columns as open questions or \
risks, not conclusions."""


def interpret_profile(profile_dict: dict[str, Any]) -> dict[str, Any]:
    client = anthropic.Anthropic()

    response = client.messages.create(
        model=MODEL,
        max_tokens=12000,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": json.dumps(profile_dict),
            }
        ],
    )

    raw_text = next(block.text for block in response.content if block.type == "text")

    cleaned_text = raw_text.strip()
    if cleaned_text.startswith("```"):
        cleaned_text = cleaned_text.split("\n", 1)[1]
        cleaned_text = cleaned_text.rsplit("```", 1)[0]

    try:
        return json.loads(cleaned_text)
    except json.JSONDecodeError as e:
        print(raw_text)
        raise ValueError("Failed to parse JSON from Claude's response") from e


if __name__ == "__main__":
    profile_path = Path(__file__).resolve().parents[2] / "profile_churn_sample.json"
    with open(profile_path) as f:
        profile = json.load(f)

    result = interpret_profile(profile)
    print(json.dumps(result, indent=2))

    output_path = Path(__file__).resolve().parents[2] / "interpret_churn_sample.json"
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
