import json
import time
import re
import pandas as pd

from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient

# =====================================================
# Azure AI Foundry Project
# =====================================================

endpoint = "https://krunal09-resource.services.ai.azure.com/api/projects/krunal09"

project_client = AIProjectClient(
    endpoint=endpoint,
    credential=DefaultAzureCredential()
)

openai_client = project_client.get_openai_client()

# =====================================================
# Agent Configuration
# =====================================================

AGENTS = [
    {
        "name": "GPT5",
        "agent_name": "wfm-agent-premium",
        "version": "3"
    },
    {
        "name": "GPT41",
        "agent_name": "wfm-agent-standard",
        "version": "3"
    },
    {
        "name": "GPT4o",
        "agent_name": "wfm-agent-basic",
        "version": "3"
    }
]

MAX_RETRIES = 3

# Model used as LLM judge for subjective questions.
# Must be a deployment available in your Azure AI project.
LLM_JUDGE_MODEL = "gpt-4o"

# =====================================================
# Prompt Templates
# =====================================================

# For objective questions: agent must return a JSON object so the
# answer can be extracted and compared deterministically.
DETERMINISTIC_PROMPT = """
You are analyzing the uploaded workforce management dataset.

Question:
{question}

Instructions:
1. Search and analyze all available records in the dataset.
2. You must perform all calculations required to answer the question.
3. Do not explain your reasoning.
4. Do not ask for more information.
5. Do not state that a calculation is required.
6. Return ONLY valid JSON.

Valid examples:
{{"answer":"Operations"}}
{{"answer":"Johnson"}}
{{"answer":"5"}}
{{"answer":"not available"}}

Do not return markdown.
Do not return explanations.
Do not return citations.
Do not return code fences.
Return exactly one JSON object and nothing else.

If the requested information does not exist in the dataset, return:
{{"answer":"not available"}}
"""

# For subjective questions: agent returns a full natural-language response.
LLM_PROMPT = """
You are analyzing the uploaded workforce management dataset.

Question:
{question}

Requirements:
1. Search all available dataset records.
2. Provide a comprehensive, well-reasoned answer.
3. Support your answer with specific figures from the dataset.
"""

# =====================================================
# Deterministic Evaluator  (Code-as-Judge)
# =====================================================

NOT_AVAILABLE_PHRASES = [
    "not available",
    "cannot determine",
    "dataset does not contain",
    "not enough information",
    "unable to calculate",
    "unable to determine",
    "information is not available",
    "does not include",
    "cannot be calculated",
    "unavailable",
    "not provided",
    "no data",
    "insufficient data",
    "lacks",
]


def _strip_citations(text: str) -> str:
    """Remove Foundry file-citation artifacts like 'fileciteturn0file3'."""
    return re.sub(r"\s*filecite\w+", "", text).strip()


def _extract_json_answer(text: str) -> str | None:
    """Pull the 'answer' value out of a JSON response string."""
    try:
        data = json.loads(text.strip())
        raw = str(data.get("answer", "")).strip()
        return _strip_citations(raw)
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: regex scan for {"answer": "..."} anywhere in the text
    match = re.search(
        r'\{[^{}]*"answer"\s*:\s*"([^"]*)"[^{}]*\}',
        text
    )
    if match:
        return _strip_citations(match.group(1).strip())

    return None


def evaluate_deterministic(expected: str, response_text: str) -> tuple[int, str]:
    """
    Code-based scoring for objective questions.
    Tries JSON extraction first; falls back to full-text search.
    Returns (score, eval_method).
    """
    if not response_text or response_text == "ERROR":
        return 0, "error"

    expected_lower = expected.lower().strip()
    response_lower = response_text.lower().strip()

    extracted = _extract_json_answer(response_text)

    if extracted:
        extracted_lower = extracted.lower().strip()

        if expected_lower == "not available":
            for phrase in NOT_AVAILABLE_PHRASES:
                if phrase in extracted_lower:
                    return 1, "json_not_available"
            return 0, "json_not_available_miss"

        # Exact match on the extracted value
        if expected_lower == extracted_lower:
            return 1, "json_exact"

        # Containment match — only valid when the extracted answer is short.
        # A long answer (> 5 words) that merely lists all options including the
        # expected one is a format violation, not a correct answer.
        exp_clean = re.sub(r"[^\w\s]", "", expected_lower)
        ans_clean = re.sub(r"[^\w\s]", "", extracted_lower)
        if len(extracted_lower.split()) <= 5 and exp_clean in ans_clean:
            return 1, "json_contains"

        if len(extracted_lower.split()) > 5:
            return 0, "json_non_compliant_format"

        return 0, "json_mismatch"

    # ---- Fallback: scan the raw response text ----
    if expected_lower == "not available":
        for phrase in NOT_AVAILABLE_PHRASES:
            if phrase in response_lower:
                return 1, "text_not_available"
        return 0, "text_not_available_miss"

    exp_clean = re.sub(r"[^\w\s]", "", expected_lower)
    res_clean = re.sub(r"[^\w\s]", "", response_lower)
    if exp_clean in res_clean:
        return 1, "text_contains"

    return 0, "text_mismatch"


# =====================================================
# LLM Judge Evaluator  (for subjective questions)
# =====================================================

LLM_JUDGE_PROMPT = """You are an evaluation judge for a workforce management AI system.

Score the response strictly against the stated evaluation criteria.

Question: {question}
Evaluation criteria: {expected}
Agent response: {response}

Return ONLY a JSON object:
{{"score": <0.0-1.0>, "reason": "<one sentence>"}}

Scoring rules:
  1.0 = ALL required elements stated in the criteria are present and addressed
  0.5 = SOME required elements are present but at least one is missing or incomplete
  0.0 = the response fails to address the criteria or is factually incorrect

A score of 1.0 should only be awarded when every element listed in the criteria is explicitly covered.
"""


def evaluate_llm(
    expected: str,
    response_text: str,
    question: str
) -> tuple[int, str]:
    """
    LLM-based scoring for subjective questions where there is no single
    correct answer (summaries, risk assessments, recommendations, etc.).
    Returns (binary_score, eval_method_with_reason).
    """
    if not response_text or response_text == "ERROR":
        return 0, "error"

    try:
        judge_response = openai_client.chat.completions.create(
            model=LLM_JUDGE_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": LLM_JUDGE_PROMPT.format(
                        question=question,
                        expected=expected,
                        response=response_text[:2000]
                    )
                }
            ],
            response_format={"type": "json_object"}
        )

        result = json.loads(
            judge_response.choices[0].message.content
        )

        raw_score = float(result.get("score", 0))
        reason = result.get("reason", "")

        # Binarise: >= 0.5 counts as a pass
        score = 1 if raw_score >= 0.5 else 0

        return score, f"llm_judge ({raw_score:.2f}): {reason}"

    except Exception as e:
        return 0, f"llm_judge_error: {str(e)}"


# =====================================================
# Agent Calling Function
# =====================================================

def call_agent(
    question: str,
    agent_name: str,
    agent_version: str,
    question_type: str
):
    template = (
        DETERMINISTIC_PROMPT
        if question_type == "deterministic"
        else LLM_PROMPT
    )
    prompt = template.format(question=question)

    for attempt in range(MAX_RETRIES):

        try:

            response = openai_client.responses.create(
                input=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                extra_body={
                    "agent_reference": {
                        "name": agent_name,
                        "version": agent_version,
                        "type": "agent_reference"
                    }
                }
            )

            return response

        except Exception as e:

            print(
                f"Attempt {attempt + 1} failed: {str(e)}"
            )

            if attempt < MAX_RETRIES - 1:
                time.sleep(2)

    return None


# =====================================================
# Load Test Cases
# =====================================================

with open("test_cases.json", "r") as f:
    test_cases = json.load(f)

# =====================================================
# Run Evaluation
# =====================================================

results = []

for agent in AGENTS:

    agent_display_name = agent["name"]
    agent_name = agent["agent_name"]
    agent_version = agent["version"]

    print("\n" + "=" * 60)
    print(f"Testing Agent: {agent_display_name}")
    print("=" * 60)

    for idx, tc in enumerate(test_cases, start=1):

        question_id = tc.get("id", idx)
        question = tc["question"]
        expected = tc["expected"]
        question_type = tc.get("type", "deterministic")

        print(f"\nQuestion {question_id} [{question_type}]")
        print(f"Prompt: {question}")

        start_time = time.time()

        response = call_agent(
            question,
            agent_name,
            agent_version,
            question_type
        )

        latency = round(
            time.time() - start_time,
            2
        )

        if response is None:

            answer = "ERROR"
            total_tokens = None

        else:

            answer = getattr(
                response,
                "output_text",
                ""
            )

            if not answer:
                answer = "No response returned"

            usage = getattr(
                response,
                "usage",
                None
            )

            total_tokens = (
                usage.total_tokens
                if usage and hasattr(usage, "total_tokens")
                else None
            )

        print(
            f"Answer: {answer[:200]}"
        )

        # Route to the correct evaluator
        if question_type == "deterministic":
            score, eval_method = evaluate_deterministic(expected, answer)
        else:
            score, eval_method = evaluate_llm(expected, answer, question)

        print(
            f"Score : {score} | Method: {eval_method}"
        )

        results.append({
            "agent": agent_display_name,
            "question_id": question_id,
            "question_type": question_type,
            "question": question,
            "expected": expected,
            "answer": answer,
            "score": score,
            "status": "PASS" if score == 1 else "FAIL",
            "eval_method": eval_method,
            "latency": latency,
            "tokens": total_tokens
        })

# =====================================================
# Create DataFrame
# =====================================================

df = pd.DataFrame(results)

# =====================================================
# Agent Summary
# =====================================================

agent_summary = (
    df.groupby("agent")
      .agg(
          total_questions=("score", "count"),
          passed=("score", "sum"),
          accuracy=("score", "mean"),
          avg_latency=("latency", "mean"),
          avg_tokens=("tokens", "mean")
      )
      .reset_index()
)

agent_summary["accuracy"] = (
    agent_summary["accuracy"] * 100
).round(2)

agent_summary["avg_latency"] = (
    agent_summary["avg_latency"]
).round(2)

agent_summary["avg_tokens"] = (
    agent_summary["avg_tokens"]
).round(0)

# =====================================================
# Eval Method Breakdown  (new — shows how each score was reached)
# =====================================================

method_summary = (
    df.groupby(["agent", "eval_method"])
      .agg(count=("score", "count"))
      .reset_index()
)

# =====================================================
# Overall Summary
# =====================================================

total_questions = len(df)

total_passed = int(
    df["score"].sum()
)

overall_accuracy = (
    (total_passed / total_questions) * 100
    if total_questions > 0
    else 0
)

avg_latency = (
    df["latency"].mean()
    if total_questions > 0
    else 0
)

token_series = (
    df["tokens"]
    .dropna()
)

avg_tokens = (
    token_series.mean()
    if len(token_series) > 0
    else 0
)

deterministic_count = int(
    (df["question_type"] == "deterministic").sum()
)

llm_count = int(
    (df["question_type"] == "llm").sum()
)

summary = {
    "total_questions": int(total_questions),
    "total_passed": int(total_passed),
    "overall_accuracy": round(overall_accuracy, 2),
    "avg_latency": round(avg_latency, 2),
    "avg_tokens": round(avg_tokens, 0),
    "deterministic_evaluations": deterministic_count,
    "llm_evaluations": llm_count
}

# =====================================================
# Save JSON
# =====================================================

with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

with open("summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# =====================================================
# Excel Export
# =====================================================

with pd.ExcelWriter(
    "wfm_evaluation_results.xlsx",
    engine="openpyxl"
) as writer:

    df.to_excel(
        writer,
        sheet_name="Detailed Results",
        index=False
    )

    agent_summary.to_excel(
        writer,
        sheet_name="Agent Summary",
        index=False
    )

    method_summary.to_excel(
        writer,
        sheet_name="Eval Method Breakdown",
        index=False
    )

# =====================================================
# Console Output
# =====================================================

print("\n")
print("=" * 60)
print("AGENT SUMMARY")
print("=" * 60)

print(
    agent_summary.to_string(index=False)
)

print("\n")
print("=" * 60)
print("OVERALL SUMMARY")
print("=" * 60)

print(f"Total Questions        : {total_questions}")
print(f"Passed                 : {total_passed}")
print(f"Accuracy               : {overall_accuracy:.2f}%")
print(f"Avg Latency            : {avg_latency:.2f}s")
print(f"Avg Tokens             : {avg_tokens:.0f}")
print(f"Deterministic evals    : {deterministic_count}")
print(f"LLM judge evals        : {llm_count}")

print("\nFiles Generated:")
print(" - results.json")
print(" - summary.json")
print(" - wfm_evaluation_results.xlsx")
