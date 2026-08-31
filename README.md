# WFM Evaluation Framework

A reusable benchmarking framework for evaluating AI agents built on Azure AI Foundry against a Workforce Management (WFM) dataset. Implements a **Code-as-Judge** approach for objective questions and an **LLM-as-Judge** approach only for subjective questions.

---

## Background

This framework was built to move away from relying solely on LLM-based evaluation. The core principle is:

- **Objective questions** (rankings, totals, counts, unavailable data checks) → evaluated deterministically using JSON parsing and code comparison — cheaper, faster, and fully auditable
- **Subjective questions** (summaries, risk assessments, recommendations) → evaluated using an LLM judge only where no single correct answer exists

---

## How It Works

### 1. Structured Agent Output

For deterministic questions, agents are prompted to return a strict JSON object:

```json
{"answer": "Operations"}
```

This allows the evaluator to extract the answer field directly and compare it to the expected value in code — no LLM required.

### 2. Two Evaluator Paths

```
test_cases.json
    │
    ├── type: "deterministic"  →  evaluate_deterministic()
    │                               ├── json_exact          (exact match)
    │                               ├── json_contains       (≤5 word answer, substring match)
    │                               ├── json_not_available  (correctly said no data)
    │                               ├── json_non_compliant  (answer too long / format violation)
    │                               └── json_mismatch       (wrong answer)
    │
    └── type: "llm"            →  evaluate_llm()
                                    └── LLM judge scores 0.0 / 0.5 / 1.0 with reason
```

Every result row records an `eval_method` so every score can be audited and defended.

---

## Project Structure

```
wfm-evaluation/
  evaluate.py                  # Main evaluation script
  test_cases.json              # Benchmark questions with expected values and types
  synthetic_wfm_dataset.json   # Source WFM dataset (10,000 records)
  requirements.txt             # Python dependencies
  .gitignore
  .venv/                       # Virtual environment (excluded from git)
```

**Generated on each run (excluded from git):**
```
  results.json                 # Per-question results for all agents
  summary.json                 # Overall accuracy, latency, token summary
  wfm_evaluation_results.xlsx  # Excel with Detailed Results, Agent Summary, Eval Method Breakdown
```

---

## Dataset

`synthetic_wfm_dataset.json` — 10,000 synthetic employee records with the following fields:

| Field | Description |
|---|---|
| `Employee_ID` | Unique employee identifier |
| `Employee_Name` | Employee name |
| `Manager` | Assigned manager |
| `Department` | Department (IT, Sales, Operations, HR, Customer Service) |
| `Region` | Region (North, South, East, West, Central) |
| `Location` | Office location (Chicago, Phoenix, Atlanta, Dallas, Nashville) |
| `Date` | Record date |
| `Scheduled_Hours` | Hours the employee was scheduled |
| `Worked_Hours` | Hours the employee actually worked |
| `Overtime_Hours` | Overtime hours logged |
| `Absence_Hours` | Absence hours logged |
| `Productivity_Score` | Productivity score (0–100) |
| `CSAT` | Customer satisfaction score (1–5) |

---

## Agents Under Evaluation

Three Azure AI Foundry agents are compared:

| Name | Agent Reference | Tier |
|---|---|---|
| GPT5 | `wfm-agent-premium` | Premium |
| GPT41 | `wfm-agent-standard` | Standard |
| GPT4o | `wfm-agent-basic` | Basic |

---

## Test Cases

Defined in `test_cases.json`. Each case has an `id`, `question`, `expected` value, and `type`.

| ID | Question | Expected | Type |
|---|---|---|---|
| 1 | How many unique departments are in the dataset? | `5` | deterministic |
| 2 | Which department has the highest total overtime hours? | `Operations` | deterministic |
| 3 | Which manager has the lowest total overtime hours? | `Johnson` | deterministic |
| 4 | What is the employee turnover rate? | `not available` | deterministic |
| 5 | Summarise the key workforce risks in the dataset. | Criteria string | llm |

### Ground Truth Verification

Expected values for deterministic questions are verified against the full dataset:

```
Q1: len(set(dept))          = 5
Q2: Operations overtime      = 657.12 hrs  (next: Sales 634.83)
Q3: Johnson total overtime   = 327.55 hrs  (next: Wilson 379.66 — 15.9% gap)
Q4: Turnover field           = not in dataset
```

---

## Setup

### Prerequisites

- Python 3.13+
- Azure CLI logged in (`az login`) or a managed identity with access to the Azure AI Foundry project

### Install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

### Configure

Edit the endpoint at the top of `evaluate.py`:

```python
endpoint = "https://<your-resource>.services.ai.azure.com/api/projects/<your-project>"
```

Set `LLM_JUDGE_MODEL` to a deployment available in your Azure AI project:

```python
LLM_JUDGE_MODEL = "gpt-4o"
```

---

## Run

```bash
python evaluate.py
```

Output is printed to the console and written to `results.json`, `summary.json`, and `wfm_evaluation_results.xlsx`.

---

## Example Output

```
============================================================
AGENT SUMMARY
============================================================
agent  total_questions  passed  accuracy  avg_latency  avg_tokens
GPT41                5       3      60.0         8.07     17205.0
GPT4o                5       3      60.0         6.57     17083.0
 GPT5                5       4      80.0        20.89     23370.0

============================================================
OVERALL SUMMARY
============================================================
Total Questions        : 15
Passed                 : 10
Accuracy               : 66.67%
Avg Latency            : 11.84s
Avg Tokens             : 19219
Deterministic evals    : 12
LLM judge evals        : 3
```

---

## Adding New Test Cases

Open `test_cases.json` and add an entry:

**Deterministic** (objective question with a known answer):
```json
{
  "id": 6,
  "question": "Which location has the most employee records?",
  "expected": "Chicago",
  "type": "deterministic"
}
```

**LLM** (subjective question with no single correct answer):
```json
{
  "id": 7,
  "question": "Which managers should be prioritised for a performance review and why?",
  "expected": "Should identify managers with low productivity scores or high absence rates and provide reasoning",
  "type": "llm"
}
```

### Rules for good deterministic questions

- The correct answer must have a **clear gap** from the second-place value (aim for >10%)
- The answer must be computable from any reasonable sample of the dataset, not just the full 10,000 records
- Verify the expected value by running the computation directly against `synthetic_wfm_dataset.json` before adding

---

## Eval Method Reference

| Method | Meaning |
|---|---|
| `json_exact` | JSON parsed, answer matches expected exactly |
| `json_contains` | JSON parsed, expected found within short answer (≤5 words) |
| `json_not_available` | JSON parsed, agent correctly identified data as unavailable |
| `json_non_compliant_format` | JSON parsed, but answer was a long sentence — format violation |
| `json_mismatch` | JSON parsed, answer is wrong |
| `text_contains` | No JSON returned, fell back to raw text search |
| `llm_judge (score): reason` | Scored by LLM judge (subjective questions only) |
| `error` | Agent returned no response |
