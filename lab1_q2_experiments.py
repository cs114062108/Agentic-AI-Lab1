from __future__ import annotations

import json
from pathlib import Path

from src.agent.agent_service import AIService
from src.utils.data_utils import RESULTS_DIR, courses_as_text, load_courses
from src.validate import ScheduleValidator

RESULTS_PATH: Path = RESULTS_DIR / "q2_experiments.json"

# Fixed experimental controls (identical across both prompts and all runs)
TEMPERATURE: float = 0.2
RUNS_PER_PROMPT: int = 2

STUDENT_PROFILE: dict[str, object] = {
    "department": "EE",
    "year": 2,
    "completed_courses": ["EE101", "EE110", "MATH110", "CS101"],
    "interests": ["ai", "programming"],
    "min_credits": 9,
    "max_credits": 15,
}

# ==============================================================================
# 1. Prompt Definitions (Baseline vs. Improved)
# ==============================================================================
BASELINE_PROMPT_TEMPLATE = """You are a university course-planning assistant.
Based on the student profile and course catalog below, generate a valid course schedule in JSON format.

Required JSON format:
{{
  "student_profile": {{
    "department": "{department}",
    "year": {year}
  }},
  "selected_courses": [
    {{
      "course_id": "AI201",
      "reason": "A short reason."
    }}
  ],
  "total_credits": 3,
  "explanation": "A short explanation."
}}

Student Profile:
- Department: {department}
- Academic Year: {year}
- Completed Courses: {completed_courses}
- Interests: {interests}
- Credit Range: {min_credits} to {max_credits}
- Additional Requirement: Include at least one programming course.

Course Catalog:
{catalog_text}
"""

IMPROVED_PROMPT_TEMPLATE = """You are a strict university course-planning assistant.
Your output will be parsed directly by `json.loads()` and verified by a Python validator.

Output Rules:
1. Return ONLY a raw JSON object (NO markdown ```json fences, NO extra text before or after).
2. Follow this exact schema:
{{
  "student_profile": {{
    "department": "{department}",
    "year": {year}
  }},
  "selected_courses": [
    {{
      "course_id": "<exact course_id from catalog>",
      "reason": "<short reason referencing student interest or requirement>"
    }}
  ],
  "total_credits": <exact integer sum of credits of selected_courses>,
  "explanation": "<short explanation confirming constraints are satisfied>"
}}

Hard Constraints (check EVERY item before outputting):
1. Use ONLY exact `course_id` values present in the Course Catalog below.
2. Do NOT duplicate any course_id.
3. Do NOT select any course already in Completed Courses: {completed_courses}.
4. Every prerequisite of a selected course MUST already be in Completed Courses ({completed_courses}).
   A course selected in the same schedule does NOT satisfy prerequisites.
5. Include ALL uncompleted required courses for department={department}, recommended_year={year} (check type=='required').
6. Include at least ONE course with category=='programming'.
7. Ensure NO two selected courses overlap in day and start_time..end_time.
8. Sum the credits of your selected_courses carefully and ensure total_credits is between {min_credits} and {max_credits}.

Student Profile:
- Department: {department}
- Academic Year: {year}
- Completed Courses: {completed_courses}
- Interests: {interests}
- Credit Range: {min_credits} to {max_credits}

Course Catalog:
{catalog_text}
"""

def run_experiment() -> dict[str, object]:
    courses = load_courses()
    catalog_text = courses_as_text(courses)
    validator = ScheduleValidator(require_programming_course=True)

    service = AIService(use_native_tools=True)
    model_name = str(service.model_name)

    fmt_vars = {
        "department": STUDENT_PROFILE["department"],
        "year": STUDENT_PROFILE["year"],
        "completed_courses": ", ".join(STUDENT_PROFILE["completed_courses"]),
        "interests": ", ".join(STUDENT_PROFILE["interests"]),
        "min_credits": STUDENT_PROFILE["min_credits"],
        "max_credits": STUDENT_PROFILE["max_credits"],
        "catalog_text": catalog_text,
    }

    prompt_configs = [
        ("baseline", BASELINE_PROMPT_TEMPLATE.format(**fmt_vars)),
        ("improved", IMPROVED_PROMPT_TEMPLATE.format(**fmt_vars)),
    ]

    results_by_prompt: dict[str, list[dict[str, object]]] = {}
    summary: dict[str, dict[str, object]] = {}

    for prompt_label, prompt_text in prompt_configs:
        runs: list[dict[str, object]] = []
        valid_count = 0

        for run_idx in range(1, RUNS_PER_PROMPT + 1):
            print(f"[RUN] Prompt='{prompt_label}' | Run {run_idx}/{RUNS_PER_PROMPT} ...")
            # Use an isolated ChatSession with no tools so the LLM returns pure schedule JSON
            session = service.create_ephemeral_role_session(
                role_id=f"lab1_q2_{prompt_label}_{run_idx}",
                role_instructions="",
                model_name=model_name,
                allowed_tools=set(),
                use_native_tools=True,
            )

            try:
                raw_output = session.send_chat_sync(
                    prompt_text,
                    max_tool_rounds=1,
                )
                if raw_output is None:
                    raise RuntimeError("ChatSession returned None (API error or truncation).")
            except Exception as err:
                raw_output = ""
                validation_dict = {
                    "valid": False,
                    "recalculated_total_credits": None,
                    "violations": [f"API error ({err.__class__.__name__}): {err}"],
                }
            else:
                # Validate the ORIGINAL unmodified model output as required by Q2
                val_result = validator.validate(
                    raw_output,
                    completed_courses=STUDENT_PROFILE["completed_courses"],
                    min_credits=STUDENT_PROFILE["min_credits"],
                    max_credits=STUDENT_PROFILE["max_credits"],
                    require_programming_course=True,
                )
                validation_dict = val_result.to_dict()

            if validation_dict["valid"]:
                valid_count += 1

            print(
                f"      -> valid={validation_dict['valid']}, "
                f"credits={validation_dict['recalculated_total_credits']}, "
                f"violations={len(validation_dict['violations'])}"
            )

            runs.append(
                {
                    "run_index": run_idx,
                    "raw_output": raw_output,
                    "validation": validation_dict,
                }
            )

        results_by_prompt[prompt_label] = runs
        summary[prompt_label] = {
            "total_runs": RUNS_PER_PROMPT,
            "valid_runs": valid_count,
            "pass_rate": round(valid_count / RUNS_PER_PROMPT, 3),
        }

    payload: dict[str, object] = {
        "experiment_controls": {
            "model_name": model_name,
            "temperature": TEMPERATURE,
            "runs_per_prompt": RUNS_PER_PROMPT,
            "student_profile": STUDENT_PROFILE,
            "catalog_source": "src.utils.data_utils.load_courses() -> data/courses.csv",
        },
        "prompts": {
            "baseline": prompt_configs[0][1],
            "improved": prompt_configs[1][1],
        },
        "summary": summary,
        "results": results_by_prompt,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\n[SAVED] Q2 experiment results written to '{RESULTS_PATH.resolve()}'.")
    print(f"[SUMMARY] {json.dumps(summary, ensure_ascii=False)}")
    return payload


if __name__ == "__main__":
    run_experiment()