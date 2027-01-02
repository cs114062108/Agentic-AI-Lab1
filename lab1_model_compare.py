from __future__ import annotations

import json
import time
from pathlib import Path

from src.agent.agent_service import AIService
from src.utils.data_utils import RESULTS_DIR, courses_as_text, load_courses
from src.validate import ScheduleValidator

RESULTS_PATH: Path = RESULTS_DIR / "q2_model_comparison.json"

MODELS_TO_TEST: list[str] = [
    "classroom-llm",
    "qwen2.5:7b",
    "llama3.1:8b",
]

# Fixed controls matching Q2
STUDENT_PROFILE: dict[str, object] = {
    "department": "EE",
    "year": 2,
    "completed_courses": ["EE101", "EE110", "MATH110", "CS101"],
    "interests": ["ai", "programming"],
    "min_credits": 9,
    "max_credits": 15,
}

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


def _check_valid_json(raw_output: str) -> bool:
    """Return True if raw_output parses directly as valid JSON with json.loads()."""
    try:
        parsed = json.loads(raw_output)
        return isinstance(parsed, dict)
    except Exception:
        return False

def _extract_selected_course_ids(raw_output: str) -> list[str] | None:
    """Safely extract selected course IDs from raw LLM JSON for quick inspection."""
    try:
        parsed: dict[str, object | list[dict[str, str]]] = json.loads(raw_output)
        if not isinstance(parsed, dict):
            return None
        selected = parsed.get("selected_courses")
        if not isinstance(selected, list):
            return None
        return [
            item["course_id"].strip()
            for item in selected
            if isinstance(item, dict) and isinstance(item.get("course_id"), str)
        ]
    except Exception:
        return None

def main() -> None:
    courses = load_courses()
    catalog_text = courses_as_text(courses)
    validator = ScheduleValidator(require_programming_course=True)
    service = AIService(use_native_tools=True)

    prompt_text = IMPROVED_PROMPT_TEMPLATE.format(
        department=STUDENT_PROFILE["department"],
        year=STUDENT_PROFILE["year"],
        completed_courses=", ".join(STUDENT_PROFILE["completed_courses"]),
        interests=", ".join(STUDENT_PROFILE["interests"]),
        min_credits=STUDENT_PROFILE["min_credits"],
        max_credits=STUDENT_PROFILE["max_credits"],
        catalog_text=catalog_text,
    )

    results: list[dict[str, object]] = []

    print("=== Running Q2 Three-Model Comparison ===")
    for model_name in MODELS_TO_TEST:
        print(f"\n[TEST] Model: {model_name} ...")
        session = service.create_ephemeral_role_session(
            role_id=f"lab1_compare_{model_name.replace(':', '_')}",
            role_instructions="",
            model_name=model_name,
            allowed_tools=set(),
            use_native_tools=True,
        )

        # Measure end-to-end latency from sending request to receiving complete response
        t_start = time.perf_counter()
        try:
            raw_output = session.send_chat_sync(prompt_text, max_tool_rounds=1)
            elapsed_sec = round(time.perf_counter() - t_start, 3)
            if raw_output is None:
                raise RuntimeError("ChatSession returned None (API error or truncation).")
        except Exception as err:
            elapsed_sec = round(time.perf_counter() - t_start, 3)
            raw_output = ""
            valid_json = False
            validation_dict: dict[str, object] = {
                "valid": False,
                "recalculated_total_credits": None,
                "violations": [f"API error ({err.__class__.__name__}): {err}"],
            }
        else:
            valid_json = _check_valid_json(raw_output)
            selected_ids = _extract_selected_course_ids(raw_output)
            val_result = validator.validate(
                raw_output,
                completed_courses=STUDENT_PROFILE["completed_courses"],
                min_credits=STUDENT_PROFILE["min_credits"],
                max_credits=STUDENT_PROFILE["max_credits"],
                require_programming_course=True,
            )
            validation_dict = val_result.to_dict()

        record: dict[str, object] = {
            "model": model_name,
            "latency_seconds": elapsed_sec,
            "valid_json": valid_json,
            "validator_passed": bool(validation_dict["valid"]),
            "selected_course_ids": selected_ids,
            "raw_output": raw_output,
            "validation": validation_dict,
        }
        results.append(record)

        print(
            f"  -> latency={elapsed_sec:.3f}s | "
            f"valid_json={valid_json} | "
            f"validator_passed={record['validator_passed']} | "
            f"selected={selected_ids} | "
            f"violations={len(validation_dict['violations'])}"
        )

    payload: dict[str, object] = {
        "experiment_controls": {
            "models": MODELS_TO_TEST,
            "temperature": 0.3,
            "student_profile": STUDENT_PROFILE,
            "prompt": prompt_text,
            "catalog_source": "src.utils.data_utils.load_courses() -> data/courses.csv",
        },
        "results": results,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\n[SAVED] Model comparison saved to '{RESULTS_PATH.resolve()}'.")
    print("\n| Model | Latency (s) | Valid JSON | Validator Passed | Selected Courses |")
    print("| :--- | :---: | :---: | :---: | :--- |")
    for r in results:
        selected_str = ", ".join(r["selected_course_ids"]) if r["selected_course_ids"] else "N/A"
        print(
            f"| `{r['model']}` | {r['latency_seconds']:.3f} | "
            f"{'Yes' if r['valid_json'] else 'No'} | "
            f"{'Yes' if r['validator_passed'] else 'No'} |"
            f"{selected_str} |"
        )


if __name__ == "__main__":
    main()