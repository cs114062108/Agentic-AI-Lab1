from __future__ import annotations

import json
from pathlib import Path

from src.agent.agent_service import AIService
from src.utils.data_utils import RESULTS_DIR, courses_as_text, load_courses
from src.validate import ScheduleValidator

RESULTS_HISTORY_PATH: Path = RESULTS_DIR / "q3_history.json"
MAX_ATTEMPTS: int = 4  # Allowed range by Q3: 3..5 (1 initial generation + up to 3 repairs)


def _extract_selected_course_ids(raw_output: str) -> list[str] | None:
    """Safely extract selected course IDs from raw LLM JSON for quick inspection."""
    try:
        parsed = json.loads(raw_output)
        if not isinstance(parsed, dict):
            return None
        selected = parsed.get("selected_courses")
        if not isinstance(selected, list):
            return None
        ids: list[str] = []
        for item in selected:
            if isinstance(item, dict) and isinstance(item.get("course_id"), str):
                ids.append(item["course_id"].strip())
        return ids
    except Exception:
        return None


def _build_initial_prompt(
    *,
    profile: dict[str, object],
    catalog_text: str,
    extra_requirements: list[str],
) -> str:
    completed_str = ", ".join(profile["completed_courses"]) or "None"
    interests_str = ", ".join(profile["interests"]) or "None"
    extra_block = "\n".join(f"- {req}" for req in extra_requirements) if extra_requirements else "- None"

    return f"""You are a strict university course-planning assistant.
Your output will be parsed directly by `json.loads()` and verified by a Python validator.

Output Rules:
1. Return ONLY a raw JSON object (NO markdown ```json fences, NO extra text before or after).
2. Follow this exact schema:
{{
  "student_profile": {{
    "department": "{profile['department']}",
    "year": {profile['year']}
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

Hard Constraints:
1. Use ONLY exact `course_id` values present in the Course Catalog below.
2. Do NOT duplicate any course_id.
3. Do NOT select any course already in Completed Courses: {completed_str}.
4. Every prerequisite of a selected course MUST already be in Completed Courses ({completed_str}).
   A course selected in the same schedule does NOT satisfy prerequisites.
5. Include ALL uncompleted required courses for department={profile['department']}, recommended_year={profile['year']}.
6. Include at least ONE course with category=='programming'.
7. Ensure NO two selected courses overlap in day and start_time..end_time.
8. Sum credits accurately and ensure total_credits is between {profile['min_credits']} and {profile['max_credits']}.
{extra_block}

Student Profile:
- Department: {profile['department']}
- Academic Year: {profile['year']}
- Completed Courses: {completed_str}
- Interests: {interests_str}
- Credit Range: {profile['min_credits']} to {profile['max_credits']}

Course Catalog:
{catalog_text}
"""


def _build_repair_prompt(violations: list[str], recalculated_credits: int | None) -> str:
    violations_text = "\n".join(f"- {v}" for v in violations)
    return f"""Your previous schedule was REJECTED by the Python validator.

Recalculated Total Credits: {recalculated_credits}
Validation Violations:
{violations_text}

Repair Strategy:
- Do NOT drop valid required courses or programming courses just to make room for another course.
- If your total credits are still below the maximum allowed, ADD the missing course instead of replacing an existing valid one.

Please repair the schedule so that ALL constraints are satisfied (do NOT drop any required constraints or special requests).
Return ONLY the corrected raw JSON object (no markdown fences, no extra text)."""


def run_gvr_case(
    *,
    case_name: str,
    service: AIService,
    validator: ScheduleValidator,
    catalog_text: str,
    profile: dict[str, object],
    extra_requirements: list[str],
    required_course_ids: list[str] | None = None,
    unavailable_times: list[dict[str, str]] | None = None,
    max_attempts: int = MAX_ATTEMPTS,
) -> dict[str, object]:
    """Execute one Generate-Validate-Repair loop using an isolated ChatSession."""
    model_name = str(service.model_name)
    session = service.create_ephemeral_role_session(
        role_id=f"lab1_q3_{case_name}",
        role_instructions="",
        model_name=model_name,
        allowed_tools=set(),
        use_native_tools=True,
    )

    attempts: list[dict[str, object]] = []
    final_success = False
    final_schedule_ids: list[str] | None = None
    next_prompt = _build_initial_prompt(
        profile=profile,
        catalog_text=catalog_text,
        extra_requirements=extra_requirements,
    )

    print(f"\n=== Running Q3 Case: '{case_name}' (max_attempts={max_attempts}) ===")

    for attempt_idx in range(1, max_attempts + 1):
        print(f"  [Attempt {attempt_idx}/{max_attempts}] Calling LLM...")
        raw_output = session.send_chat_sync(next_prompt, max_tool_rounds=1)

        if raw_output is None:
            raw_output = ""
            validation_dict: dict[str, object] = {
                "valid": False,
                "recalculated_total_credits": None,
                "violations": ["ChatSession returned None (API error or truncation)."],
            }
            selected_ids = None
        else:
            selected_ids = _extract_selected_course_ids(raw_output)
            val_result = validator.validate(
                raw_output,
                completed_courses=profile["completed_courses"],
                min_credits=profile["min_credits"],
                max_credits=profile["max_credits"],
                required_course_ids=required_course_ids,
                unavailable_times=unavailable_times,
                require_programming_course=True,
            )
            validation_dict = val_result.to_dict()

        is_valid = bool(validation_dict["valid"])
        print(
            f"     -> valid={is_valid}, "
            f"selected={selected_ids}, "
            f"credits={validation_dict['recalculated_total_credits']}, "
            f"violations={len(validation_dict['violations'])}"
        )

        feedback_msg: str | None = None
        if not is_valid and attempt_idx < max_attempts:
            feedback_msg = _build_repair_prompt(
                validation_dict["violations"],
                validation_dict["recalculated_total_credits"],
            )
            next_prompt = feedback_msg

        attempts.append(
            {
                "attempt": attempt_idx,
                "selected_course_ids": selected_ids,
                "raw_output": raw_output,
                "validation": validation_dict,
                "feedback_sent_to_llm": feedback_msg,
            }
        )

        if is_valid:
            final_success = True
            final_schedule_ids = selected_ids
            break

    # Save raw ChatSession messages JSON separately
    messages_path = RESULTS_DIR / f"q3_{case_name}_messages.json"
    messages_payload = {
        "case_name": case_name,
        "model_name": model_name,
        "success": final_success,
        "total_attempts": len(attempts),
        "messages": session.histories,
    }
    messages_path.parent.mkdir(parents=True, exist_ok=True)
    with messages_path.open("w", encoding="utf-8") as f:
        json.dump(messages_payload, f, indent=2, ensure_ascii=False)
    print(f"  [SAVED] Raw messages written to '{messages_path.resolve()}'.")

    return {
        "case_name": case_name,
        "student_profile": profile,
        "extra_requirements": extra_requirements,
        "required_course_ids_override": required_course_ids,
        "unavailable_times": unavailable_times,
        "max_attempts": max_attempts,
        "attempts_used": len(attempts),
        "success": final_success,
        "status_message": (
            f"Valid schedule found on attempt {len(attempts)}."
            if final_success
            else f"Failed to produce a valid schedule within {max_attempts} attempts."
        ),
        "final_selected_course_ids": final_schedule_ids,
        "raw_messages_file": str(messages_path.name),
        "attempts": attempts,
    }


def main() -> None:
    courses = load_courses()
    catalog_text = courses_as_text(courses)
    validator = ScheduleValidator(require_programming_course=True)
    service = AIService(use_native_tools=True)

    # 1. Feasible Case (same profile that caused missing EE202 in Q2!)
    feasible_profile: dict[str, object] = {
        "department": "EE",
        "year": 2,
        "completed_courses": ["EE101", "EE110", "MATH110", "CS101"],
        "interests": ["ai", "programming"],
        "min_credits": 9,
        "max_credits": 15,
    }
    feasible_result = run_gvr_case(
        case_name="feasible",
        service=service,
        validator=validator,
        catalog_text=catalog_text,
        profile=feasible_profile,
        extra_requirements=[
            "Include at least one programming course (category=='programming')."
        ],
        required_course_ids=None,  # Default: EE201, EE202, EE210
        unavailable_times=None,
    )

    # 2. Infeasible Case (AI301 is Fri 14:00-17:00, but Friday afternoon must remain free)
    infeasible_profile: dict[str, object] = {
        "department": "EE",
        "year": 3,
        "completed_courses": [
            "EE101", "EE110", "MATH110", "CS101",
            "EE201", "EE202", "EE210", "MATH210", "AI201",
        ],
        "interests": ["ai", "programming"],
        "min_credits": 6,
        "max_credits": 15,
    }
    infeasible_result = run_gvr_case(
        case_name="infeasible",
        service=service,
        validator=validator,
        catalog_text=catalog_text,
        profile=infeasible_profile,
        extra_requirements=[
            "AI301 must be included, but Friday afternoon (Fri 12:00-18:00) must remain free.",
            "Keep BOTH requirements active; do NOT remove either requirement.",
        ],
        required_course_ids=["AI301"],
        unavailable_times=[
            {
                "day": "Fri",
                "start_time": "12:00",
                "end_time": "18:00",
                "label": "Friday afternoon must remain free",
            }
        ],
    )

    history_payload: dict[str, object] = {
        "model_name": str(service.model_name),
        "max_attempts": MAX_ATTEMPTS,
        "cases": {
            "feasible": feasible_result,
            "infeasible": infeasible_result,
        },
    }

    RESULTS_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_HISTORY_PATH.open("w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2, ensure_ascii=False)

    print(f"\n[SAVED] Q3 history written to '{RESULTS_HISTORY_PATH.resolve()}'.")


if __name__ == "__main__":
    main()