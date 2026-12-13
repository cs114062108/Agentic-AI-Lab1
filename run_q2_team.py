from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

from src.agent.agent_service import AIService
from src.utils import Logger, RESULTS_DIR
from src.utils.course_utils import _catalog, _clean_text

if TYPE_CHECKING:
    from src.chats.chat_session import ChatSession

# Arg parser for models
AVAILABLE_MODELS = ["llama3.1:8b", "qwen2.5:7b", "qwen3-14b"]
TEAM_MODEL = "qwen2.5:7b"

parser = argparse.ArgumentParser(description="Three Role Agent Team")
parser.add_argument(
    "--model-a", type=str,
    default=TEAM_MODEL,
    choices=AVAILABLE_MODELS,
    help="The model of specialist A (used in mixed mode or q2)"
)
parser.add_argument(
    "--model-b", type=str,
    default=TEAM_MODEL,
    choices=AVAILABLE_MODELS,
    help="The model of specialist B (used in mixed mode or q2)"
)
parser.add_argument(
    "--model-m", type=str,
    default=TEAM_MODEL,
    choices=AVAILABLE_MODELS,
    help="The model of manager LLM (used in mixed mode or q2)"
)
parser.add_argument(
    "--q-name", type=str,
    default="q2",
    choices=["q2", "q4"],
    help="The name of Q, 'q2' or 'q4'"
)
args = parser.parse_args()

SPEC_A_MODEL: str = args.model_a
SPEC_B_MODEL: str = args.model_b
MANAGER_MODEL: str = args.model_m
Q_NAME: str = args.q_name

# ==============================================================================
# Role System Prompts
# ==============================================================================
SPECIALIST_TECH_PROMPT = """You are Specialist A (Core Technology & Computing Searcher) in a course advising team.
Your responsibility is to search for real NTHU courses directly related to technology, computing, or artificial intelligence.

Rules:
- You have a strict budget of at most TWO (2) model calls total:
  * Turn 1: Call `search_courses` ONCE using a SINGLE short keyword (e.g., query="computing" or query="intelligence") OR a SINGLE department code (e.g., department="CS" or department="EECS"). NEVER pass comma-separated keywords or multiple departments.
  * Turn 2: Immediately finish using the real course IDs returned by Turn 1.
- When finishing, return ONLY valid single-line JSON in this exact format (no raw newlines inside string values):
  {"action": "finish", "course_ids": ["<real_id_1>", "<real_id_2>"], "answer": "<concise single-line summary of proposed courses>"}
- Never invent or alter course IDs; use exact `course_id` strings returned by the tool observation.
"""

SPECIALIST_CREATIVE_CROSS_PROMPT = """You are Specialist B (Creative Media & Cross-Department Explorer) in a course advising team.
Your responsibility is to search for real NTHU courses in creative media, design, arts, or interdisciplinary departments outside pure CS.

Rules:
- You have a strict budget of at most TWO (2) model calls total:
  * Turn 1: Call `search_courses` ONCE using a SINGLE short word like query="design" or query="art" (DO NOT search multi-word phrases like "creative media" which return 0 matches).
  * Turn 2: Immediately finish using the real course IDs returned by Turn 1.
- Ensure your candidates bring departmental diversity compared to core CS courses.
- When finishing, return ONLY valid single-line JSON in this exact format (no raw newlines inside string values):
  {"action": "finish", "course_ids": ["<real_id_1>", "<real_id_2>"], "answer": "<concise single-line summary of proposed courses>"}
- Never invent or alter course IDs; use exact `course_id` strings returned by the tool observation.
"""

MANAGER_PROMPT = """You are the LLM Manager of a three-role university course advising team.
You have NO search tools. You must select a final shortlist of THREE (3) distinct real courses strictly from the candidates on the Shared Blackboard.

Selection Requirements:
1. Select exactly 3 distinct course IDs from the provided candidate list.
2. The 3 selected courses MUST span at least TWO (2) different departments.
3. Do NOT invent, modify, or guess any course IDs not present in the Blackboard candidates.
4. Provide a short single-line reason for each selected course based on the student's interests and Blackboard metadata.

Output Format:
When finishing, return ONLY valid JSON in the required finish envelope:
{
  "action": "finish",
  "course_ids": ["<exact_id_1>", "<exact_id_2>", "<exact_id_3>"],
  "answer": {
    "selected_courses": [
      {"course_id": "<exact_id_from_blackboard>", "department": "<dept>", "reason": "<short reason>"},
      {"course_id": "<exact_id_from_blackboard>", "department": "<dept>", "reason": "<short reason>"},
      {"course_id": "<exact_id_from_blackboard>", "department": "<dept>", "reason": "<short reason>"}
    ],
    "rejected_notes": "<brief explanation of why other candidates were not selected>"
  }
}
"""


# ==============================================================================
# Helper Functions for Candidate Extraction & Shortlist Verification
# ==============================================================================
def _extract_verified_candidates_from_trace(
    trace: list[dict[str, object]],
) -> list[dict[str, object]]:
    """
    Extract real course records observed in tool outputs and cross-check any IDs
    cited in the specialist's final JSON action against actual tool observations.
    """
    observed_courses: dict[str, dict[str, object]] = {}
    cited_ids: list[str] = []

    for step in trace:
        obs = step.get("tool_observation")
        if isinstance(obs, dict):
            results = obs.get("results")
            if isinstance(results, list):
                for item in results:
                    if isinstance(item, dict):
                        cid = _clean_text(item.get("course_id"))
                        if cid:
                            observed_courses[cid] = item
            course_obj = obs.get("course")
            if isinstance(course_obj, dict):
                cid = _clean_text(course_obj.get("course_id"))
                if cid:
                    observed_courses[cid] = course_obj

        parsed = step.get("parsed_action")
        if isinstance(parsed, dict) and parsed.get("action") == "finish":
            raw_ids = parsed.get("course_ids") or []
            if isinstance(raw_ids, list):
                cited_ids.extend(_clean_text(x) for x in raw_ids if _clean_text(x))

    verified: list[dict[str, object]] = []
    seen: set[str] = set()
    for cid in cited_ids:
        if cid in observed_courses and cid not in seen:
            verified.append(observed_courses[cid])
            seen.add(cid)

    if not verified:
        for cid, info in observed_courses.items():
            if cid not in seen:
                verified.append(info)
                seen.add(cid)

    return verified


def _count_tool_calls(trace: list[dict[str, object]]) -> int:
    return sum(1 for step in trace if step.get("tool_name") is not None)


def verify_final_shortlist(
    selected_ids: list[str],
    blackboard_candidate_ids: set[str],
) -> dict[str, object]:
    """
    Independently verify the Manager's final shortlist in Python:
    1. Every selected ID exists in the real NTHU dataset (and came from Blackboard).
    2. Selected IDs are distinct (no duplicates).
    3. At least two distinct departments are represented.
    4. Exact count check (3 courses).
    Report any unmet conditions honestly without manually inserting courses.
    """
    issues: list[str] = []
    resolved_records: list[dict[str, object]] = []
    departments: set[str] = set()

    if len(selected_ids) != 3:
        issues.append(f"Expected exactly 3 courses, but got {len(selected_ids)}.")

    if len(set(selected_ids)) != len(selected_ids):
        issues.append("Duplicate course IDs detected in selected shortlist.")

    for cid in selected_ids:
        real_course = _catalog.get_by_id(cid)
        if real_course is None:
            issues.append(f"Fabricated or non-existent course ID in dataset: '{cid}'.")
            continue
        if cid not in blackboard_candidate_ids:
            issues.append(f"Course ID '{cid}' was not proposed by any specialist on the Blackboard.")

        dept = str(real_course["department"])
        departments.add(dept)
        resolved_records.append(
            {
                "course_id": real_course["course_id"],
                "department": dept,
                "title_zh": real_course["title_zh"],
                "title_en": real_course["title_en"],
                "credits": real_course["credits"],
            }
        )

    if len(departments) < 2:
        issues.append(
            f"Insufficient departmental diversity: found {len(departments)} department(s) {sorted(departments)}, require at least 2."
        )

    passed = len(issues) == 0
    return {
        "passed": passed,
        "selected_count": len(selected_ids),
        "distinct_count": len(set(selected_ids)),
        "departments_represented": sorted(departments),
        "department_count": len(departments),
        "issues": issues,
        "verified_courses": resolved_records,
    }


def dump_json_file(file_name: str, dat: dict[str, object] | list[object]) -> Path:
    if not file_name.endswith(".json"):
        file_name += ".json"
    output_path: Path = RESULTS_DIR / file_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(dat, f, indent=2, ensure_ascii=False)
    return output_path


# ==============================================================================
# Core Single-Run Three-Role Team Execution (with Latency & Call Metrics)
# ==============================================================================
def execute_team_run(
    spec_a_model: str,
    spec_b_model: str,
    manager_model: str,
    save_prefix: str = "q2",
) -> dict[str, object]:
    student_request = (
        "I like technology and creative media. Suggest three real NTHU "
        "courses from at least two departments. Give a short reason "
        "for each choice."
    )

    service = AIService(use_native_tools=False)

    candidate_ids: list[str] = []
    candidates: dict[str, dict[str, object]] = {}
    proposed_by: dict[str, list[str]] = {}
    role_inputs: dict[str, dict[str, object]] = {}

    blackboard: dict[str, object] = {
        "student_request": student_request,
        "candidate_ids": candidate_ids,
        "candidates": candidates,
        "proposed_by": proposed_by,
        "selected_ids": [],
        "role_inputs": role_inputs,
    }

    t_team_start = time.perf_counter()

    # --------------------------------------------------------------------------
    # Step 1: Specialist A (Technology & Computing, max 2 model calls)
    # --------------------------------------------------------------------------
    spec_a_id = "specialist_tech"
    spec_a_task = (
        f"Student Request: {student_request}\n"
        "Search for 2 or 3 real NTHU courses related to technology, computing, or AI."
    )
    role_inputs[spec_a_id] = {
        "system_prompt": SPECIALIST_TECH_PROMPT,
        "user_prompt": spec_a_task,
        "allowed_tools": ["search_courses", "get_course"],
    }

    spec_a_session = service.create_ephemeral_role_session(
        role_id=spec_a_id,
        role_instructions=SPECIALIST_TECH_PROMPT,
        model_name=spec_a_model,
        allowed_tools={"search_courses", "get_course"},
        use_native_tools=False,
    )
    trace_a: list[dict[str, object]] = []
    Logger.info(f"[{save_prefix.upper()}] Running {spec_a_id} with model [{spec_a_model}]...")
    t_a0 = time.perf_counter()
    spec_a_answer = spec_a_session.send_chat_sync(
        spec_a_task, max_tool_rounds=2, trace_out=trace_a
    )
    latency_a = round(time.perf_counter() - t_a0, 3)
    candidates_a = _extract_verified_candidates_from_trace(trace_a)
    Logger.info(f"Specialist A latency: {latency_a}")

    for c in candidates_a:
        cid = str(c["course_id"])
        if cid not in candidates:
            candidate_ids.append(cid)
            candidates[cid] = c
        proposed_by.setdefault(cid, []).append(spec_a_id)

    # --------------------------------------------------------------------------
    # Step 2: Specialist B (Creative Media & Cross-Department, max 2 model calls)
    # --------------------------------------------------------------------------
    spec_b_id = "specialist_creative_cross"
    spec_b_task = (
        f"Student Request: {student_request}\n"
        "Search for 2 or 3 real NTHU courses in creative media, design, art, or other non-CS departments "
        f"(already proposed IDs to diversify from: {candidate_ids})."
    )
    role_inputs[spec_b_id] = {
        "system_prompt": SPECIALIST_CREATIVE_CROSS_PROMPT,
        "user_prompt": spec_b_task,
        "allowed_tools": ["search_courses", "get_course"],
    }

    spec_b_session = service.create_ephemeral_role_session(
        role_id=spec_b_id,
        role_instructions=SPECIALIST_CREATIVE_CROSS_PROMPT,
        model_name=spec_b_model,
        allowed_tools={"search_courses", "get_course"},
        use_native_tools=False,
    )
    trace_b: list[dict[str, object]] = []
    Logger.info(f"[{save_prefix.upper()}] Running {spec_b_id} with model [{spec_b_model}]...")
    t_b0 = time.perf_counter()
    spec_b_answer = spec_b_session.send_chat_sync(
        spec_b_task, max_tool_rounds=2, trace_out=trace_b
    )
    latency_b = round(time.perf_counter() - t_b0, 3)
    candidates_b = _extract_verified_candidates_from_trace(trace_b)
    Logger.info(f"Specialist B latency: {latency_b}")

    for c in candidates_b:
        cid = str(c["course_id"])
        if cid not in candidates:
            candidate_ids.append(cid)
            candidates[cid] = c
        proposed_by.setdefault(cid, []).append(spec_b_id)

    # --------------------------------------------------------------------------
    # Step 3: LLM Manager (Final Selection, max 1 model call, NO tools)
    # --------------------------------------------------------------------------
    manager_id = "llm_manager"
    blackboard_view_for_manager = {
        "student_request": student_request,
        "candidates": [
            {
                **candidates[cid],
                "proposed_by": proposed_by[cid],
            }
            for cid in candidate_ids
        ],
    }
    manager_prompt = (
        "Review the Shared Blackboard candidates below and select the final 3 distinct courses "
        "across at least 2 departments:\n\n"
        f"{json.dumps(blackboard_view_for_manager, indent=2, ensure_ascii=False)}"
    )
    role_inputs[manager_id] = {
        "system_prompt": MANAGER_PROMPT,
        "user_prompt": manager_prompt,
        "allowed_tools": [],
    }

    manager_session = service.create_ephemeral_role_session(
        role_id=manager_id,
        role_instructions=MANAGER_PROMPT,
        model_name=manager_model,
        allowed_tools=set(),
        use_native_tools=False,
    )

    trace_mgr: list[dict[str, object]] = []
    Logger.info(f"[{save_prefix.upper()}] Running {manager_id} with model [{manager_model}]...")
    t_m0 = time.perf_counter()
    manager_session.send_chat_sync(
        manager_prompt, max_tool_rounds=1, trace_out=trace_mgr
    )
    latency_mgr = round(time.perf_counter() - t_m0, 3)
    Logger.info(f"Manager LLM latency: {latency_mgr}")

    total_latency = round(time.perf_counter() - t_team_start, 3)
    Logger.info(f"Total latency: {total_latency}")

    raw_manager_output = str(trace_mgr[0].get("raw_model_output", "")) if trace_mgr else ""
    parsed_mgr_action = trace_mgr[0].get("parsed_action") if trace_mgr else None

    manager_decision: dict[str, object] = {}
    if isinstance(parsed_mgr_action, dict):
        answer_field = parsed_mgr_action.get("answer")
        if isinstance(answer_field, dict):
            manager_decision = answer_field
        elif isinstance(answer_field, str):
            try:
                manager_decision = json.loads(answer_field, strict=False)
            except Exception:
                manager_decision = {"raw_answer": answer_field}

        if not manager_decision.get("selected_courses"):
            if isinstance(parsed_mgr_action.get("selected_courses"), list):
                manager_decision["selected_courses"] = parsed_mgr_action["selected_courses"]
            elif isinstance(parsed_mgr_action.get("course_ids"), list):
                manager_decision["selected_courses"] = [
                    {"course_id": cid, "reason": ""} for cid in parsed_mgr_action["course_ids"]
                ]
    else:
        manager_decision = {
            "parse_error": trace_mgr[0].get("error", "Failed to parse manager JSON") if trace_mgr else "No trace",
            "raw_output": raw_manager_output,
            "selected_courses": [],
        }

    selected_items = manager_decision.get("selected_courses")
    selected_ids: list[str] = []
    if isinstance(selected_items, list):
        for item in selected_items:
            if isinstance(item, dict):
                cid = _clean_text(item.get("course_id"))
                if cid:
                    selected_ids.append(cid)

    blackboard["selected_ids"] = selected_ids

    # --------------------------------------------------------------------------
    # Step 4: Python Verification & Metrics Aggregation
    # --------------------------------------------------------------------------
    verification = verify_final_shortlist(
        selected_ids=selected_ids,
        blackboard_candidate_ids=set(candidate_ids),
    )

    accepted_ids = [cid for cid in selected_ids if cid in candidates]
    rejected_ids = [cid for cid in candidate_ids if cid not in set(selected_ids)]

    tool_calls_a = _count_tool_calls(trace_a)
    tool_calls_b = _count_tool_calls(trace_b)
    tool_calls_mgr = _count_tool_calls(trace_mgr)

    total_model_calls = len(trace_a) + len(trace_b) + len(trace_mgr)
    total_tool_calls = tool_calls_a + tool_calls_b + tool_calls_mgr

    # Save individual session histories
    def save_session_histories(file_name: str, chat_session: ChatSession):
        dat: dict[str, object] = {
            "model_name": chat_session.model_name,
            "user_id": chat_session.user_id,
            "histories": chat_session.histories,
        }
        dump_json_file(file_name, dat)

    save_session_histories(f"{save_prefix}_spec_a", spec_a_session)
    save_session_histories(f"{save_prefix}_spec_b", spec_b_session)
    save_session_histories(f"{save_prefix}_manager", manager_session)

    return {
        "team_models": {
            spec_a_id: spec_a_model,
            spec_b_id: spec_b_model,
            manager_id: manager_model,
        },
        "student_request": student_request,
        "metrics": {
            "goal_success": verification["passed"],
            "grounded_selected_ids": [v["course_id"] for v in verification["verified_courses"]],
            "grounded_count": len(verification["verified_courses"]),
            "departments_represented": verification["departments_represented"],
            "total_model_calls": total_model_calls,
            "total_tool_calls": total_tool_calls,
            "total_latency_sec": total_latency,
            "per_role_latency_sec": {
                spec_a_id: latency_a,
                spec_b_id: latency_b,
                manager_id: latency_mgr,
            },
        },
        "role_prompts": {
            spec_a_id: SPECIALIST_TECH_PROMPT,
            spec_b_id: SPECIALIST_CREATIVE_CROSS_PROMPT,
            manager_id: MANAGER_PROMPT,
        },
        "specialists": {
            spec_a_id: {
                "model": spec_a_model,
                "model_calls_used": len(trace_a),
                "tool_calls_used": tool_calls_a,
                "latency_sec": latency_a,
                "proposed_candidates": candidates_a,
                "final_summary": spec_a_answer,
                "tool_trace": trace_a,
            },
            spec_b_id: {
                "model": spec_b_model,
                "model_calls_used": len(trace_b),
                "tool_calls_used": tool_calls_b,
                "latency_sec": latency_b,
                "proposed_candidates": candidates_b,
                "final_summary": spec_b_answer,
                "tool_trace": trace_b,
            },
        },
        "shared_blackboard": blackboard,
        "manager_decision": {
            "model": manager_model,
            "model_calls_used": len(trace_mgr),
            "latency_sec": latency_mgr,
            "raw_model_output": raw_manager_output,
            "parsed_decision": manager_decision,
            "accepted_candidate_ids": accepted_ids,
            "rejected_candidate_ids": rejected_ids,
        },
        "shortlist_verification": verification,
    }


def main():
    if Q_NAME == "q2":
        Logger.info(f"Running single Q2 team: A=[{SPEC_A_MODEL}], B=[{SPEC_B_MODEL}], M=[{MANAGER_MODEL}]")
        payload = execute_team_run(
            spec_a_model=SPEC_A_MODEL,
            spec_b_model=SPEC_B_MODEL,
            manager_model=MANAGER_MODEL,
            save_prefix="q2",
        )
        out_path = dump_json_file("q2_results", payload)
        print(f"\n[SAVED] Q2 team results written to '{out_path.resolve()}'.")
        print(f"[METRICS] {json.dumps(payload['metrics'], ensure_ascii=False)}")
        return

    # Q4: Run Configuration U (Uniform qwen2.5:7b) vs Configuration M (Mixed) on identical request
    Logger.info("=== Q4 Configuration U (Uniform: all qwen2.5:7b) ===")
    config_u_run = execute_team_run(
        spec_a_model="qwen2.5:7b",
        spec_b_model="qwen2.5:7b",
        manager_model="qwen2.5:7b",
        save_prefix="q4_uniform",
    )

    Logger.info(f"=== Q4 Configuration M (Mixed: A={SPEC_A_MODEL}, B={SPEC_B_MODEL}, M={MANAGER_MODEL}) ===")
    config_m_run = execute_team_run(
        spec_a_model=SPEC_A_MODEL,
        spec_b_model=SPEC_B_MODEL,
        manager_model=MANAGER_MODEL,
        save_prefix="q4_mixed",
    )

    u_metrics = config_u_run["metrics"]
    m_metrics = config_m_run["metrics"]

    q4_payload: dict[str, object] = {
        "student_request": config_u_run["student_request"],
        "fixed_controls": {
            "temperature": 0.2,
            "max_model_calls_per_specialist": 2,
            "max_model_calls_manager": 1,
            "snapshot": "data/raw_course_snapshot.json",
            "prompts_and_tools_identical": True,
        },
        "role_to_model_maps": {
            "configuration_u_uniform": config_u_run["team_models"],
            "configuration_m_mixed": config_m_run["team_models"],
        },
        "tradeoff_comparison": {
            "configuration_u_uniform": u_metrics,
            "configuration_m_mixed": m_metrics,
            "latency_diff_sec_M_minus_U": round(
                float(m_metrics["total_latency_sec"]) - float(u_metrics["total_latency_sec"]), 3
            ),
        },
        "configuration_u_run": config_u_run,
        "configuration_m_run": config_m_run,
    }

    out_path = dump_json_file("q4_results", q4_payload)
    print(f"\n[SAVED] Q4 comparison results written to '{out_path.resolve()}'.")
    print(f"[CONFIG U] {json.dumps(u_metrics, ensure_ascii=False)}")
    print(f"[CONFIG M] {json.dumps(m_metrics, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
