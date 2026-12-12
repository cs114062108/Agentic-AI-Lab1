from __future__ import annotations

import json
import re
from pathlib import Path

from src.agent.agent_service import AIService
from src.utils import Logger, RESULTS_DIR
from src.utils.course_utils import _catalog, _clean_text

TEAM_MODEL = "qwen2.5:7b"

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
    trace: list[dict[str, object | dict[str, object | list[dict[str, object]]]]],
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
            if isinstance(obs.get("results"), list):
                for item in obs["results"]:
                    cid = _clean_text(item.get("course_id"))
                    if cid:
                        observed_courses[cid] = item
            elif isinstance(obs.get("course"), dict):
                item = obs["course"]
                cid = _clean_text(item.get("course_id"))
                if cid:
                    observed_courses[cid] = item

        parsed = step.get("parsed_action")
        if isinstance(parsed, dict) and parsed.get("action") == "finish":
            raw_ids = parsed.get("course_ids") or []
            if isinstance(raw_ids, list):
                cited_ids.extend(_clean_text(x) for x in raw_ids if _clean_text(x))

    # Keep cited IDs that actually appeared in tool observations; fallback to all observed if needed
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

    # Check count
    if len(selected_ids) != 3:
        issues.append(f"Expected exactly 3 courses, but got {len(selected_ids)}.")

    # Check duplicates
    if len(set(selected_ids)) != len(selected_ids):
        issues.append("Duplicate course IDs detected in selected shortlist.")

    # Check existence in real dataset & Blackboard grounding
    for cid in selected_ids:
        real_course = _catalog.get_by_id(cid)
        if real_course is None:
            issues.append(f"Fabricated or non-existent course ID in dataset: '{cid}'.")
            continue
        if cid not in blackboard_candidate_ids:
            issues.append(f"Course ID '{cid}' was not proposed by any specialist on the Blackboard.")

        dept = real_course["department"]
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

    # Check departmental diversity (>= 2 departments)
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


# ==============================================================================
# Main Three-Role Controller
# ==============================================================================
def run_q2_team() -> dict[str, object]:
    student_request = (
        "I like technology and creative media. Suggest three real NTHU "
        "courses from at least two departments. Give a short reason "
        "for each choice."
    )

    # Reuse existing AIService without modifying normal user sessions
    service = AIService(use_native_tools=False)

    # Initialize Shared Blackboard
    blackboard: dict[str, object | list[object] | dict[str, object]] = {
        "student_request": student_request,
        "candidate_ids": [],
        "candidates": {},          # course_id -> normalized summary dict
        "proposed_by": {},         # course_id -> list of specialist role names
        "selected_ids": [],
        "role_inputs": {},         # records exact input received by each role
    }

    # --------------------------------------------------------------------------
    # Step 1: Specialist A (Technology & Computing, max 2 model calls)
    # --------------------------------------------------------------------------
    spec_a_id = "specialist_tech"
    spec_a_task = (
        f"Student Request: {student_request}\n"
        "Search for 2 or 3 real NTHU courses related to technology, computing, or AI."
    )
    blackboard["role_inputs"][spec_a_id] = {
        "system_prompt": SPECIALIST_TECH_PROMPT,
        "user_prompt": spec_a_task,
        "allowed_tools": ["search_courses", "get_course"],
    }

    spec_a_session = service.create_ephemeral_role_session(
        role_id=spec_a_id,
        role_instructions=SPECIALIST_TECH_PROMPT,
        model_name=TEAM_MODEL,
        allowed_tools={"search_courses", "get_course"},
        use_native_tools=False,
    )
    trace_a: list[dict[str, object]] = []
    Logger.info(f"[Q2 Team] Running {spec_a_id} with model [{TEAM_MODEL}] (max 2 model calls)...")
    # max_tool_rounds=2 allows 1 tool call + 1 final finish response = 2 model calls total
    spec_a_answer = spec_a_session.send_chat_sync(
        spec_a_task, max_tool_rounds=2, trace_out=trace_a
    )
    candidates_a = _extract_verified_candidates_from_trace(trace_a)

    for c in candidates_a:
        cid = c["course_id"]
        if cid not in blackboard["candidates"]:
            blackboard["candidate_ids"].append(cid)
            blackboard["candidates"][cid] = c
        blackboard["proposed_by"].setdefault(cid, []).append(spec_a_id)

    # --------------------------------------------------------------------------
    # Step 2: Specialist B (Creative Media & Cross-Department, max 2 model calls)
    # --------------------------------------------------------------------------
    spec_b_id = "specialist_creative_cross"
    spec_b_task = (
        f"Student Request: {student_request}\n"
        "Search for 2 or 3 real NTHU courses in creative media, design, art, or other non-CS departments "
        f"(already proposed IDs to diversify from: {blackboard['candidate_ids']})."
    )
    blackboard["role_inputs"][spec_b_id] = {
        "system_prompt": SPECIALIST_CREATIVE_CROSS_PROMPT,
        "user_prompt": spec_b_task,
        "allowed_tools": ["search_courses", "get_course"],
    }

    spec_b_session = service.create_ephemeral_role_session(
        role_id=spec_b_id,
        role_instructions=SPECIALIST_CREATIVE_CROSS_PROMPT,
        model_name=TEAM_MODEL,
        allowed_tools={"search_courses", "get_course"},
        use_native_tools=False,
    )
    trace_b: list[dict[str, object]] = []
    Logger.info(f"[Q2 Team] Running {spec_b_id} with model [{TEAM_MODEL}] (max 2 calls)...")
    # max_tool_rounds=2 allows 1 tool call + 1 final finish response = 2 model calls total
    spec_b_answer = spec_b_session.send_chat_sync(
        spec_b_task, max_tool_rounds=2, trace_out=trace_b
    )
    candidates_b = _extract_verified_candidates_from_trace(trace_b)

    for c in candidates_b:
        cid = c["course_id"]
        if cid not in blackboard["candidates"]:
            blackboard["candidate_ids"].append(cid)
            blackboard["candidates"][cid] = c
        blackboard["proposed_by"].setdefault(cid, []).append(spec_b_id)

    # --------------------------------------------------------------------------
    # Step 3: LLM Manager (Final Selection, max 1 model call, NO tools)
    # --------------------------------------------------------------------------
    manager_id = "llm_manager"
    blackboard_view_for_manager = {
        "student_request": student_request,
        "candidates": [
            {
                **blackboard["candidates"][cid],
                "proposed_by": blackboard["proposed_by"][cid],
            }
            for cid in blackboard["candidate_ids"]
        ],
    }
    manager_prompt = (
        "Review the Shared Blackboard candidates below and select the final 3 distinct courses "
        "across at least 2 departments:\n\n"
        f"{json.dumps(blackboard_view_for_manager, indent=2, ensure_ascii=False)}"
    )
    blackboard["role_inputs"][manager_id] = {
        "system_prompt": MANAGER_PROMPT,
        "user_prompt": manager_prompt,
        "allowed_tools": [],
    }

    manager_session = service.create_ephemeral_role_session(
        role_id=manager_id,
        role_instructions=MANAGER_PROMPT,
        model_name=TEAM_MODEL,
        allowed_tools=set(),
        use_native_tools=False,
    )

    trace_mgr: list[dict[str, object]] = []
    Logger.info(f"[Q2 Team] Running {manager_id} with model [{TEAM_MODEL}] (1 final call)...")
    manager_session.send_chat_sync(
        manager_prompt, max_tool_rounds=1, trace_out=trace_mgr
    )

    raw_manager_output = str(trace_mgr[0].get("raw_model_output", "")) if trace_mgr else ""
    parsed_mgr_action = trace_mgr[0].get("parsed_action") if trace_mgr else None

    # Extract Manager decision from the `finish` action envelope
    manager_decision: dict[str, object] = {}
    if isinstance(parsed_mgr_action, dict):
        answer_field = parsed_mgr_action.get("answer")
        if isinstance(answer_field, dict):
            manager_decision = answer_field
        elif isinstance(answer_field, str):
            try:
                manager_decision = json.loads(answer_field)
            except Exception:
                manager_decision = {"raw_answer": answer_field}

        # Fallback if model put selected_courses at top level or only populated course_ids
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

    selected_items = manager_decision.get("selected_courses") or []
    selected_ids = [
        _clean_text(item.get("course_id"))
        for item in selected_items
        if isinstance(item, dict) and _clean_text(item.get("course_id"))
    ]
    blackboard["selected_ids"] = selected_ids

    # --------------------------------------------------------------------------
    # Step 4: Python Verification (Honest Failure Reporting if Unmet)
    # --------------------------------------------------------------------------
    verification = verify_final_shortlist(
        selected_ids=selected_ids,
        blackboard_candidate_ids=set(blackboard["candidate_ids"]),
    )

    accepted_ids = [cid for cid in selected_ids if cid in blackboard["candidates"]]
    rejected_ids = [cid for cid in blackboard["candidate_ids"] if cid not in set(selected_ids)]

    results_payload: dict[str, object] = {
        "team_models": {
            spec_a_id: TEAM_MODEL,
            spec_b_id: TEAM_MODEL,
            manager_id: TEAM_MODEL,
        },
        "student_request": student_request,
        "role_prompts": {
            spec_a_id: SPECIALIST_TECH_PROMPT,
            spec_b_id: SPECIALIST_CREATIVE_CROSS_PROMPT,
            manager_id: MANAGER_PROMPT,
        },
        "specialists": {
            spec_a_id: {
                "model_calls_used": len(trace_a),
                "proposed_candidates": candidates_a,
                "final_summary": spec_a_answer,
                "tool_trace": trace_a,
            },
            spec_b_id: {
                "model_calls_used": len(trace_b),
                "proposed_candidates": candidates_b,
                "final_summary": spec_b_answer,
                "tool_trace": trace_b,
            },
        },
        "shared_blackboard": blackboard,
        "manager_decision": {
            "raw_model_output": raw_manager_output,
            "parsed_decision": manager_decision,
            "accepted_candidate_ids": accepted_ids,
            "rejected_candidate_ids": rejected_ids,
        },
        "shortlist_verification": verification,
    }

    def dump_json_file(file_name: str, dat: dict[str, object] | list[object]) -> Path:
        if not file_name.endswith(".json"):
            file_name += ".json"
        output_path: Path = RESULTS_DIR / file_name
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(dat, f, indent=2, ensure_ascii=False)
        return output_path
    
    output_path = dump_json_file("q2_results", results_payload)

    print(f"\n[SAVED] Q2 team results written to '{output_path.resolve()}'.")
    print(f"[BLACKBOARD] Candidate IDs : {blackboard['candidate_ids']}")
    print(f"[MANAGER]    Selected IDs  : {selected_ids}")
    print(f"[CHECK]      Passed        : {verification['passed']} | Issues: {verification['issues']}")

    # Save session history messages
    dump_json_file("q2_spec_a", spec_a_session.histories)
    dump_json_file("q2_spec_b", spec_b_session.histories)
    dump_json_file("q2_manager", manager_session.histories)
    
    return results_payload


if __name__ == "__main__":
    run_q2_team()
