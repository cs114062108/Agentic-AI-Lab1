from __future__ import annotations

import json
from pathlib import Path

from src.agent import AIService
from src.utils import RESULTS_DIR


def run_q1_examples():
    # Switch AgentService to Prompt-Based JSON Action mode (no native `tools=`)
    AgentService = AIService(use_native_tools=False)

    # Example (A): Find courses for an interest
    user_a = "lab_q1_example_a"
    AgentService.reset_user(user_a, auto_save=False)
    request_a = "I am interested in machine learning. Please find 1 or 2 relevant courses for me."

    trace_a: list[dict[str, object | dict[str, object]]] = []
    answer_a = AgentService.chat_engage_sync(
        user_id=user_a,
        prompt=request_a,
        auto_save=False,
        user_name=user_a,
        max_tool_rounds=4,
        trace_out=trace_a,
    )

    final_action_a = trace_a[-1].get("parsed_action") if trace_a else None
    status_a = (
        "finished"
        if (final_action_a and final_action_a.get("action") == "finish")
        else "max_calls_or_error"
    )

    # Extract an exact course ID found in Example A
    discovered_id = ""
    if final_action_a and final_action_a.get("course_ids"):
        discovered_id = str(final_action_a["course_ids"][0])
    else:
        for step in trace_a:
            obs = step.get("tool_observation")
            if isinstance(obs, dict) and obs.get("results"):
                discovered_id = str(obs["results"][0]["course_id"])
                break

    if not discovered_id:
        discovered_id = "CS 135501"

    # Example (B): Ask about the exact course ID discovered in Example A
    user_b = "lab_q1_example_b"
    AgentService.reset_user(user_b, auto_save=False)
    request_b = f"Please give me the exact details (credits, schedule/room, and cancellation status) for course {discovered_id}."

    trace_b: list[dict[str, object | dict[str, object]]] = []
    answer_b = AgentService.chat_engage_sync(
        user_id=user_b,
        prompt=request_b,
        auto_save=False,
        user_name=user_b,
        max_tool_rounds=4,
        trace_out=trace_b,
    )

    final_action_b = trace_b[-1].get("parsed_action") if trace_b else None
    status_b = (
        "finished"
        if (final_action_b and final_action_b.get("action") == "finish")
        else "max_calls_or_error"
    )

    output_path: Path = RESULTS_DIR / "q1_results.json"
    output_payload = {
        "model_name": AgentService.model_name,
        "mode": "prompt_based_json_actions",
        "snapshot_source": "data/raw_course_snapshot.json",
        "department_extraction_rule": "Skip optional 5-digit semester prefix (e.g., '11510') and capture leading uppercase alphabetic department code (regex: ^(?:\\d{5})?\\s*([A-Z]+)).",
        "example_a_interest_search": {
            "user_request": request_a,
            "final_status": status_a,
            "total_model_calls": len(trace_a),
            "final_answer": answer_a,
            "steps": trace_a,
        },
        "example_b_exact_course_lookup": {
            "user_request": request_b,
            "final_status": status_b,
            "total_model_calls": len(trace_b),
            "final_answer": answer_b,
            "steps": trace_b,
        },
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print(f"[SAVED] Q1 results written to '{output_path.resolve()}'.")

    AgentService.save_chat_histories(user_id=user_a, file_name="q1_conversation_a")
    AgentService.save_chat_histories(user_id=user_b, file_name="q1_conversation_b")


if __name__ == "__main__":
    run_q1_examples()