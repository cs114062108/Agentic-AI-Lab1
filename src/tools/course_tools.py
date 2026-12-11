from __future__ import annotations

import json
import re
from pathlib import Path

from src.extension import ExtensionEngine, ToolCog
from src.utils import Logger, ToolType, DATA_DIR

SNAPSHOT_PATH: Path = DATA_DIR / "raw_course_snapshot.json"

def _clean_text(value: object) -> str:
    """Safely normalize None, tabs, newlines, and extra whitespace."""
    if value is None:
        return ""
    text = str(value)
    text = re.sub(r"[\t\r\n]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_department(course_id: str) -> str:
    """
    Extract department prefix from NTHU course ID.
    Rule: Skip the optional 5-digit semester prefix (e.g., '11510') and capture
    the leading uppercase alphabetic department code before course digits/spaces
    (e.g., '11510AES 450100' -> 'AES', '11510CS  135501' -> 'CS', 'CS 135501' -> 'CS').
    """
    cleaned_id = _clean_text(course_id).upper()
    match = re.match(r"^(?:\d{5})?\s*([A-Z]+)", cleaned_id)
    return match.group(1) if match else "UNKNOWN"


class _CourseCatalogCache:
    """Lazy-loaded in-memory index for cached NTHU course snapshot."""

    def __init__(self, snapshot_path: Path = SNAPSHOT_PATH):
        self.snapshot_path = snapshot_path
        self._courses: list[dict[str, object]] | None = None
        self._id_index: dict[str, dict[str, object]] = {}

    @staticmethod
    def normalize_id_key(course_id: str) -> str:
        return re.sub(r"\s+", "", _clean_text(course_id).upper())

    def ensure_loaded(self) -> list[dict[str, object]]:
        if self._courses is not None:
            return self._courses

        if not self.snapshot_path.exists():
            raise FileNotFoundError(
                f"Course snapshot not found at '{self.snapshot_path}'."
            )

        with self.snapshot_path.open("r", encoding="utf-8") as f:
            payload: dict[str, object] = json.load(f)

        raw_records = payload.get("records", [])
        courses: list[dict[str, object]] = []
        self._id_index.clear()

        for rec in raw_records:
            if not isinstance(rec, dict):
                continue

            course_id = _clean_text(rec.get("科號"))
            if not course_id:
                continue

            title_zh = _clean_text(rec.get("課程中文名稱"))
            title_en = _clean_text(rec.get("課程英文名稱"))
            credits_raw = _clean_text(rec.get("學分數"))
            room_time = _clean_text(rec.get("教室與上課時間"))
            cancel_note = _clean_text(rec.get("停開註記"))

            try:
                f_val = float(credits_raw)
                credits_val: int | float | str = int(f_val) if f_val.is_integer() else f_val
            except (ValueError, TypeError):
                credits_val = credits_raw

            normalized = {
                "course_id": course_id,
                "department": extract_department(course_id),
                "title_zh": title_zh,
                "title_en": title_en,
                "credits": credits_val,
                "room_time": room_time,
                "cancelled": bool(cancel_note),
                "cancel_note": cancel_note,
            }
            courses.append(normalized)
            self._id_index[self.normalize_id_key(course_id)] = normalized

        self._courses = courses
        Logger.info(f"[CourseTools] Loaded {len(courses)} courses from '{self.snapshot_path}'")
        return self._courses

    def get_by_id(self, course_id: str) -> dict[str, object] | None:
        self.ensure_loaded()
        return self._id_index.get(self.normalize_id_key(course_id))

_catalog = _CourseCatalogCache()

cog: ToolCog[ToolType] = ToolCog("course_tool_cog")

@cog.tool()
def search_courses(
    query: str = "",
    department: str = "",
    limit: int = 5,
) -> str:
    """
    Search active university courses by keyword (in Chinese/English title or course ID)
    and/or department code (e.g. CS, EE, EECS, GE). Returns a small list of matching courses.
    """
    try:
        courses = _catalog.ensure_loaded()
    except Exception as err:
        Logger.warning(f"[CourseTools] Failed loading snapshot: {err}")
        return json.dumps({"status": "error", "message": str(err)}, ensure_ascii=False)

    q = _clean_text(query).lower()
    dept = _clean_text(department).upper()
    safe_limit = max(1, min(int(limit) if isinstance(limit, int) else 5, 8))

    if not q and not dept:
        return json.dumps(
            {
                "status": "error",
                "message": "Provide at least a non-empty 'query' or 'department'.",
                "results": [],
            },
            ensure_ascii=False,
        )

    matches: list[dict[str, object]] = []
    for c in courses:
        if c["cancelled"]:
            continue
        if dept and c["department"] != dept:
            continue
        if q:
            searchable = f"{c['course_id']} {c['title_zh']} {c['title_en']}".lower()
            if q not in searchable:
                continue

        matches.append(
            {
                "course_id": c["course_id"],
                "department": c["department"],
                "title_zh": c["title_zh"],
                "title_en": c["title_en"],
                "credits": c["credits"],
            }
        )
        if len(matches) >= safe_limit:
            break

    result_payload = {
        "status": "ok",
        "query": query,
        "department": dept or None,
        "returned_count": len(matches),
        "results": matches,
    }
    return json.dumps(result_payload, ensure_ascii=False)

@cog.tool()
def get_course(course_id: str) -> str:
    """
    Retrieve full details (credits, room/time, cancellation status) for a single course by exact course_id.
    """
    cleaned_id = _clean_text(course_id)
    if not cleaned_id:
        return json.dumps(
            {"status": "error", "message": "Empty course_id provided.", "course": None},
            ensure_ascii=False,
        )

    try:
        course = _catalog.get_by_id(cleaned_id)
    except Exception as err:
        return json.dumps({"status": "error", "message": str(err)}, ensure_ascii=False)

    if course is None:
        return json.dumps(
            {
                "status": "not_found",
                "message": f"No course found matching exact ID '{cleaned_id}'.",
                "course": None,
            },
            ensure_ascii=False,
        )

    return json.dumps({"status": "ok", "course": course}, ensure_ascii=False)


# -- Setup --
def setup(engine: ExtensionEngine):
    engine.add_cog(cog)


if __name__ == "__main__":
    cog.show()
    
    print("\n--- Testing Department Extraction ---")
    sample_ids = ["11510AES 450100", "11510CS  135501", "11510EECS201000", "GE 101000"]
    for cid in sample_ids:
        print(f"  {cid!r} -> {extract_department(cid)!r}")

    print("\n--- Testing search_courses(query='環境微生物', department='AES') ---")
    print(search_courses(query="環境微生物", department="AES", limit=3))

    print("\n--- Testing get_course('11510AES 450100') ---")
    print(get_course("11510AES 450100"))
    
    print("\n--- Testing search_courses(query='人工智慧', department='AIA') ---")
    print(search_courses(query="人工智慧", department="AIA", limit=3))

    print("\n--- Testing get_course('UNKNOWN999') ---")
    print(get_course("UNKNOWN999"))
