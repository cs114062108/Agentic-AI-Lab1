from __future__ import annotations

from src.extension import ExtensionEngine
from src.extension import ToolCog

from src.utils import Logger, ToolType
from src.core.services import profile_manager

import json
from copy import deepcopy
from src.utils.definition import StudentProfile

cog: ToolCog[ToolType] = ToolCog("profile_tool_cog")

@cog.tool(prefills=["user_name"])
def update_student_profile(
    user_name: str,
    department: str | None = None, 
    year: int | None = None, 
    completed_courses: list[str] | None = None,
    interests: list[str] | None = None,
    min_credits: int | None = None, 
    max_credits: int | None = None
) -> str:
    """
    Before you recommend any courses, make sure to call this tool to
    update the student's profile using information explicitly 
    provided by the student. Only include fields that are known. 
    Do not guess missing information.
    """
    student_profile = profile_manager.get_profile(user_name)
    
    if student_profile is None:
        result = f"Sorry, there is no profile for user '{user_name}'!"
        Logger.warning(f"[Profile] {result}")
        return result
    
    try:
        prev = student_profile.to_dict()
        
        if department is not None:
            student_profile.department = department
        if year is not None:
            student_profile.year = year
        if completed_courses is not None:
            student_profile.completed_courses = completed_courses.copy()
        if interests is not None:
            student_profile.interests = interests.copy()
            
        if min_credits is not None:
            student_profile.min_credits = min_credits
        if max_credits is not None:
            student_profile.max_credits = max_credits
            
        now = student_profile.to_dict()
        updated = prev != now
        
        if updated:
            result = (
                f"Successfully updated the profile of '{user_name}'. "
                f"Current profile: {json.dumps(now, ensure_ascii=False)}. "
                f"Remaining missing fields: {student_profile.missing_fields()}"
            )
        else:
            result = f"Nothing is updated for '{user_name}'"
        
        Logger.info("[Profile Tool] " + result)
        return result
    except Exception as err:
        result = f"Failed editing the profile of '{user_name}'"
        Logger.warning("[Profile Tool]" + result)
        Logger.warning(f"[Profile Tool] {err.__class__.__name__}: {err}")
        return result

@update_student_profile.snapshotter
def snapshot_student_profile(user_name: str) -> StudentProfile | None:
    profile = profile_manager.get_profile(user_name)
    return deepcopy(profile) if profile is not None else None

@update_student_profile.restorer
def restore_student_profile(snapshot: StudentProfile | None, user_name: str):
    if snapshot is None:
        return
    current_profile = profile_manager.get_profile(user_name)
    if current_profile is not None:
        # Preserve object identity in profile_manager
        for field in snapshot.__dataclass_fields__:
            setattr(
                current_profile,
                field,
                deepcopy(getattr(snapshot, field))
            )


# -- Setup --
def setup(engine: ExtensionEngine[ToolType]):
    engine.add_cog(cog)


if __name__ == "__main__":
    cog.show()
    