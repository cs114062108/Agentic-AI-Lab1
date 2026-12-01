from __future__ import annotations

from src.extension import ExtensionEngine
from src.extension import ToolCog

from src.utils import Logger
from src.core.services import profile_manager

cog = ToolCog("profile_tool_cog")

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
            result = f"Successfully updated the profile of '{user_name}'"
        else:
            result = f"Nothing is updated for '{user_name}'"
        
        Logger.info("[Profile] " + result)
        return result
    except Exception as err:
        result = f"Failed editing the profile of '{user_name}'"
        Logger.warning("[Profile]" + result)
        Logger.warning(f"[Profile] {err.__class__.__name__}: {err}")
        return result

# -- Setup --
def setup(engine: ExtensionEngine):
    engine.add_cog(cog)


if __name__ == "__main__":
    cog.show()
    