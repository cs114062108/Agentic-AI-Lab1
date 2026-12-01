from __future__ import annotations

import os
import json

from src.utils import Logger
from src.utils.definition import StudentProfile, ProfileData

class ProfileManager:
    __student_profiles: dict[str, StudentProfile]

    def __init__(self):
        self.__student_profiles = {}
    
    @property
    def student_profiles(self) -> dict[str, StudentProfile]:
        """Should be copy in formal"""
        return self.__student_profiles
    
    def load_in_profile_dats(self, profile_dats: dict[str, ProfileData]):
        self.__student_profiles.clear()
        self.__student_profiles = {
            user_name: StudentProfile.from_dict(profile_dat)
            for user_name, profile_dat in profile_dats.items()
        }
    
    def get_profile(self, user_name: str) -> StudentProfile | None:
        profile = self.__student_profiles.get(user_name)
        
        return profile
    
    def get_or_create_user_profile(self, user_name: str) -> StudentProfile:
        profile = self.__student_profiles.setdefault(user_name, StudentProfile())
        
        return profile
    
    def get_user_profile_data(self, user_name: str) -> ProfileData:
        if user_name in self.__student_profiles:
            return self.__student_profiles[user_name].to_dict()
        
        Logger.info(f"No profile found for user '{user_name}'")
        return {}
    
    def get_all_profile_datas(self) -> dict[str, ProfileData]:
        profile_dats: dict[str, ProfileData] = {}
        for user_name, profile in self.__student_profiles.items():
            profile_dats[user_name] = profile.to_dict()
        
        return profile_dats
