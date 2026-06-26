"""
Session Manager - Tracks progress, scores, and study sessions
"""
import json
import os
from datetime import datetime
from pathlib import Path


class SessionManager:
    def __init__(self):
        self.data_dir = Path.home() / ".ml_interview_prep"
        self.data_dir.mkdir(exist_ok=True)
        self.session_file = self.data_dir / "session.json"
        self.stats_file = self.data_dir / "stats.json"
        self.data = self._load_session()
        self.stats = self._load_stats()

    def _load_session(self):
        if self.session_file.exists():
            try:
                with open(self.session_file) as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "completed_topics": [],
            "quiz_history": [],
            "notes": {},
            "bookmarks": [],
            "custom_notes": {},
        }

    def _load_stats(self):
        if self.stats_file.exists():
            try:
                with open(self.stats_file) as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "total_questions_seen": 0,
            "correct_answers": 0,
            "sessions": [],
            "section_scores": {},
            "streak_days": 0,
            "last_study_date": None,
        }

    def save(self):
        with open(self.session_file, "w") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        with open(self.stats_file, "w") as f:
            json.dump(self.stats, f, ensure_ascii=False, indent=2)

    def mark_topic_completed(self, topic_id: str):
        if topic_id not in self.data["completed_topics"]:
            self.data["completed_topics"].append(topic_id)
            self.save()

    def is_topic_completed(self, topic_id: str) -> bool:
        return topic_id in self.data["completed_topics"]

    def add_quiz_result(self, section: str, correct: int, total: int):
        self.stats["total_questions_seen"] += total
        self.stats["correct_answers"] += correct
        if section not in self.stats["section_scores"]:
            self.stats["section_scores"][section] = {"correct": 0, "total": 0}
        self.stats["section_scores"][section]["correct"] += correct
        self.stats["section_scores"][section]["total"] += total
        self.stats["sessions"].append({
            "date": datetime.now().isoformat(),
            "section": section,
            "correct": correct,
            "total": total,
        })
        # streak
        today = datetime.now().date().isoformat()
        if self.stats["last_study_date"] != today:
            self.stats["streak_days"] = self.stats.get("streak_days", 0) + 1
            self.stats["last_study_date"] = today
        self.save()

    def toggle_bookmark(self, q_id: str):
        if q_id in self.data["bookmarks"]:
            self.data["bookmarks"].remove(q_id)
        else:
            self.data["bookmarks"].append(q_id)
        self.save()

    def is_bookmarked(self, q_id: str) -> bool:
        return q_id in self.data["bookmarks"]

    def save_note(self, q_id: str, note: str):
        self.data["custom_notes"][q_id] = note
        self.save()

    def get_note(self, q_id: str) -> str:
        return self.data["custom_notes"].get(q_id, "")

    def get_accuracy(self) -> float:
        total = self.stats["total_questions_seen"]
        if total == 0:
            return 0.0
        return self.stats["correct_answers"] / total * 100

    def get_section_accuracy(self, section: str) -> float:
        s = self.stats["section_scores"].get(section, {})
        total = s.get("total", 0)
        if total == 0:
            return 0.0
        return s.get("correct", 0) / total * 100

    def get_overall_progress(self, total_topics: int) -> float:
        completed = len(self.data["completed_topics"])
        if total_topics == 0:
            return 0.0
        return completed / total_topics * 100

    def reset_progress(self):
        self.data = {
            "completed_topics": [],
            "quiz_history": [],
            "notes": {},
            "bookmarks": [],
            "custom_notes": {},
        }
        self.stats = {
            "total_questions_seen": 0,
            "correct_answers": 0,
            "sessions": [],
            "section_scores": {},
            "streak_days": 0,
            "last_study_date": None,
        }
        self.save()
