"""
SIGNBRIDGE — ISL Learning Lab Vocabulary Catalog & Lesson Media Manifest
Uses ONLY canonical labels present in models/word_label_mapping.json (114 words).
Manages category grouping, educational descriptions, and verified demonstration video manifest.
"""

import json
import os
import re
from typing import Dict, List, Optional

try:
    from src.config import BASE_DIR, MODELS_DIR
except ImportError:
    from config import BASE_DIR, MODELS_DIR

WORD_MAPPING_PATH = os.path.join(MODELS_DIR, "word_label_mapping.json")
WORD_FRAMES_DIR = os.path.join(BASE_DIR, "ISL_CSLRT_Corpus", "Frames_Word_Level")
ISL_LESSONS_DIR = os.path.join(BASE_DIR, "static", "isl_lessons")
ISL_VIDEOS_DIR = os.path.join(ISL_LESSONS_DIR, "videos")
VIDEOS_MANIFEST_PATH = os.path.join(ISL_LESSONS_DIR, "videos_manifest.json")

CATEGORIES = [
    "Basic Communication",
    "Classroom",
    "Everyday Life",
    "Emotions",
    "Actions",
    "Other Vocabulary",
]

# Curated category mapping strictly for canonical labels in models/word_label_mapping.json
CATEGORY_MAP: Dict[str, str] = {
    # Basic Communication
    "HELLO_HI": "Basic Communication",
    "THANK": "Basic Communication",
    "PLEASE": "Basic Communication",
    "SORRY": "Basic Communication",
    "WELCOME": "Basic Communication",
    "GOOD": "Basic Communication",
    "NICE": "Basic Communication",
    "FINE": "Basic Communication",
    "CONGRATULATIONS": "Basic Communication",
    "WHAT": "Basic Communication",
    "WHERE": "Basic Communication",
    "WHO": "Basic Communication",
    "HOW": "Basic Communication",
    "THAT": "Basic Communication",
    "NOT": "Basic Communication",
    "REALLY": "Basic Communication",
    "SURE": "Basic Communication",
    "NAME": "Basic Communication",
    "NUMBER": "Basic Communication",
    "FRIEND": "Basic Communication",
    "I_ME_MINE_MY": "Basic Communication",
    "YOU": "Basic Communication",

    # Classroom
    "CLASS": "Classroom",
    "COLLEGE_SCHOOL": "Classroom",
    "REPEAT": "Classroom",
    "UNDERSTAND": "Classroom",
    "SPEAK": "Classroom",
    "TALK": "Classroom",
    "TELL": "Classroom",
    "HEAR": "Classroom",
    "SLOWER": "Classroom",
    "SOFTLY": "Classroom",
    "THINK": "Classroom",
    "DIFFERENCE": "Classroom",
    "TRUTH": "Classroom",
    "DO": "Classroom",

    # Everyday Life
    "WATER": "Everyday Life",
    "FOOD": "Everyday Life",
    "BED": "Everyday Life",
    "ROOM": "Everyday Life",
    "PHONE": "Everyday Life",
    "SHIRT": "Everyday Life",
    "TRAIN": "Everyday Life",
    "MEDICINE": "Everyday Life",
    "PLACE": "Everyday Life",
    "TODAY": "Everyday Life",
    "OUTSIDE": "Everyday Life",
    "THINGS": "Everyday Life",
    "ON THE WAY": "Everyday Life",
    "OLD_AGE": "Everyday Life",
    "SOME ONE": "Everyday Life",
    "SOMETHING": "Everyday Life",
    "ANYTHING": "Everyday Life",
    "ALL": "Everyday Life",
    "A LOT": "Everyday Life",
    "SO MUCH": "Everyday Life",
    "SOME HOW": "Everyday Life",

    # Emotions
    "HAPPY": "Emotions",
    "ANGRY": "Emotions",
    "AFRAID": "Emotions",
    "BORED": "Emotions",
    "CRYING": "Emotions",
    "DISAPPOINTED": "Emotions",
    "ENJOY": "Emotions",
    "GRATEFUL": "Emotions",
    "HUNGRY": "Emotions",
    "HURT": "Emotions",
    "THIRSTY": "Emotions",
    "TIRED": "Emotions",
    "WORRY": "Emotions",
    "LIKE": "Emotions",
    "LIKE_LOVE": "Emotions",
    "HEART": "Emotions",
    "FEVER": "Emotions",
    "COLD": "Emotions",

    # Actions
    "HELP": "Actions",
    "BRING": "Actions",
    "COME": "Actions",
    "GO": "Actions",
    "LEAVE": "Actions",
    "STOP": "Actions",
    "TAKE TIME": "Actions",
    "TAKE CARE": "Actions",
    "PREPARE": "Actions",
    "SERVE": "Actions",
    "POUR": "Actions",
    "WEAR": "Actions",
    "COMB": "Actions",
    "SLEEP": "Actions",
    "SITTING": "Actions",
    "CHAT": "Actions",
    "MEET": "Actions",
    "TURN ON": "Actions",
    "FAVOUR": "Actions",
    "APPRECIATE": "Actions",
    "AGREE": "Actions",
    "PROMISE": "Actions",
    "TRUST": "Actions",
    "WANT": "Actions",
    "BECOME": "Actions",
    "HAPPENED": "Actions",
    "HAD": "Actions",
    "HIDING": "Actions",
    "DARE": "Actions",
    "ABUSE": "Actions",

    # Other Vocabulary
    "BAD": "Other Vocabulary",
    "BEAUTIFUL": "Other Vocabulary",
    "DILEMMA": "Other Vocabulary",
    "DON'T CARE": "Other Vocabulary",
    "FREE": "Other Vocabulary",
    "FROM": "Other Vocabulary",
    "KIND": "Other Vocabulary",
    "MEAN IT": "Other Vocabulary",
    "STUBBORN": "Other Vocabulary",
}

CUSTOM_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    "HELLO_HI": {
        "display_word": "Hello / Hi",
        "meaning": "A friendly greeting used when meeting someone.",
        "explanation": "Vocabulary entry for greeting in Indian Sign Language (ISL). Refer to an instructor-approved demonstration clip for exact regional hand motion.",
    },
    "THANK": {
        "display_word": "Thank You",
        "meaning": "An expression of gratitude or appreciation.",
        "explanation": "Used to express thanks after receiving help or kindness. Watch the reference demonstration carefully before practicing.",
    },
    "HELP": {
        "display_word": "Help",
        "meaning": "To assist or support someone in need.",
        "explanation": "Common everyday and classroom vocabulary word for asking or offering assistance.",
    },
    "WATER": {
        "display_word": "Water",
        "meaning": "Drinking water or liquid refreshment.",
        "explanation": "Essential daily-needs vocabulary item in the ISL CSLRT word set.",
    },
    "FOOD": {
        "display_word": "Food",
        "meaning": "A meal or something to eat.",
        "explanation": "Everyday vocabulary word referring to eating or meals.",
    },
    "COLLEGE_SCHOOL": {
        "display_word": "School / College",
        "meaning": "An educational institution where students study.",
        "explanation": "Classroom and education vocabulary representing school or college.",
    },
    "I_ME_MINE_MY": {
        "display_word": "I / Me / My",
        "meaning": "First-person pronoun referring to oneself.",
        "explanation": "Pronoun vocabulary used when talking about yourself in ISL sentences.",
    },
    "LIKE_LOVE": {
        "display_word": "Like / Love",
        "meaning": "Affection, fondness, or strong positive feeling.",
        "explanation": "Emotion vocabulary expressing affection or strong liking.",
    },
}

DEFAULT_PRACTICE_TIPS = (
    "Keep both hands clearly visible inside the camera frame, ensure even lighting, "
    "avoid covering fingers, and hold a steady sign posture while 30 frames are captured."
)


def canonical_to_slug(canonical_label: str) -> str:
    slug = canonical_label.strip().lower().replace("'", "")
    slug = re.sub(r"[^a-z0-9]+", "_", slug).strip("_")
    return slug or "sign"


def canonical_to_display(canonical_label: str) -> str:
    if canonical_label in CUSTOM_DESCRIPTIONS:
        return CUSTOM_DESCRIPTIONS[canonical_label]["display_word"]
    parts = canonical_label.replace("_", " / ").split(" / ")
    formatted = " / ".join(p.title() for p in parts if p.strip())
    return formatted or canonical_label.title()


def load_word_label_mapping() -> Dict[str, int]:
    with open(WORD_MAPPING_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_default_lessons_catalog() -> List[Dict]:
    """Builds structured lesson metadata strictly for the 114 canonical labels in word_label_mapping.json."""
    os.makedirs(ISL_VIDEOS_DIR, exist_ok=True)
    word_map = load_word_label_mapping()
    manifest_entries: Dict[str, Dict] = {}

    if os.path.isfile(VIDEOS_MANIFEST_PATH):
        try:
            with open(VIDEOS_MANIFEST_PATH, "r", encoding="utf-8") as f:
                raw_manifest = json.load(f)
            for item in raw_manifest.get("lessons", []):
                if isinstance(item, dict) and item.get("canonical_label"):
                    manifest_entries[item["canonical_label"]] = item
        except Exception:
            pass

    lessons: List[Dict] = []
    for canonical_label in sorted(word_map.keys()):
        slug = canonical_to_slug(canonical_label)
        display_word = canonical_to_display(canonical_label)
        category = CATEGORY_MAP.get(canonical_label, "Other Vocabulary")
        custom = CUSTOM_DESCRIPTIONS.get(canonical_label, {})
        meaning = custom.get("meaning") or f"ISL vocabulary sign representing '{display_word}'."
        explanation = custom.get("explanation") or (
            f"Canonical ISL CSLRT vocabulary item for '{display_word}' ({category}). "
            "Follow an instructor-verified demonstration video when available rather than guessing hand movements."
        )

        # Check approved video file on disk (supports .mp4, .webm, .mov)
        existing_entry = manifest_entries.get(canonical_label, {})
        rel_video_path = existing_entry.get("video_path") or f"/static/isl_lessons/videos/{slug}.mp4"
        disk_candidate = _resolve_lesson_video_disk_path(rel_video_path)
        if not (disk_candidate and os.path.isfile(disk_candidate)):
            # Also probe standard extensions by slug
            found_ext = None
            for ext in ("mp4", "webm", "mov"):
                cand = os.path.join(ISL_VIDEOS_DIR, f"{slug}.{ext}")
                if os.path.isfile(cand) and os.path.getsize(cand) > 0:
                    found_ext = ext
                    break
            if found_ext:
                rel_video_path = f"/static/isl_lessons/videos/{slug}.{found_ext}"
                video_available = True
            else:
                rel_video_path = f"/static/isl_lessons/videos/{slug}.mp4"
                video_available = False
        else:
            video_available = os.path.getsize(disk_candidate) > 0

        lessons.append({
            "canonical_label": canonical_label,
            "word_slug": slug,
            "display_word": display_word,
            "category": category,
            "meaning": meaning,
            "explanation": explanation,
            "practice_tips": DEFAULT_PRACTICE_TIPS,
            "video_path": rel_video_path,
            "video_available": video_available,
            "language_region": existing_entry.get("language_region") or "ISL (India)",
            "instructor_source": existing_entry.get("instructor_source") or (
                "Verified Classroom Instructor" if video_available else "Pending Instructor Upload"
            ),
            "review_status": existing_entry.get("review_status") or (
                "approved" if video_available else "pending_video"
            ),
        })

    save_videos_manifest(lessons)
    return lessons


def _resolve_lesson_video_disk_path(web_path: str) -> Optional[str]:
    if not web_path:
        return None
    fname = os.path.basename(web_path)
    if not fname:
        return None
    root = os.path.realpath(ISL_VIDEOS_DIR)
    cand = os.path.realpath(os.path.join(root, fname))
    if not cand.startswith(root + os.sep):
        return None
    return cand


def save_videos_manifest(lessons: List[Dict]):
    os.makedirs(ISL_LESSONS_DIR, exist_ok=True)
    payload = {
        "schema_version": "1.0",
        "asset_directory": "static/isl_lessons/videos/",
        "total_lessons": len(lessons),
        "available_videos_count": sum(1 for item in lessons if item.get("video_available")),
        "lessons": [
            {
                "canonical_label": item["canonical_label"],
                "word_slug": item.get("word_slug") or canonical_to_slug(item["canonical_label"]),
                "display_word": item["display_word"],
                "category": item["category"],
                "video_path": item["video_path"],
                "video_available": bool(item.get("video_available")),
                "language_region": item.get("language_region", "ISL (India)"),
                "instructor_source": item.get("instructor_source", "Pending Instructor Upload"),
                "review_status": item.get("review_status", "pending_video"),
            }
            for item in lessons
        ],
    }
    with open(VIDEOS_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def get_lesson_reference_images(canonical_label: str, limit: int = 4) -> List[str]:
    """
    Returns verified still reference image filenames from ISL_CSLRT_Corpus/Frames_Word_Level/<label>/
    (excluding known cross-label noise like HELP/NOT*.jpg). Never fabricates images.
    """
    label_clean = str(canonical_label or "").strip()
    if not label_clean:
        return []
    root_real = os.path.realpath(WORD_FRAMES_DIR)
    cls_real = os.path.realpath(os.path.join(root_real, label_clean))
    if not cls_real.startswith(root_real + os.sep) or not os.path.isdir(cls_real):
        return []

    found = []
    for fname in sorted(os.listdir(cls_real)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")) or fname.startswith("."):
            continue
        if label_clean == "HELP" and fname.upper().startswith("NOT"):
            continue
        fpath = os.path.join(cls_real, fname)
        if os.path.isfile(fpath) and os.path.getsize(fpath) > 0:
            found.append(fname)
            if len(found) >= max(1, int(limit)):
                break
    return found


def resolve_reference_image_path(canonical_label: str, filename: str) -> Optional[str]:
    """Safely resolves a reference corpus image file within Frames_Word_Level/<label>/."""
    label_clean = str(canonical_label or "").strip()
    safe_name = os.path.basename(str(filename or ""))
    if not label_clean or not safe_name:
        return None
    if label_clean == "HELP" and safe_name.upper().startswith("NOT"):
        return None
    root_real = os.path.realpath(WORD_FRAMES_DIR)
    cls_real = os.path.realpath(os.path.join(root_real, label_clean))
    if not cls_real.startswith(root_real + os.sep):
        return None
    cand_real = os.path.realpath(os.path.join(cls_real, safe_name))
    if not cand_real.startswith(cls_real + os.sep) or not os.path.isfile(cand_real):
        return None
    return cand_real
