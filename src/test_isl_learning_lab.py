"""
Comprehensive verification suite for SIGNBRIDGE ISL Learning Lab:
- Word-level static model checkpoint, manifest, threshold gating & unsupported-word safety
- Multi-session mastery criteria & recommendations in isolated temp SQLite DB
- All /api/isl/* Flask endpoints (validation, membership enforcement, server-side grading)
- Teacher approved video upload & manifest hygiene (with temp cleanup)
- Student & Teacher dashboard HTML/JS integration & mutual camera isolation checks
"""

import io
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as flask_app_module
from src.database import ClassroomDatabase
from src.isl_learning_catalog import (
    ISL_VIDEOS_DIR,
    VIDEOS_MANIFEST_PATH,
    build_default_lessons_catalog,
    canonical_to_slug,
)
from src.word_level_inference import WordLevelInferenceService


def _make_sample_hand_sequence(seed: int = 42, scale: float = 0.08) -> list:
    """Builds a deterministic finite non-zero (30, 126) landmark sequence."""
    rng = np.random.default_rng(seed)
    base = np.zeros((1, 126), dtype=np.float32)
    # 21 right-hand (x,y,z) coordinates centered around wrist (0.5, 0.5, 0.0)
    wrist = np.array([0.5, 0.55, 0.0], dtype=np.float32)
    for j in range(21):
        angle = (j / 21.0) * np.pi
        pt = wrist + np.array([np.cos(angle) * scale * (0.3 + 0.04 * j), -abs(np.sin(angle)) * scale * (0.4 + 0.03 * j), -0.01 * (j % 3)], dtype=np.float32)
        base[0, j * 3 : (j + 1) * 3] = pt
    seq = np.repeat(base, 30, axis=0)
    seq[:, :63] += rng.normal(0.0, 0.002, size=(30, 63)).astype(np.float32)
    return seq.tolist()


class TestWordLevelInferenceService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = WordLevelInferenceService()

    def test_word_model_loaded_and_manifest_valid(self):
        status = self.service.get_status()
        self.assertTrue(status["model_available"], f"Model failed to load: {status.get('load_error')}")
        self.assertTrue(status["grading_enabled"])
        self.assertEqual(status["input_dim"], 126)
        self.assertEqual(status["supported_count"], 19)
        self.assertIn("WATER", status["supported_vocabulary"])
        self.assertIn("HELP", status["supported_vocabulary"])
        # HELLO_HI only has 4 images in local corpus so it MUST stay unsupported
        self.assertNotIn("HELLO_HI", status["supported_vocabulary"])
        metrics = status["validation_metrics"]
        self.assertGreater(metrics.get("test_top3_accuracy", 0.0), 0.7)

    def test_unsupported_word_never_fakes_grading(self):
        seq = _make_sample_hand_sequence(seed=7)
        res = self.service.predict_lesson_attempt(seq, target_label="HELLO_HI")
        self.assertFalse(res["grading_available"])
        self.assertEqual(res["outcome"], "grading_unavailable")
        self.assertIsNone(res["predicted_word"])
        self.assertTrue(res.get("pose_preview_available"))
        self.assertIsNotNone(res.get("pose_similarity"))
        self.assertGreaterEqual(res["pose_similarity"], 0.0)
        self.assertLessEqual(res["pose_similarity"], 100.0)

    def test_invalid_sequences_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.service.validate_sequence_array(np.zeros((10, 126), dtype=np.float32))
        with self.assertRaises(ValueError):
            self.service.validate_sequence_array(np.zeros((30, 126), dtype=np.float32))
        bad_nan = np.ones((30, 126), dtype=np.float32)
        bad_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.service.validate_sequence_array(bad_nan)

    def test_low_confidence_or_random_noise_returns_uncertain(self):
        rng = np.random.default_rng(999)
        noisy_seq = rng.uniform(0.05, 0.95, size=(30, 126)).astype(np.float32)
        res = self.service.predict_lesson_attempt(noisy_seq, target_label="WATER")
        self.assertTrue(res["grading_available"])
        self.assertIn(res["outcome"], ("uncertain", "different_sign"))
        # Random jitter across frames should trigger low temporal agreement / uncertainty
        self.assertTrue(res["uncertain"])
        self.assertEqual(res["outcome"], "uncertain")

    def test_real_corpus_frame_prediction_and_explore(self):
        water_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "ISL_CSLRT_Corpus",
            "Frames_Word_Level",
            "WATER",
        )
        if not os.path.isdir(water_dir):
            self.skipTest("Local ISL_CSLRT_Corpus WATER folder not available")
        try:
            import cv2
            import mediapipe as mp
        except Exception:
            self.skipTest("OpenCV / MediaPipe not available")

        hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.4)
        vec126 = None
        for fname in sorted(os.listdir(water_dir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img = cv2.imread(os.path.join(water_dir, fname))
            if img is None:
                continue
            res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if res.multi_hand_landmarks:
                v = np.zeros(126, dtype=np.float32)
                for i, hlm in enumerate(res.multi_hand_landmarks[:2]):
                    pts = np.array([[lm.x, lm.y, lm.z] for lm in hlm.landmark], dtype=np.float32).flatten()
                    v[i * 63 : (i + 1) * 63] = pts
                vec126 = v
                break
        hands.close()
        if vec126 is None:
            self.skipTest("No hand detected in sample WATER image")

        seq = np.repeat(vec126[None, :], 30, axis=0)
        explore_res = self.service.explore_sequence(seq)
        self.assertEqual(explore_res["status"], "success")
        self.assertEqual(len(explore_res["top_predictions"]), 3)


class TestISLLearningLabBackendAndUI(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test_isl_lab.db")
        self.orig_db = flask_app_module.db
        self.orig_seeded = set(flask_app_module._isl_seeded_dbs)

        self.test_db = ClassroomDatabase(db_path=self.db_path)
        flask_app_module.db = self.test_db
        flask_app_module.ensure_isl_lessons_seeded()

        self.room = self.test_db.create_room("Prof. Meera", "ISL Studio", "en")
        self.room_code = self.room["room_code"]
        self.test_db.join_room(self.room_code, "Aarav", preferred_language="hi")

        flask_app_module.app.config["TESTING"] = True
        self.client = flask_app_module.app.test_client()
        self.created_video_files = []
        self.orig_manifest_bytes = None
        if os.path.isfile(VIDEOS_MANIFEST_PATH):
            with open(VIDEOS_MANIFEST_PATH, "rb") as f:
                self.orig_manifest_bytes = f.read()

    def tearDown(self):
        flask_app_module.db = self.orig_db
        flask_app_module._isl_seeded_dbs = self.orig_seeded
        for fpath in self.created_video_files:
            if os.path.isfile(fpath):
                os.remove(fpath)
        if self.orig_manifest_bytes is not None:
            with open(VIDEOS_MANIFEST_PATH, "wb") as f:
                f.write(self.orig_manifest_bytes)
        self.temp_dir.cleanup()

    def test_lessons_catalog_and_detail_endpoints(self):
        st_res = self.client.get("/api/isl/model-status")
        self.assertEqual(st_res.status_code, 200)
        st_data = st_res.get_json()
        self.assertEqual(st_data["total_lessons"], 114)
        self.assertEqual(st_data["supported_count"], 19)

        list_res = self.client.get(f"/api/isl/lessons?room_code={self.room_code}&student_name=Aarav")
        self.assertEqual(list_res.status_code, 200)
        list_data = list_res.get_json()
        self.assertEqual(list_data["count"], 114)

        water_lesson = next(x for x in list_data["lessons"] if x["canonical_label"] == "WATER")
        hello_lesson = next(x for x in list_data["lessons"] if x["canonical_label"] == "HELLO_HI")
        self.assertTrue(water_lesson["recognition_supported"])
        self.assertFalse(hello_lesson["recognition_supported"])

        # Filtered category & search
        emo_res = self.client.get("/api/isl/lessons?category=Emotions&search=Angry")
        self.assertEqual(emo_res.status_code, 200)
        emo_items = emo_res.get_json()["lessons"]
        self.assertTrue(any(x["canonical_label"] == "ANGRY" for x in emo_items))

        # Lesson detail with honest video placeholder
        det_res = self.client.get(
            f"/api/isl/lessons/{hello_lesson['id']}?language=hi&room_code={self.room_code}&student_name=Aarav"
        )
        self.assertEqual(det_res.status_code, 200)
        det = det_res.get_json()["lesson"]
        self.assertFalse(det["video_available"])
        self.assertEqual(det["video_placeholder_message"], "Demonstration video will be available soon.")
        self.assertFalse(det["grading_available"])
        self.assertIsNotNone(det["next_lesson_id"])
        if det.get("reference_images"):
            img_res = self.client.get(det["reference_images"][0])
            self.assertEqual(img_res.status_code, 200)
            self.assertGreater(len(img_res.data), 100)
            img_res.close()
        # Path traversal attempt on reference endpoint must fail
        trav_res = self.client.get(f"/api/isl/lessons/{hello_lesson['id']}/reference/../../app.py")
        self.assertEqual(trav_res.status_code, 404)

        missing_res = self.client.get("/api/isl/lessons/999999")
        self.assertEqual(missing_res.status_code, 404)

    def test_practice_predict_and_record_validation_and_mastery(self):
        lessons = self.test_db.get_isl_lessons()
        water = next(x for x in lessons if x["canonical_label"] == "WATER")
        please = next(x for x in lessons if x["canonical_label"] == "PLEASE")

        # 1. Invalid shapes / NaN / zeros rejected
        bad_shape = self.client.post(
            "/api/isl/practice/predict",
            json={"mode": "lesson", "lesson_id": water["id"], "sequence": np.zeros((10, 126)).tolist()},
        )
        self.assertEqual(bad_shape.status_code, 400)

        zero_seq = self.client.post(
            "/api/isl/practice/predict",
            json={"mode": "lesson", "lesson_id": water["id"], "sequence": np.zeros((30, 126)).tolist()},
        )
        self.assertEqual(zero_seq.status_code, 400)

        # 2. Unsupported lesson never enables fake grading or records pass/fail
        valid_seq = _make_sample_hand_sequence(seed=11)
        unsup = self.client.post(
            "/api/isl/practice/predict",
            json={
                "mode": "lesson",
                "lesson_id": please["id"],
                "sequence": valid_seq,
                "room_code": self.room_code,
                "student_name": "Aarav",
                "record_attempt": True,
            },
        )
        self.assertEqual(unsup.status_code, 200)
        self.assertFalse(unsup.get_json()["grading_available"])
        self.assertFalse(unsup.get_json()["attempt_recorded"])

        rec_unsup = self.client.post(
            "/api/isl/practice/record",
            json={
                "room_code": self.room_code,
                "student_name": "Aarav",
                "lesson_id": please["id"],
                "sequence": valid_seq,
                "confidence": 99.9,  # attempt to spoof
                "outcome": "correct",
            },
        )
        self.assertEqual(rec_unsup.status_code, 422)

        # 3. Non-member blocked from progress & recording
        non_mem = self.client.get(f"/api/isl/progress/{self.room_code}/Intruder")
        self.assertEqual(non_mem.status_code, 403)
        rec_non_mem = self.client.post(
            "/api/isl/practice/record",
            json={"room_code": self.room_code, "student_name": "Intruder", "lesson_id": water["id"], "sequence": valid_seq},
        )
        self.assertEqual(rec_non_mem.status_code, 403)

        # 4. Explore mode returns top-3 clickable word matches
        exp = self.client.post("/api/isl/practice/predict", json={"mode": "explore", "sequence": valid_seq})
        self.assertEqual(exp.status_code, 200)
        exp_data = exp.get_json()
        self.assertEqual(len(exp_data["top_predictions"]), 3)
        self.assertIn("lesson_id", exp_data["top_predictions"][0])

        # 5. Mastery progression: 1 correct != consistently recognized; 3 across 2 separated sessions == mastered
        base_dt = datetime.now() - timedelta(hours=1)
        self.test_db.record_isl_practice_attempt(
            self.room_code, "Aarav", water["id"], "WATER", "WATER", 82.0, "correct",
            practiced_at=base_dt.strftime("%Y-%m-%d %H:%M:%S"),
        )
        prog1 = self.test_db.get_student_isl_progress(self.room_code, "Aarav")
        self.assertEqual(prog1["by_lesson"][water["id"]]["mastery_status"], "Learning")
        self.assertEqual(prog1["signs_consistently_recognized"], 0)

        # Same-session burst attempts (10s apart) must NOT unlock mastery
        self.test_db.record_isl_practice_attempt(
            self.room_code, "Aarav", water["id"], "WATER", "WATER", 84.0, "correct",
            practiced_at=(base_dt + timedelta(seconds=10)).strftime("%Y-%m-%d %H:%M:%S"),
        )
        self.test_db.record_isl_practice_attempt(
            self.room_code, "Aarav", water["id"], "WATER", "WATER", 85.0, "correct",
            practiced_at=(base_dt + timedelta(seconds=20)).strftime("%Y-%m-%d %H:%M:%S"),
        )
        prog_same_sess = self.test_db.get_student_isl_progress(self.room_code, "Aarav")
        self.assertEqual(prog_same_sess["by_lesson"][water["id"]]["mastery_status"], "Learning")

        # Separate session (>60s later) unlocks Consistently recognized
        self.test_db.record_isl_practice_attempt(
            self.room_code, "Aarav", water["id"], "WATER", "WATER", 88.0, "correct",
            practiced_at=(base_dt + timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S"),
        )
        prog_mastered = self.client.get(f"/api/isl/progress/{self.room_code}/Aarav").get_json()
        self.assertEqual(prog_mastered["by_lesson"][str(water["id"])]["mastery_status"], "Consistently recognized")
        self.assertEqual(prog_mastered["signs_consistently_recognized"], 1)

        # Recommendations endpoint returns structured buckets
        recs_res = self.client.get(f"/api/isl/recommendations/{self.room_code}/Aarav")
        self.assertEqual(recs_res.status_code, 200)
        recs = recs_res.get_json()
        self.assertIn("continue_category", recs)
        self.assertGreater(len(recs["continue_category"]), 0)

    def test_teacher_lesson_video_upload_and_permissions(self):
        lessons = self.test_db.get_isl_lessons()
        food = next(x for x in lessons if x["canonical_label"] == "FOOD")
        slug = canonical_to_slug(food["canonical_label"])

        # Student upload rejected
        bad_role = self.client.post(
            f"/api/isl/lessons/{food['id']}/video",
            data={"room_code": self.room_code, "teacher_name": "Aarav", "file": (io.BytesIO(b"fake"), "food.mp4")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_role.status_code, 403)

        # Bad extension rejected
        bad_ext = self.client.post(
            f"/api/isl/lessons/{food['id']}/video",
            data={"room_code": self.room_code, "teacher_name": "Prof. Meera", "file": (io.BytesIO(b"txt"), "food.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_ext.status_code, 400)

        # Teacher valid mp4 upload accepted
        ok_up = self.client.post(
            f"/api/isl/lessons/{food['id']}/video",
            data={"room_code": self.room_code, "teacher_name": "Prof. Meera", "file": (io.BytesIO(b"\x00\x00\x00\x18ftypmp42"), "food_demo.mp4")},
            content_type="multipart/form-data",
        )
        self.assertEqual(ok_up.status_code, 200)
        expected_disk = os.path.join(ISL_VIDEOS_DIR, f"{slug}.mp4")
        self.created_video_files.append(expected_disk)
        self.assertTrue(os.path.isfile(expected_disk))

        det = self.client.get(f"/api/isl/lessons/{food['id']}").get_json()["lesson"]
        self.assertTrue(det["video_available"])
        self.assertEqual(det["video_path"], f"/static/isl_lessons/videos/{slug}.mp4")

    def test_student_and_teacher_dashboard_ui_integration(self):
        stu_res = self.client.get(f"/student/{self.room_code}?name=Aarav")
        self.assertEqual(stu_res.status_code, 200)
        stu_html = stu_res.get_data(as_text=True)

        for expected in (
            "Learn Indian Sign Language",
            "id=\"btn-mode-learn\"",
            "id=\"isl-learn-panel\"",
            "id=\"islDemoVideo\"",
            "Demonstration video will be available soon.",
            "Explore My Signs",
            "/api/isl/practice/predict",
            "stopIslPracticeCamera",
            # Existing features preserved cleanly
            "id=\"btn-mode-sign\"",
            "id=\"btn-mode-quiz\"",
            "id=\"btn-mode-content\"",
        ):
            self.assertIn(expected, stu_html, f"Missing UI element/script: {expected}")

        tch_res = self.client.get(f"/teacher/{self.room_code}")
        self.assertEqual(tch_res.status_code, 200)
        tch_html = tch_res.get_data(as_text=True)
        self.assertIn("teacher-isl-video-card", tch_html)
        self.assertIn("/api/isl/lessons/", tch_html)


if __name__ == "__main__":
    unittest.main()
