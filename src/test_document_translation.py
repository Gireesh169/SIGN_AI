"""
Comprehensive Integration & End-to-End Tests for SIGNBRIDGE Full Document Translation.
Uses temporary directories and temporary SQLite databases; preserves production data.
"""

import io
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fitz  # PyMuPDF
from docx import Document as DocxDocument
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.util import Inches

import app as flask_app_module
from src.database import ClassroomDatabase
from src.document_translation_service import (
    DocumentTranslationService,
    DocumentTranslator,
    TextSegment,
    TranslationProviderError,
    resolve_translated_file_path,
)


def _has_unicode_range(text: str, lo: int, hi: int) -> bool:
    return any(lo <= ord(ch) <= hi for ch in (text or ""))


def _make_sample_png(path: str, lines=("Photosynthesis converts sunlight", "into chemical energy for plants.")):
    img = Image.new("RGB", (900, 320), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 60
    for ln in lines:
        draw.text((40, y), ln, fill=(0, 0, 0))
        y += 60
    # Add a simple diagram box so image has visual content too
    draw.rectangle([620, 40, 850, 260], outline=(30, 64, 175), width=4)
    img.save(path, format="PNG")


def _make_multipage_pdf(path: str, diagram_png_path: str):
    doc = fitz.open()
    # Page 1: Heading, paragraph, bullets, and embedded diagram
    p1 = doc.new_page()
    p1.insert_text((50, 60), "Chapter 1: Plant Nutrition and Photosynthesis", fontsize=18)
    p1.insert_text(
        (50, 105),
        "Green plants prepare their own food using sunlight, carbon dioxide, and water.",
        fontsize=11,
    )
    p1.insert_text((60, 140), "• Chlorophyll absorbs solar energy in leaves.", fontsize=11)
    p1.insert_text((60, 165), "• Oxygen is released into the atmosphere.", fontsize=11)
    p1.insert_image(fitz.Rect(50, 200, 320, 310), filename=diagram_png_path)

    # Page 2: Subheading and bordered table (drawn with lines + text so find_tables detects it)
    p2 = doc.new_page()
    p2.insert_text((50, 60), "Page 2: Key Components Table", fontsize=16)
    x0, y0, col_w, row_h = 50, 90, 220, 30
    table_data = [
        ["Component", "Role in Photosynthesis"],
        ["Sunlight", "Provides energy for reaction"],
        ["Water", "Absorbed by roots from soil"],
    ]
    for r_i, row in enumerate(table_data):
        for c_i, val in enumerate(row):
            rx = x0 + c_i * col_w
            ry = y0 + r_i * row_h
            p2.draw_rect(fitz.Rect(rx, ry, rx + col_w, ry + row_h))
            p2.insert_text((rx + 8, ry + 20), val, fontsize=11)

    # Page 3: Summary paragraph
    p3 = doc.new_page()
    p3.insert_text((50, 60), "Page 3: Conclusion", fontsize=16)
    p3.insert_text(
        (50, 105),
        "Without photosynthesis, life on Earth would not have oxygen or food chains.",
        fontsize=11,
    )
    doc.save(path)


def _make_scanned_pdf(path: str, text_img_path: str):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(fitz.Rect(40, 60, 540, 280), filename=text_img_path)
    doc.save(path)


def _make_sample_docx(path: str, diagram_png_path: str):
    doc = DocxDocument()
    sec = doc.sections[0]
    sec.header.paragraphs[0].text = "Science Department Study Guide"
    sec.footer.paragraphs[0].text = "Confidential Classroom Material"

    doc.add_heading("Laws of Motion", level=1)
    doc.add_paragraph("Every object remains at rest or in uniform motion unless acted upon by a force.")
    doc.add_paragraph("Force equals mass multiplied by acceleration.", style="List Bullet")

    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Physical Quantity"
    tbl.cell(0, 1).text = "SI Unit"
    tbl.cell(1, 0).text = "Force"
    tbl.cell(1, 1).text = "Newton"

    doc.add_picture(diagram_png_path, width=Inches(2.5))
    doc.save(path)


def _make_sample_pptx(path: str, diagram_png_path: str):
    prs = Presentation()
    s1 = prs.slides.add_slide(prs.slide_layouts[1])
    s1.shapes.title.text = "Solar System Overview"
    s1.placeholders[1].text = "The Sun is at the center of our solar system."
    s1.notes_slide.notes_text_frame.text = "Remind students about planetary orbits."

    s2 = prs.slides.add_slide(prs.slide_layouts[5])
    s2.shapes.title.text = "Inner Planets"
    tbl_shape = s2.shapes.add_table(2, 2, Inches(0.8), Inches(1.8), Inches(6.0), Inches(1.6))
    tbl = tbl_shape.table
    tbl.cell(0, 0).text = "Planet"
    tbl.cell(0, 1).text = "Feature"
    tbl.cell(1, 0).text = "Earth"
    tbl.cell(1, 1).text = "Supports liquid water and life"
    s2.shapes.add_picture(diagram_png_path, Inches(0.8), Inches(3.8), width=Inches(3.0))
    prs.save(path)


class TestDocumentTranslationSystem(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test_doc_translation.db")
        self.upload_dir = os.path.join(self.temp_dir.name, "uploads")
        self.translated_dir = os.path.join(self.temp_dir.name, "translated")
        os.makedirs(self.upload_dir, exist_ok=True)
        os.makedirs(self.translated_dir, exist_ok=True)

        self.orig_db = flask_app_module.db
        self.orig_upload_folder = flask_app_module.app.config["UPLOAD_FOLDER"]
        self.orig_env_translated = os.environ.get("TRANSLATED_DOCS_DIR")
        os.environ["TRANSLATED_DOCS_DIR"] = self.translated_dir

        self.db = ClassroomDatabase(db_path=self.db_path)
        flask_app_module.db = self.db
        flask_app_module.app.config["UPLOAD_FOLDER"] = self.upload_dir
        flask_app_module.app.config["TESTING"] = True
        self.service = flask_app_module.get_doc_translation_service()
        self.client = flask_app_module.app.test_client()

        self.diagram_png = os.path.join(self.temp_dir.name, "diagram.png")
        _make_sample_png(self.diagram_png)

    def tearDown(self):
        flask_app_module.db = self.orig_db
        flask_app_module.app.config["UPLOAD_FOLDER"] = self.orig_upload_folder
        if self.orig_env_translated is None:
            os.environ.pop("TRANSLATED_DOCS_DIR", None)
        else:
            os.environ["TRANSLATED_DOCS_DIR"] = self.orig_env_translated
        flask_app_module.get_doc_translation_service()
        self.temp_dir.cleanup()

    def _setup_room(self, students=None):
        room = self.db.create_room("Prof. Rao", "Science 101", "Science", "Classroom", 30, "", "en")
        code = room["room_code"]
        for name, lang in (students or []):
            self.db.join_room(code, name, lang)
        return code

    def _upload_file_sync(self, room_code, filepath, lesson_title="Lesson 1", translation_mode="auto", target_languages=None):
        data = {
            "room_code": room_code,
            "teacher_name": "Prof. Rao",
            "subject": "Science",
            "module_name": "Module 1",
            "lesson_title": lesson_title,
            "source_language": "en",
            "translation_mode": translation_mode,
            "async_translation": "0",
        }
        if target_languages is not None:
            import json
            data["target_languages"] = json.dumps(target_languages)
        with open(filepath, "rb") as fh:
            data["file"] = (fh, os.path.basename(filepath))
            return self.client.post("/api/content/upload", data=data, content_type="multipart/form-data")

    # Tests 1, 2, 3, 9, 10, 11, 18: Multi-page PDF -> Telugu & Hindi, deduplicated per language, protected download
    def test_01_multipage_pdf_telugu_and_hindi_shared_and_protected(self):
        room_code = self._setup_room([
            ("Student A", "te"),
            ("Student B", "hi"),
            ("Student C", "en"),
            ("Student D", "te"),  # Shares Telugu with Student A
        ])
        pdf_path = os.path.join(self.temp_dir.name, "Science_Chapter_1.pdf")
        _make_multipage_pdf(pdf_path, self.diagram_png)

        res = self._upload_file_sync(room_code, pdf_path, lesson_title="Plant Nutrition")
        self.assertEqual(res.status_code, 200, res.get_data(as_text=True))
        payload = res.get_json()
        content_id = payload["content"]["id"]

        # Distinct languages: only te and hi (en excluded because source is en; te deduplicated)
        trs = self.db.get_translations_for_content(content_id)
        langs = sorted(t["target_language"] for t in trs)
        self.assertEqual(langs, ["hi", "te"])

        for tr in trs:
            self.assertEqual(tr["status"], "completed", tr.get("error_message"))
            abs_p = resolve_translated_file_path(tr["translated_file_path"])
            self.assertTrue(abs_p and os.path.isfile(abs_p))
            doc = fitz.open(abs_p)
            self.assertGreaterEqual(len(doc), 3)
            full_text = "\n".join(pg.get_text() for pg in doc)
            self.assertIn("Original Page 1 of 3", full_text)
            self.assertIn("Original Page 2 of 3", full_text)
            self.assertIn("Original Page 3 of 3", full_text)
            if tr["target_language"] == "te":
                self.assertTrue(_has_unicode_range(full_text, 0x0C00, 0x0C7F), f"Missing Telugu script: {full_text[:300]}")
            elif tr["target_language"] == "hi":
                self.assertTrue(_has_unicode_range(full_text, 0x0900, 0x097F), f"Missing Devanagari script: {full_text[:300]}")

        # Student A & D both get Telugu completed copy; Student C gets source_language_match
        res_a = self.client.get(f"/api/content/{room_code}?student_name=Student%20A").get_json()
        res_d = self.client.get(f"/api/content/{room_code}?student_name=Student%20D").get_json()
        res_c = self.client.get(f"/api/content/{room_code}?student_name=Student%20C").get_json()
        self.assertEqual(res_a["content"][0]["preferred_translation"]["status"], "completed")
        self.assertEqual(res_d["content"][0]["preferred_translation"]["id"], res_a["content"][0]["preferred_translation"]["id"])
        self.assertEqual(res_c["content"][0]["preferred_translation"]["status"], "source_language_match")

        # Protected download checks
        unauth = self.client.get(f"/api/documents/download/{content_id}/te?room_code={room_code}&student_name=Intruder")
        self.assertEqual(unauth.status_code, 403)
        wrong_room = self.client.get(f"/api/documents/download/{content_id}/te?room_code=SIGN-9999&student_name=Student%20A")
        self.assertEqual(wrong_room.status_code, 403)
        traversal = self.client.get(f"/api/documents/download/{content_id}/../../etc/passwd?room_code={room_code}&student_name=Student%20A")
        self.assertIn(traversal.status_code, (400, 404))

        dl_te = self.client.get(f"/api/documents/download/{content_id}/te?room_code={room_code}&student_name=Student%20A")
        self.assertEqual(dl_te.status_code, 200)
        self.assertTrue(dl_te.data.startswith(b"%PDF"))
        dl_te.close()

    # Test 4: Scanned PDF OCR workflow
    def test_02_scanned_pdf_ocr_translation(self):
        room_code = self._setup_room([("Asha", "hi")])
        scanned_pdf = os.path.join(self.temp_dir.name, "scanned_notes.pdf")
        _make_scanned_pdf(scanned_pdf, self.diagram_png)

        res = self._upload_file_sync(room_code, scanned_pdf, lesson_title="Scanned OCR Notes")
        self.assertEqual(res.status_code, 200)
        cid = res.get_json()["content"]["id"]
        tr = self.db.get_translation(cid, "hi")
        self.assertEqual(tr["status"], "completed", tr.get("error_message"))
        abs_p = resolve_translated_file_path(tr["translated_file_path"])
        doc = fitz.open(abs_p)
        txt = "\n".join(pg.get_text() for pg in doc)
        self.assertTrue(_has_unicode_range(txt, 0x0900, 0x097F), f"Expected Hindi OCR output, got: {txt}")

    # Test 5: DOCX with headings, tables, header/footer, and embedded image
    def test_03_docx_headings_tables_and_images(self):
        room_code = self._setup_room([("Kiran", "te")])
        docx_path = os.path.join(self.temp_dir.name, "physics_laws.docx")
        _make_sample_docx(docx_path, self.diagram_png)

        res = self._upload_file_sync(room_code, docx_path, lesson_title="Laws of Motion")
        self.assertEqual(res.status_code, 200)
        cid = res.get_json()["content"]["id"]
        tr = self.db.get_translation(cid, "te")
        self.assertEqual(tr["status"], "completed", tr.get("error_message"))
        self.assertEqual(tr["file_type"], "docx")

        out_doc = DocxDocument(resolve_translated_file_path(tr["translated_file_path"]))
        para_text = "\n".join(p.text for p in out_doc.paragraphs if p.text.strip())
        table_text = "\n".join(c.text for t in out_doc.tables for r in t.rows for c in r.cells)
        header_text = out_doc.sections[0].header.paragraphs[0].text
        combined = f"{para_text}\n{table_text}\n{header_text}"
        self.assertTrue(_has_unicode_range(combined, 0x0C00, 0x0C7F), f"DOCX missing Telugu: {combined}")
        self.assertTrue(len(out_doc.tables) == 1 and len(out_doc.tables[0].rows) == 2)
        # Embedded image relationship preserved
        image_rels = [rel for rel in out_doc.part.rels.values() if "image" in getattr(rel, "reltype", "")]
        self.assertGreaterEqual(len(image_rels), 1)

    # Test 6: PPTX with multiple slides, table, image, and speaker notes
    def test_04_pptx_multislide_tables_and_notes(self):
        room_code = self._setup_room([("Meera", "hi")])
        pptx_path = os.path.join(self.temp_dir.name, "solar_system.pptx")
        _make_sample_pptx(pptx_path, self.diagram_png)

        res = self._upload_file_sync(room_code, pptx_path, lesson_title="Solar System")
        self.assertEqual(res.status_code, 200)
        cid = res.get_json()["content"]["id"]
        tr = self.db.get_translation(cid, "hi")
        self.assertEqual(tr["status"], "completed", tr.get("error_message"))
        self.assertEqual(tr["file_type"], "pptx")

        out_prs = Presentation(resolve_translated_file_path(tr["translated_file_path"]))
        self.assertEqual(len(out_prs.slides), 2)
        all_txt = []
        for sl in out_prs.slides:
            for sh in sl.shapes:
                if sh.has_text_frame:
                    all_txt.append(sh.text_frame.text)
                if sh.has_table:
                    for row in sh.table.rows:
                        for cell in row.cells:
                            all_txt.append(cell.text)
            if sl.has_notes_slide:
                all_txt.append(sl.notes_slide.notes_text_frame.text)
        joined = "\n".join(all_txt)
        self.assertTrue(_has_unicode_range(joined, 0x0900, 0x097F), f"PPTX missing Hindi: {joined}")

    # Test 7: TXT with multiple paragraphs
    def test_05_txt_multiparagraph_translation(self):
        room_code = self._setup_room([("Ravi", "te")])
        txt_path = os.path.join(self.temp_dir.name, "water_cycle.txt")
        Path(txt_path).write_text(
            "The water cycle describes how water evaporates from oceans.\n\n"
            "Condensation forms clouds in the sky, and precipitation returns water as rain.",
            encoding="utf-8",
        )
        res = self._upload_file_sync(room_code, txt_path, lesson_title="Water Cycle")
        self.assertEqual(res.status_code, 200)
        cid = res.get_json()["content"]["id"]
        tr = self.db.get_translation(cid, "te")
        self.assertEqual(tr["status"], "completed", tr.get("error_message"))
        out_txt = Path(resolve_translated_file_path(tr["translated_file_path"])).read_text(encoding="utf-8")
        self.assertIn("\n\n", out_txt)
        self.assertTrue(_has_unicode_range(out_txt, 0x0C00, 0x0C7F))

    # Test 8: PNG image OCR + companion translated PDF preserving original image
    def test_06_png_image_ocr_companion_pdf(self):
        room_code = self._setup_room([("Sita", "hi")])
        res = self._upload_file_sync(room_code, self.diagram_png, lesson_title="Diagram OCR")
        self.assertEqual(res.status_code, 200)
        cid = res.get_json()["content"]["id"]
        tr = self.db.get_translation(cid, "hi")
        self.assertEqual(tr["status"], "completed", tr.get("error_message"))
        self.assertEqual(tr["file_type"], "pdf")
        doc = fitz.open(resolve_translated_file_path(tr["translated_file_path"]))
        self.assertGreaterEqual(len(doc[0].get_images()), 1)
        txt = "\n".join(pg.get_text() for pg in doc)
        self.assertTrue(_has_unicode_range(txt, 0x0900, 0x097F))

    # Tests 12 & 13: Student joining later + student changing preferred language on demand
    def test_07_late_joiner_and_language_change_on_demand(self):
        room_code = self._setup_room([("Student1", "en")])
        txt_path = os.path.join(self.temp_dir.name, "gravity.txt")
        Path(txt_path).write_text("Gravity pulls objects toward the center of the Earth.", encoding="utf-8")

        res = self._upload_file_sync(room_code, txt_path, lesson_title="Gravity")
        self.assertEqual(res.status_code, 200)
        cid = res.get_json()["content"]["id"]
        self.assertEqual(self.db.get_translations_for_content(cid), [])

        # Student joins later with Hindi
        self.db.join_room(room_code, "LateStudent", "hi")
        tr_req = self.client.post(f"/api/documents/{cid}/translate", json={
            "room_code": room_code,
            "student_name": "LateStudent",
            "target_language": "hi",
            "async_translation": False,
        })
        self.assertEqual(tr_req.status_code, 202)
        self.assertEqual(tr_req.get_json()["translations"][0]["status"], "completed")

        # Student changes preferred language via instant REST endpoint (/api/student/language)
        lang_res = self.client.post("/api/student/language", json={
            "room_code": room_code,
            "student_name": "LateStudent",
            "target_language": "te",
        })
        self.assertEqual(lang_res.status_code, 200)
        self.assertEqual(lang_res.get_json()["preferred_language"], "te")
        self.assertEqual(self.db.get_room_member(room_code, "LateStudent")["preferred_language"], "te")
        tr_req2 = self.client.post(f"/api/documents/{cid}/translate", json={
            "room_code": room_code,
            "student_name": "LateStudent",
            "target_language": "te",
            "async_translation": False,
        })
        self.assertEqual(tr_req2.status_code, 202)
        self.assertEqual(tr_req2.get_json()["translations"][0]["status"], "completed")

    # Test 14: Cache reuse across duplicate file uploads
    def test_08_translation_cache_reuse(self):
        room_code = self._setup_room([("Student1", "hi")])
        txt_path = os.path.join(self.temp_dir.name, "reuse_doc.txt")
        Path(txt_path).write_text("Energy can neither be created nor destroyed.", encoding="utf-8")

        r1 = self._upload_file_sync(room_code, txt_path, lesson_title="Energy 1").get_json()
        c1 = r1["content"]["id"]
        t1 = self.db.get_translation(c1, "hi")
        self.assertEqual(t1["status"], "completed")

        # Upload identical file as Lesson 2 -> should reuse completed output via checksum cache
        r2 = self._upload_file_sync(room_code, txt_path, lesson_title="Energy 2").get_json()
        c2 = r2["content"]["id"]
        t2 = self.db.get_translation(c2, "hi")
        self.assertEqual(t2["status"], "completed")
        self.assertTrue(str(t2["provider_used"]).startswith("cache_reuse:"))

    # Tests 15 & 17: Provider failure, partial-translation rejection, and retry
    def test_09_provider_failure_partial_validation_and_retry(self):
        room_code = self._setup_room([("Student1", "te")])
        txt_path = os.path.join(self.temp_dir.name, "failure_test.txt")
        Path(txt_path).write_text(
            "Light travels in a straight line through a uniform medium.\n\n"
            "Reflection occurs when light bounces off a smooth surface.",
            encoding="utf-8",
        )
        res = self._upload_file_sync(room_code, txt_path, lesson_title="Optics", translation_mode="none")
        cid = res.get_json()["content"]["id"]

        # Simulate provider outage
        with patch.object(self.service.translator, "translate_segments", side_effect=TranslationProviderError("Simulated HTTP 503 outage")):
            job = self.service.request_translation(cid, "te", async_run=False)
            self.assertEqual(job["status"], "failed")
            self.assertIn("503", job["error_message"])
            # Confirm no output file exists
            self.assertIsNone(job.get("translated_file_path"))

        # Verify partial/untranslated passthrough rejection in DocumentTranslator
        strict_translator = DocumentTranslator(db=self.db)
        strict_translator.provider_mode = "gemini"
        strict_translator.llm_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent"
        strict_translator.llm_key = "dummy-key"
        with patch.object(strict_translator, "_request_with_retry", return_value=b'{"candidates":[{"content":{"parts":[{"text":"[{\\"id\\": 0, \\"text\\": \\"Light travels in a straight line through a uniform medium.\\"}]"}]}}]}'):
            with self.assertRaises(TranslationProviderError):
                strict_translator.translate_segments(
                    [TextSegment(0, "Light travels in a straight line through a uniform medium.")],
                    "en",
                    "te",
                )

        # Now retry with live provider working -> succeeds!
        retry_res = self.client.post(f"/api/documents/{cid}/retry/te", json={
            "room_code": room_code,
            "teacher_name": "Prof. Rao",
            "async_translation": False,
        })
        self.assertEqual(retry_res.status_code, 202)
        retried = retry_res.get_json()["translation"]
        self.assertEqual(retried["status"], "completed")
        self.assertNotIn("translated_file_path", retried)
        self.assertTrue(retried["download_url"])
        db_tr = self.db.get_translation(cid, "te")
        out_txt = Path(resolve_translated_file_path(db_tr["translated_file_path"])).read_text(encoding="utf-8")
        self.assertTrue(_has_unicode_range(out_txt, 0x0C00, 0x0C7F))

    # Test 16: Corrupt and missing source files
    def test_10_corrupt_and_missing_source_files(self):
        room_code = self._setup_room([("Student1", "hi")])
        bad_pdf = os.path.join(self.temp_dir.name, "corrupt.pdf")
        Path(bad_pdf).write_bytes(b"NOT_A_REAL_PDF_FILE")

        bad_res = self._upload_file_sync(room_code, bad_pdf, lesson_title="Bad PDF")
        self.assertEqual(bad_res.status_code, 400)

        # Missing source file after upload record exists
        txt_path = os.path.join(self.temp_dir.name, "will_vanish.txt")
        Path(txt_path).write_text("Temporary file content.", encoding="utf-8")
        ok_res = self._upload_file_sync(room_code, txt_path, lesson_title="Vanishing", translation_mode="none")
        cid = ok_res.get_json()["content"]["id"]
        c_row = self.db.get_content_by_id(cid)
        os.remove(self.service.resolve_source_file_path(c_row))

        failed_job = self.service.request_translation(cid, "hi", async_run=False)
        self.assertEqual(failed_job["status"], "failed")
        self.assertIn("missing", failed_job["error_message"].lower())

    # Test 19: Application restart recovery while job was 'processing'
    def test_11_restart_recovery_of_interrupted_jobs(self):
        room_code = self._setup_room([("Student1", "hi")])
        txt_path = os.path.join(self.temp_dir.name, "restart_recovery.txt")
        Path(txt_path).write_text("Photosynthesis produces glucose and oxygen.", encoding="utf-8")
        res = self._upload_file_sync(room_code, txt_path, lesson_title="Restart", translation_mode="none")
        cid = res.get_json()["content"]["id"]

        job, _ = self.db.create_or_get_translation_job(cid, room_code, "hi", source_language="en")
        self.db.update_translation_progress(job["id"], "processing", 40)

        # Simulate restart recovery synchronously
        recovered = self.service.recover_pending_jobs(async_run=False)
        self.assertEqual(len(recovered), 1)
        final_job = self.db.get_translation_by_id(job["id"])
        self.assertEqual(final_job["status"], "completed", final_job.get("error_message"))

    # Test 20: Regression test on classroom content listing + original download
    def test_12_existing_content_listing_and_original_download(self):
        room_code = self._setup_room([("Student1", "en")])
        txt_path = os.path.join(self.temp_dir.name, "notes.txt")
        Path(txt_path).write_text("Original classroom notes.", encoding="utf-8")
        up = self._upload_file_sync(room_code, txt_path, lesson_title="Notes")
        self.assertEqual(up.status_code, 200)
        cid = up.get_json()["content"]["id"]

        listing = self.client.get(f"/api/content/{room_code}")
        self.assertEqual(listing.status_code, 200)
        items = listing.get_json()["content"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["lesson_title"], "Notes")

        orig_dl = self.client.get(f"/api/documents/original/{cid}?room_code={room_code}&student_name=Student1")
        self.assertEqual(orig_dl.status_code, 200)
        self.assertEqual(orig_dl.data.decode("utf-8"), "Original classroom notes.")
        orig_dl.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
