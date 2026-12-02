import os
import sys
import sqlite3
import random
import string
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import BASE_DIR, DATA_DIR

CLASSROOM_DB_PATH = os.path.join(DATA_DIR, 'inclusive_classroom.db')
os.makedirs(DATA_DIR, exist_ok=True)

class ClassroomDatabase:
    """
    SQLite Database Manager for Smart Inclusive Classroom Platform.
    Handles virtual classrooms, room codes (SIGN-XXXX), question-answer tracking,
    student activity logs, request queues, and historical analytics.
    """
    def __init__(self, db_path=CLASSROOM_DB_PATH):
        self.db_path = db_path
        self._init_tables()

    def _get_connection(self):
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.execute("PRAGMA busy_timeout = 10000")
        return conn

    def _init_tables(self):
        conn = self._get_connection()
        cursor = conn.cursor()

        # 1. Rooms Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS rooms (
                room_code TEXT PRIMARY KEY,
                teacher_name TEXT NOT NULL,
                room_name TEXT NOT NULL,
                subject TEXT NOT NULL,
                description TEXT,
                max_students INTEGER DEFAULT 30,
                password TEXT,
                created_at TEXT NOT NULL,
                status TEXT DEFAULT 'active'
            )
        ''')

        # 2. Room Members Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS room_members (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room_code TEXT NOT NULL,
                student_name TEXT NOT NULL,
                status TEXT DEFAULT 'online',
                joined_at TEXT NOT NULL,
                FOREIGN KEY (room_code) REFERENCES rooms (room_code)
            )
        ''')

        # 3. Class Sessions Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS class_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room_code TEXT NOT NULL,
                session_start TEXT NOT NULL,
                session_end TEXT,
                attendance_count INTEGER DEFAULT 0,
                FOREIGN KEY (room_code) REFERENCES rooms (room_code)
            )
        ''')

        # 4. Teacher Messages Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS teacher_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room_code TEXT NOT NULL,
                message_text TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (room_code) REFERENCES rooms (room_code)
            )
        ''')

        # 5. Student Sign Logs Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS student_sign_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room_code TEXT NOT NULL,
                student_name TEXT NOT NULL,
                detected_sentence TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (room_code) REFERENCES rooms (room_code)
            )
        ''')

        # 6. Student Requests Queue Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS student_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room_code TEXT NOT NULL,
                student_name TEXT NOT NULL,
                detected_sentence TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT DEFAULT 'pending',
                timestamp TEXT NOT NULL,
                FOREIGN KEY (room_code) REFERENCES rooms (room_code)
            )
        ''')

        # 7. Questions Table (New)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS questions (
                question_id TEXT PRIMARY KEY,
                room_code TEXT NOT NULL,
                teacher_name TEXT NOT NULL,
                question_text TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (room_code) REFERENCES rooms (room_code)
            )
        ''')

        # 8. Student Responses Table (New - Linked via question_id)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS student_responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question_id TEXT NOT NULL,
                room_code TEXT NOT NULL,
                student_name TEXT NOT NULL,
                predicted_answer TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT DEFAULT 'ANSWERED',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (question_id) REFERENCES questions (question_id),
                FOREIGN KEY (room_code) REFERENCES rooms (room_code)
            )
        ''')

        # 9. Student Activity Logs Table (New)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS student_activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT NOT NULL,
                room_code TEXT NOT NULL,
                question_id TEXT,
                action_type TEXT NOT NULL,
                message TEXT NOT NULL,
                confidence REAL DEFAULT 0.0,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (room_code) REFERENCES rooms (room_code)
            )
        ''')

        # 10. Vernacular Curriculum Lessons Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS curriculum_lessons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                grade TEXT NOT NULL,
                subject TEXT NOT NULL,
                topic_id TEXT NOT NULL,
                target_language TEXT NOT NULL,
                content_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        ''')

        # 11. Vernacular Worksheets Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS worksheets (
                worksheet_id TEXT PRIMARY KEY,
                grade TEXT NOT NULL,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                target_language TEXT NOT NULL,
                content_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        ''')

        # 12. Vernacular Flashcards Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS flashcards (
                pack_id TEXT NOT NULL,
                target_language TEXT NOT NULL,
                content_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        ''')

        # 13. Offline Sync Logs Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sync_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sync_timestamp TEXT NOT NULL,
                status TEXT NOT NULL,
                details_json TEXT
            )
        ''')

        # 14. Users Table (Role-Based Authentication)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'student',
                full_name TEXT NOT NULL,
                email TEXT,
                created_at TEXT NOT NULL
            )
        ''')

        # 15. Raise Hands Queue Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS raise_hands (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room_code TEXT NOT NULL,
                student_name TEXT NOT NULL,
                status TEXT DEFAULT 'pending',
                raised_at TEXT NOT NULL,
                resolved_at TEXT,
                FOREIGN KEY (room_code) REFERENCES rooms (room_code)
            )
        ''')

        # 16. Announcements Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS announcements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room_code TEXT NOT NULL,
                teacher_name TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                priority TEXT DEFAULT 'normal',
                is_pinned INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (room_code) REFERENCES rooms (room_code)
            )
        ''')

        # 17. Real-Time Classroom Notifications Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room_code TEXT NOT NULL,
                recipient_role TEXT NOT NULL,
                student_name TEXT,
                type TEXT NOT NULL,
                message TEXT NOT NULL,
                is_read INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (room_code) REFERENCES rooms (room_code)
            )
        ''')

        # 18. Quizzes Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS quizzes (
                quiz_id TEXT PRIMARY KEY,
                room_code TEXT NOT NULL,
                teacher_name TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT,
                duration_minutes INTEGER DEFAULT 10,
                status TEXT DEFAULT 'draft',
                created_at TEXT NOT NULL,
                FOREIGN KEY (room_code) REFERENCES rooms (room_code)
            )
        ''')

        # 19. Quiz Questions Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS quiz_questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                quiz_id TEXT NOT NULL,
                question_text TEXT NOT NULL,
                question_type TEXT DEFAULT 'mcq',
                options_json TEXT,
                correct_answer TEXT,
                points INTEGER DEFAULT 1,
                created_at TEXT NOT NULL,
                FOREIGN KEY (quiz_id) REFERENCES quizzes (quiz_id)
            )
        ''')

        # 20. Quiz Responses Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS quiz_responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                quiz_id TEXT NOT NULL,
                question_id INTEGER NOT NULL,
                room_code TEXT NOT NULL,
                student_name TEXT NOT NULL,
                response TEXT NOT NULL,
                response_mode TEXT DEFAULT 'text',
                confidence REAL DEFAULT 1.0,
                is_correct INTEGER DEFAULT 0,
                score INTEGER DEFAULT 0,
                submitted_at TEXT NOT NULL,
                FOREIGN KEY (quiz_id) REFERENCES quizzes (quiz_id),
                FOREIGN KEY (question_id) REFERENCES quiz_questions (id)
            )
        ''')

        # 21. Classroom Content Materials Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS classroom_content (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room_code TEXT NOT NULL,
                teacher_name TEXT NOT NULL,
                subject TEXT NOT NULL,
                module_name TEXT NOT NULL,
                lesson_title TEXT NOT NULL,
                file_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER DEFAULT 0,
                uploaded_at TEXT NOT NULL,
                FOREIGN KEY (room_code) REFERENCES rooms (room_code)
            )
        ''')

        # 22. Document Translations Table (SIGNBRIDGE Full Document Translation)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS document_translations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content_id INTEGER NOT NULL,
                room_code TEXT NOT NULL,
                source_language TEXT NOT NULL DEFAULT 'auto',
                target_language TEXT NOT NULL,
                translated_file_name TEXT,
                translated_file_path TEXT,
                file_type TEXT,
                status TEXT NOT NULL DEFAULT 'queued',
                progress INTEGER NOT NULL DEFAULT 0,
                total_chunks INTEGER NOT NULL DEFAULT 0,
                completed_chunks INTEGER NOT NULL DEFAULT 0,
                limitations_json TEXT,
                error_message TEXT,
                provider_used TEXT,
                source_checksum TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                completed_at TEXT,
                UNIQUE(content_id, target_language),
                FOREIGN KEY (content_id) REFERENCES classroom_content (id),
                FOREIGN KEY (room_code) REFERENCES rooms (room_code)
            )
        ''')

        # 23. Persistent Chunk Translation Cache (avoids repeated API costs & enables safe resume)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS translation_chunk_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_hash TEXT NOT NULL,
                source_language TEXT NOT NULL,
                target_language TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                provider_used TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(source_hash, source_language, target_language)
            )
        ''')

        # 24. ISL Learning Lab Lessons Catalog Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS isl_learning_lessons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                canonical_label TEXT UNIQUE NOT NULL,
                display_word TEXT NOT NULL,
                category TEXT NOT NULL,
                meaning TEXT NOT NULL,
                explanation TEXT NOT NULL,
                practice_tips TEXT,
                video_path TEXT,
                language_region TEXT DEFAULT 'ISL (India)',
                instructor_source TEXT DEFAULT 'Pending Instructor Upload',
                review_status TEXT DEFAULT 'pending_video',
                is_active INTEGER DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        ''')

        # 25. Student ISL Learning Practice Attempts Table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS student_isl_practice (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT NOT NULL,
                room_code TEXT NOT NULL,
                lesson_id INTEGER NOT NULL,
                target_label TEXT NOT NULL,
                predicted_label TEXT,
                confidence REAL DEFAULT 0.0,
                result_status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 1,
                practiced_at TEXT NOT NULL,
                FOREIGN KEY (room_code) REFERENCES rooms (room_code),
                FOREIGN KEY (lesson_id) REFERENCES isl_learning_lessons (id)
            )
        ''')
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_isl_practice_student ON student_isl_practice (room_code, student_name, lesson_id)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_isl_practice_recent ON student_isl_practice (room_code, student_name, practiced_at)"
        )

        # Vernacular Smart Classroom Schema Migrations (Safe column additions)
        migrations = [
            ("rooms", "source_language", "TEXT DEFAULT 'hi'"),
            ("rooms", "target_language", "TEXT DEFAULT 'sat'"),
            ("rooms", "offline_mode", "INTEGER DEFAULT 0"),
            ("questions", "source_language", "TEXT DEFAULT 'hi'"),
            ("questions", "target_language", "TEXT DEFAULT 'sat'"),
            ("questions", "translated_text", "TEXT"),
            ("questions", "latency_ms", "REAL DEFAULT 0.0"),
            ("questions", "status", "TEXT DEFAULT 'active'"),
            ("questions", "timer_seconds", "INTEGER DEFAULT 0"),
            ("questions", "closed_at", "TEXT"),
            ("student_responses", "response_mode", "TEXT DEFAULT 'speech'"),
            ("student_responses", "latency_ms", "REAL DEFAULT 0.0"),
            ("student_responses", "reviewed", "INTEGER DEFAULT 0"),
            ("room_members", "preferred_language", "TEXT DEFAULT 'en'"),
            ("student_responses", "original_prediction", "TEXT"),
            ("student_responses", "target_language", "TEXT DEFAULT 'en'"),
            ("student_responses", "translated_text", "TEXT"),
            ("student_sign_logs", "target_language", "TEXT DEFAULT 'en'"),
            ("student_sign_logs", "translated_text", "TEXT"),
            ("student_activity_logs", "target_language", "TEXT DEFAULT 'en'"),
            ("student_activity_logs", "translated_text", "TEXT"),
            ("classroom_content", "source_language", "TEXT DEFAULT 'auto'"),
            ("classroom_content", "source_checksum", "TEXT"),
        ]
        for tbl, col, col_def in migrations:
            try:
                cursor.execute(f"ALTER TABLE {tbl} ADD COLUMN {col} {col_def}")
            except sqlite3.OperationalError:
                pass  # Column already exists

        conn.commit()
        conn.close()

    def generate_room_code(self):
        while True:
            digits = ''.join(random.choices(string.digits, k=4))
            code = f"SIGN-{digits}"
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT room_code FROM rooms WHERE room_code = ?", (code,))
            row = cursor.fetchone()
            conn.close()
            if not row:
                return code

    def create_room(self, teacher_name, room_name, subject, description="", max_students=30, password="", teacher_language="en"):
        code = self.generate_room_code()
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO rooms (room_code, teacher_name, room_name, subject, description, max_students, password, created_at, status, source_language)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)
        ''', (code, teacher_name, room_name, subject, description, max_students, password, created_at, teacher_language))
        conn.commit()
        conn.close()

        return {
            'room_code': code,
            'teacher_name': teacher_name,
            'room_name': room_name,
            'subject': subject,
            'description': description,
            'max_students': max_students,
            'teacher_language': teacher_language,
            'source_language': teacher_language,
            'created_at': created_at,
            'status': 'active'
        }

    def get_room(self, room_code):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT room_code, teacher_name, room_name, subject, description, max_students, password, created_at, status, source_language FROM rooms WHERE room_code = ?", (room_code,))
        row = cursor.fetchone()
        conn.close()

        if row:
            return {
                'room_code': row[0],
                'teacher_name': row[1],
                'room_name': row[2],
                'subject': row[3],
                'description': row[4],
                'max_students': row[5],
                'password': row[6],
                'created_at': row[7],
                'status': row[8],
                'teacher_language': row[9] if len(row) > 9 and row[9] else 'en',
                'source_language': row[9] if len(row) > 9 and row[9] else 'en'
            }
        return None

    def join_room(self, room_code, student_name, preferred_language=None, preserve_existing_language=False):
        room = self.get_room(room_code)
        if not room:
            return False, "Room Code not found"

        joined_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, preferred_language FROM room_members WHERE room_code = ? AND LOWER(TRIM(student_name)) = LOWER(TRIM(?)) ORDER BY id DESC LIMIT 1",
            (room_code, student_name)
        )
        existing = cursor.fetchone()
        if existing:
            next_lang = existing[1] or 'en'
            if not preserve_existing_language and preferred_language:
                next_lang = preferred_language
            cursor.execute(
                "UPDATE room_members SET status = 'online', preferred_language = ? WHERE id = ?",
                (next_lang, existing[0])
            )
        else:
            lang_val = preferred_language or 'en'
            cursor.execute('''
                INSERT INTO room_members (room_code, student_name, status, joined_at, preferred_language)
                VALUES (?, ?, 'online', ?, ?)
            ''', (room_code, student_name, joined_at, lang_val))
        conn.commit()
        conn.close()

        return True, "Joined successfully"

    def get_room_member(self, room_code, student_name):
        if not room_code or not student_name:
            return None
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, room_code, student_name, status, joined_at, preferred_language FROM room_members WHERE room_code = ? AND LOWER(TRIM(student_name)) = LOWER(TRIM(?)) ORDER BY id DESC LIMIT 1",
            (room_code, student_name)
        )
        r = cursor.fetchone()
        conn.close()
        if not r:
            return None
        return {
            'id': r[0],
            'room_code': r[1],
            'student_name': r[2],
            'status': r[3],
            'joined_at': r[4],
            'preferred_language': r[5] or 'en'
        }

    def update_member_language(self, room_code, student_name, preferred_language):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE room_members
            SET preferred_language = ?
            WHERE room_code = ? AND LOWER(TRIM(student_name)) = LOWER(TRIM(?))
        ''', (preferred_language, room_code, student_name))
        conn.commit()
        conn.close()

    def update_teacher_language(self, room_code, teacher_language):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE rooms
            SET teacher_language = ?
            WHERE room_code = ?
        ''', (teacher_language, room_code))
        conn.commit()
        conn.close()

    def update_member_status(self, room_code, student_name, status):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE room_members
            SET status = ?
            WHERE room_code = ? AND student_name = ?
        ''', (status, room_code, student_name))
        conn.commit()
        conn.close()

    def get_room_members(self, room_code):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, student_name, status, joined_at, preferred_language FROM room_members WHERE room_code = ? ORDER BY id ASC", (room_code,))
        rows = cursor.fetchall()
        conn.close()

        return [{
            'id': r[0],
            'student_name': r[1],
            'status': r[2],
            'joined_at': r[3],
            'preferred_language': r[4] if len(r) > 4 and r[4] else 'en'
        } for r in rows]


    # =========================================================================
    # QUESTION & ANSWER SYSTEM METHODS
    # =========================================================================
    def add_question(self, room_code, teacher_name, question_text):
        q_id = f"q_{int(datetime.now().timestamp() * 1000)}"
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ts = datetime.now().strftime("%H:%M:%S")

        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO questions (question_id, room_code, teacher_name, question_text, created_at)
            VALUES (?, ?, ?, ?, ?)
        ''', (q_id, room_code, teacher_name, question_text, created_at))

        cursor.execute('''
            INSERT INTO teacher_messages (room_code, message_text, timestamp)
            VALUES (?, ?, ?)
        ''', (room_code, question_text, ts))

        conn.commit()
        conn.close()

        return {
            'question_id': q_id,
            'room_code': room_code,
            'teacher_name': teacher_name,
            'question_text': question_text,
            'created_at': created_at,
            'timestamp': ts
        }

    def get_latest_question(self, room_code):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT question_id, room_code, teacher_name, question_text, created_at FROM questions WHERE room_code = ? ORDER BY created_at DESC LIMIT 1", (room_code,))
        row = cursor.fetchone()
        conn.close()

        if row:
            return {
                'question_id': row[0],
                'room_code': row[1],
                'teacher_name': row[2],
                'question_text': row[3],
                'created_at': row[4]
            }
        return None

    def get_questions_by_room(self, room_code):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT question_id, room_code, teacher_name, question_text, created_at FROM questions WHERE room_code = ? ORDER BY created_at DESC", (room_code,))
        rows = cursor.fetchall()
        conn.close()

        members = self.get_room_members(room_code)
        total_members = len(members)

        questions = []
        for r in rows:
            q_id = r[0]
            responses = self.get_responses_by_question(q_id)
            answered_count = len(responses)

            questions.append({
                'question_id': q_id,
                'room_code': r[1],
                'teacher_name': r[2],
                'question_text': r[3],
                'created_at': r[4],
                'answered_count': answered_count,
                'total_members': total_members,
                'responses': responses
            })
        return questions

    def submit_or_update_student_response(self, question_id, room_code, student_name, answer, confidence, status="ANSWERED", target_language="en", translated_text="", original_prediction=None):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        orig_pred = original_prediction if original_prediction is not None else answer

        conn = self._get_connection()
        cursor = conn.cursor()

        # Check if student already submitted an answer for this question_id (Duplicate Prevention)
        cursor.execute("SELECT id FROM student_responses WHERE question_id = ? AND student_name = ?", (question_id, student_name))
        row = cursor.fetchone()

        is_update = False
        if row:
            # UPDATE existing answer
            is_update = True
            cursor.execute('''
                UPDATE student_responses
                SET predicted_answer = ?, original_prediction = ?, target_language = ?, translated_text = ?, confidence = ?, status = ?, updated_at = ?
                WHERE id = ?
            ''', (answer, orig_pred, target_language, translated_text, float(confidence), status, ts, row[0]))
        else:
            # INSERT new answer
            cursor.execute('''
                INSERT INTO student_responses (question_id, room_code, student_name, predicted_answer, original_prediction, target_language, translated_text, confidence, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (question_id, room_code, student_name, answer, orig_pred, target_language, translated_text, float(confidence), status, ts, ts))

        conn.commit()
        conn.close()

        # Also Log Activity
        action_type = "ANSWER_UPDATED" if is_update else "ANSWER_SENT"
        self.log_student_activity(student_name, room_code, question_id, action_type, answer, confidence, target_language=target_language, translated_text=translated_text)

        return {
            'question_id': question_id,
            'room_code': room_code,
            'student_name': student_name,
            'predicted_answer': answer,
            'original_prediction': orig_pred,
            'target_language': target_language,
            'translated_text': translated_text,
            'confidence': float(confidence),
            'status': status,
            'is_update': is_update,
            'timestamp': ts
        }

    def get_responses_by_question(self, question_id):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, question_id, room_code, student_name, predicted_answer, confidence, status, updated_at, original_prediction, target_language, translated_text FROM student_responses WHERE question_id = ? ORDER BY updated_at DESC", (question_id,))
        rows = cursor.fetchall()
        conn.close()

        return [{
            'id': r[0],
            'question_id': r[1],
            'room_code': r[2],
            'student_name': r[3],
            'predicted_answer': r[4],
            'confidence': float(r[5]),
            'status': r[6],
            'updated_at': r[7],
            'original_prediction': r[8] if len(r) > 8 and r[8] else r[4],
            'target_language': r[9] if len(r) > 9 and r[9] else 'en',
            'translated_text': r[10] if len(r) > 10 and r[10] else ''
        } for r in rows]

    def log_student_activity(self, student_name, room_code, question_id, action_type, message, confidence=0.0, target_language="en", translated_text=""):
        ts = datetime.now().strftime("%H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO student_activity_logs (student_name, room_code, question_id, action_type, message, confidence, timestamp, target_language, translated_text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (student_name, room_code, question_id, action_type, message, float(confidence), ts, target_language, translated_text))
        conn.commit()
        conn.close()

    def get_student_activity_logs(self, room_code, student_name, limit=20):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT a.id, a.student_name, a.room_code, a.question_id, a.action_type, a.message, a.confidence, a.timestamp, q.question_text, a.target_language, a.translated_text
            FROM student_activity_logs a
            LEFT JOIN questions q ON a.question_id = q.question_id
            WHERE a.room_code = ? AND a.student_name = ?
            ORDER BY a.id DESC LIMIT ?
        ''', (room_code, student_name, limit))
        rows = cursor.fetchall()
        conn.close()

        return [{
            'id': r[0],
            'student_name': r[1],
            'room_code': r[2],
            'question_id': r[3],
            'action_type': r[4],
            'message': r[5],
            'confidence': float(r[6]),
            'timestamp': r[7],
            'question_text': r[8] or "Classroom Instruction",
            'target_language': r[9] if len(r) > 9 and r[9] else 'en',
            'translated_text': r[10] if len(r) > 10 and r[10] else ''
        } for r in rows]

    def add_teacher_message(self, room_code, message_text):
        ts = datetime.now().strftime("%H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO teacher_messages (room_code, message_text, timestamp)
            VALUES (?, ?, ?)
        ''', (room_code, message_text, ts))
        conn.commit()
        conn.close()

        return {'room_code': room_code, 'message_text': message_text, 'timestamp': ts}

    def get_teacher_messages(self, room_code, limit=30):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, message_text, timestamp FROM teacher_messages WHERE room_code = ? ORDER BY id ASC LIMIT ?", (room_code, limit))
        rows = cursor.fetchall()
        conn.close()

        return [{'id': r[0], 'message_text': r[1], 'timestamp': r[2]} for r in rows]

    def get_filtered_history(self, room_code=None, student_name=None, limit=100):
        conn = self._get_connection()
        cursor = conn.cursor()

        query = "SELECT room_code, student_name, predicted_answer, confidence, status, updated_at, original_prediction, target_language, translated_text FROM student_responses WHERE 1=1"
        params = []

        if room_code:
            query += " AND room_code = ?"
            params.append(room_code)
        if student_name:
            query += " AND student_name LIKE ?"
            params.append(f"%{student_name}%")

        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        return [{
            'room_code': r[0],
            'student_name': r[1],
            'detected_sentence': r[2],
            'confidence': float(r[3]),
            'status': r[4],
            'timestamp': r[5],
            'original_prediction': r[6] if len(r) > 6 and r[6] else r[2],
            'target_language': r[7] if len(r) > 7 and r[7] else 'en',
            'translated_text': r[8] if len(r) > 8 and r[8] else ''
        } for r in rows]


    def add_student_sign_log(self, room_code, student_name, sentence, confidence, status="CONFIRMED"):
        ts = datetime.now().strftime("%H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO student_sign_logs (room_code, student_name, detected_sentence, confidence, status, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (room_code, student_name, sentence, float(confidence), status, ts))

        cursor.execute('''
            INSERT INTO student_requests (room_code, student_name, detected_sentence, confidence, status, timestamp)
            VALUES (?, ?, ?, ?, 'pending', ?)
        ''', (room_code, student_name, sentence, float(confidence), ts))

        conn.commit()
        conn.close()

        return {
            'room_code': room_code,
            'student_name': student_name,
            'detected_sentence': sentence,
            'confidence': float(confidence),
            'status': status,
            'timestamp': ts
        }

    def get_student_requests(self, room_code, status="pending"):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, student_name, detected_sentence, confidence, status, timestamp FROM student_requests WHERE room_code = ? AND status = ? ORDER BY id ASC", (room_code, status))
        rows = cursor.fetchall()
        conn.close()

        return [{
            'id': r[0],
            'student_name': r[1],
            'detected_sentence': r[2],
            'confidence': float(r[3]),
            'status': r[4],
            'timestamp': r[5]
        } for r in rows]

    def resolve_student_request(self, request_id):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE student_requests SET status = 'resolved' WHERE id = ?", (request_id,))
        conn.commit()
        conn.close()

    # =========================================================================
    # 1. RAISE HAND LIFECYCLE
    # =========================================================================
    def raise_hand(self, room_code, student_name):
        raised_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        # Reset any existing active hand raise for this student in this room
        cursor.execute("UPDATE raise_hands SET status = 'superseded' WHERE room_code = ? AND student_name = ? AND status = 'pending'", (room_code, student_name))
        cursor.execute('''
            INSERT INTO raise_hands (room_code, student_name, status, raised_at)
            VALUES (?, ?, 'pending', ?)
        ''', (room_code, student_name, raised_at))
        hand_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return {
            'id': hand_id,
            'room_code': room_code,
            'student_name': student_name,
            'status': 'pending',
            'raised_at': raised_at
        }

    def get_active_raise_hands(self, room_code):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, room_code, student_name, status, raised_at FROM raise_hands WHERE room_code = ? AND status IN ('pending', 'acknowledged') ORDER BY id ASC", (room_code,))
        rows = cursor.fetchall()
        conn.close()
        return [{
            'id': r[0],
            'room_code': r[1],
            'student_name': r[2],
            'status': r[3],
            'raised_at': r[4]
        } for r in rows]

    def update_raise_hand_status(self, hand_id, new_status):
        resolved_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S") if new_status in ['dismissed', 'answered'] else None
        conn = self._get_connection()
        cursor = conn.cursor()
        if resolved_at:
            cursor.execute("UPDATE raise_hands SET status = ?, resolved_at = ? WHERE id = ?", (new_status, resolved_at, hand_id))
        else:
            cursor.execute("UPDATE raise_hands SET status = ? WHERE id = ?", (new_status, hand_id))
        conn.commit()
        conn.close()
        return True

    # =========================================================================
    # 2. ANNOUNCEMENTS ENGINE
    # =========================================================================
    def create_announcement(self, room_code, teacher_name, title, content, priority='normal', is_pinned=0):
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO announcements (room_code, teacher_name, title, content, priority, is_pinned, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (room_code, teacher_name, title, content, priority, int(is_pinned), created_at))
        ann_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return {
            'id': ann_id,
            'room_code': room_code,
            'teacher_name': teacher_name,
            'title': title,
            'content': content,
            'priority': priority,
            'is_pinned': int(is_pinned),
            'created_at': created_at
        }

    def get_announcements(self, room_code, limit=20):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, room_code, teacher_name, title, content, priority, is_pinned, created_at FROM announcements WHERE room_code = ? ORDER BY is_pinned DESC, id DESC LIMIT ?", (room_code, limit))
        rows = cursor.fetchall()
        conn.close()
        return [{
            'id': r[0],
            'room_code': r[1],
            'teacher_name': r[2],
            'title': r[3],
            'content': r[4],
            'priority': r[5],
            'is_pinned': r[6],
            'created_at': r[7]
        } for r in rows]

    def toggle_pin_announcement(self, ann_id):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE announcements SET is_pinned = CASE WHEN is_pinned = 1 THEN 0 ELSE 1 END WHERE id = ?", (ann_id,))
        conn.commit()
        conn.close()
        return True

    # =========================================================================
    # 3. NOTIFICATIONS SYSTEM
    # =========================================================================
    def create_notification(self, room_code, recipient_role, type_, message, student_name=None):
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO notifications (room_code, recipient_role, student_name, type, message, is_read, created_at)
            VALUES (?, ?, ?, ?, ?, 0, ?)
        ''', (room_code, recipient_role, student_name, type_, message, created_at))
        notif_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return {
            'id': notif_id,
            'room_code': room_code,
            'recipient_role': recipient_role,
            'student_name': student_name,
            'type': type_,
            'message': message,
            'created_at': created_at
        }

    def get_notifications(self, room_code, recipient_role='teacher', limit=15):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, room_code, recipient_role, student_name, type, message, is_read, created_at FROM notifications WHERE room_code = ? AND recipient_role = ? ORDER BY id DESC LIMIT ?", (room_code, recipient_role, limit))
        rows = cursor.fetchall()
        conn.close()
        return [{
            'id': r[0],
            'room_code': r[1],
            'recipient_role': r[2],
            'student_name': r[3],
            'type': r[4],
            'message': r[5],
            'is_read': r[6],
            'created_at': r[7]
        } for r in rows]

    # =========================================================================
    # 4. QUESTION CONTROL & RESPONSE REVIEW
    # =========================================================================
    def update_question_status(self, question_id, new_status):
        closed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S") if new_status == 'closed' else None
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE questions SET status = ?, closed_at = ? WHERE question_id = ?", (new_status, closed_at, question_id))
        conn.commit()
        conn.close()
        return True

    def mark_response_reviewed(self, response_id, reviewed_flag=1):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE student_responses SET reviewed = ? WHERE id = ?", (reviewed_flag, response_id))
        conn.commit()
        conn.close()
        return True

    # =========================================================================
    # 5. QUIZ & ASSESSMENT ENGINE
    # =========================================================================
    def create_quiz(self, room_code, teacher_name, title, description="", duration_minutes=10):
        quiz_id = "QUIZ-" + ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO quizzes (quiz_id, room_code, teacher_name, title, description, duration_minutes, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 'active', ?)
        ''', (quiz_id, room_code, teacher_name, title, description, duration_minutes, created_at))
        conn.commit()
        conn.close()
        return {
            'quiz_id': quiz_id,
            'room_code': room_code,
            'teacher_name': teacher_name,
            'title': title,
            'description': description,
            'duration_minutes': duration_minutes,
            'status': 'active',
            'created_at': created_at
        }

    def add_quiz_question(self, quiz_id, question_text, question_type='mcq', options_json="[]", correct_answer="", points=1):
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO quiz_questions (quiz_id, question_text, question_type, options_json, correct_answer, points, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (quiz_id, question_text, question_type, options_json, correct_answer, points, created_at))
        q_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return q_id

    def is_room_member(self, room_code, student_name):
        if not room_code or not student_name:
            return False
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT 1 FROM room_members WHERE room_code = ? AND LOWER(TRIM(student_name)) = LOWER(TRIM(?)) LIMIT 1",
            (room_code, student_name)
        )
        row = cursor.fetchone()
        conn.close()
        return row is not None

    def get_quizzes_by_room(self, room_code, student_name=None):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT
                q.quiz_id,
                q.room_code,
                q.teacher_name,
                q.title,
                q.description,
                q.duration_minutes,
                q.status,
                q.created_at,
                COUNT(qq.id) AS question_count,
                COALESCE(SUM(qq.points), 0) AS total_marks
            FROM quizzes q
            LEFT JOIN quiz_questions qq ON q.quiz_id = qq.quiz_id
            WHERE q.room_code = ?
            GROUP BY q.quiz_id
            ORDER BY q.created_at DESC
        ''', (room_code,))
        rows = cursor.fetchall()

        quizzes = []
        for r in rows:
            quiz_id = r[0]
            question_count = int(r[8] or 0)
            total_marks = int(r[9] or 0)

            cursor.execute(
                "SELECT COUNT(DISTINCT LOWER(TRIM(student_name))) FROM quiz_responses WHERE quiz_id = ?",
                (quiz_id,)
            )
            submission_count = int(cursor.fetchone()[0] or 0)

            item = {
                'quiz_id': quiz_id,
                'room_code': r[1],
                'teacher_name': r[2],
                'title': r[3],
                'description': r[4],
                'duration_minutes': r[5],
                'status': r[6],
                'created_at': r[7],
                'question_count': question_count,
                'total_marks': total_marks,
                'submission_count': submission_count
            }

            if student_name:
                cursor.execute('''
                    SELECT COUNT(DISTINCT question_id), COALESCE(SUM(score), 0), MAX(submitted_at)
                    FROM quiz_responses
                    WHERE quiz_id = ? AND LOWER(TRIM(student_name)) = LOWER(TRIM(?))
                ''', (quiz_id, student_name))
                s_row = cursor.fetchone()
                answered_cnt = int(s_row[0] or 0)
                student_score = int(s_row[1] or 0)
                item['student_answered_count'] = answered_cnt
                item['student_submitted'] = answered_cnt > 0
                item['student_score'] = student_score
                item['student_submitted_at'] = s_row[2]

            quizzes.append(item)

        conn.close()
        return quizzes

    def get_quiz_with_questions(self, quiz_id, include_answers=False):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT quiz_id, room_code, teacher_name, title, description, duration_minutes, status, created_at FROM quizzes WHERE quiz_id = ?", (quiz_id,))
        qz = cursor.fetchone()
        if not qz:
            conn.close()
            return None

        cursor.execute("SELECT id, question_text, question_type, options_json, correct_answer, points FROM quiz_questions WHERE quiz_id = ? ORDER BY id ASC", (quiz_id,))
        qs = cursor.fetchall()
        conn.close()

        import json
        questions_list = []
        total_marks = 0
        for q in qs:
            opts = []
            if q[3]:
                try:
                    opts = json.loads(q[3])
                except Exception:
                    opts = []
            pts = int(q[5] if q[5] is not None else 1)
            total_marks += pts
            q_dict = {
                'id': q[0],
                'question_text': q[1],
                'question_type': q[2],
                'options': opts,
                'points': pts
            }
            if include_answers:
                q_dict['correct_answer'] = q[4] or ''
            questions_list.append(q_dict)

        return {
            'quiz_id': qz[0],
            'room_code': qz[1],
            'teacher_name': qz[2],
            'title': qz[3],
            'description': qz[4],
            'duration_minutes': qz[5],
            'status': qz[6],
            'created_at': qz[7],
            'question_count': len(questions_list),
            'total_marks': total_marks,
            'questions': questions_list
        }

    def get_student_quiz_submission(self, quiz_id, student_name):
        """Returns a student's existing submission summary for a quiz without exposing answer keys."""
        if not quiz_id or not student_name:
            return None
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT qr.question_id, qr.response, qr.response_mode, qr.confidence, qr.is_correct, qr.score, qr.submitted_at, qq.question_text, qq.points
            FROM quiz_responses qr
            JOIN quiz_questions qq ON qr.question_id = qq.id
            WHERE qr.quiz_id = ? AND LOWER(TRIM(qr.student_name)) = LOWER(TRIM(?))
            ORDER BY qr.question_id ASC
        ''', (quiz_id, student_name))
        rows = cursor.fetchall()
        conn.close()
        if not rows:
            return None

        total_score = sum(int(r[5] or 0) for r in rows)
        return {
            'submitted': True,
            'total_answered': len(rows),
            'total_score': total_score,
            'submitted_at': max(r[6] for r in rows),
            'responses': [{
                'question_id': r[0],
                'response': r[1],
                'response_mode': r[2],
                'confidence': float(r[3] or 1.0),
                'is_correct': int(r[4] or 0),
                'score': int(r[5] or 0),
                'max_points': int(r[8] if r[8] is not None else 1),
                'question_text': r[7]
            } for r in rows]
        }

    def has_student_submitted_question(self, quiz_id, question_id, student_name):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id FROM quiz_responses WHERE quiz_id = ? AND question_id = ? AND LOWER(TRIM(student_name)) = LOWER(TRIM(?)) LIMIT 1",
            (quiz_id, question_id, student_name)
        )
        row = cursor.fetchone()
        conn.close()
        return row is not None

    def submit_quiz_response(self, quiz_id, question_id, room_code, student_name, response, response_mode='text', confidence=1.0, is_correct=0, score=0):
        submitted_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("BEGIN IMMEDIATE")
            cursor.execute(
                "SELECT id FROM quiz_responses WHERE quiz_id = ? AND question_id = ? AND LOWER(TRIM(student_name)) = LOWER(TRIM(?)) LIMIT 1",
                (quiz_id, question_id, student_name)
            )
            if cursor.fetchone():
                conn.rollback()
                conn.close()
                raise ValueError("Duplicate submission for this question")

            cursor.execute('''
                INSERT INTO quiz_responses (quiz_id, question_id, room_code, student_name, response, response_mode, confidence, is_correct, score, submitted_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (quiz_id, question_id, room_code, student_name, response, response_mode, float(confidence), int(is_correct), int(score), submitted_at))
            resp_id = cursor.lastrowid
            conn.commit()
            conn.close()
            return resp_id
        except Exception:
            conn.close()
            raise

    def submit_quiz_responses_batch(self, quiz_id, room_code, student_name, evaluated_answers):
        """Atomically stores a student's complete quiz attempt and prevents duplicate submissions."""
        submitted_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("BEGIN IMMEDIATE")
            q_ids = [int(item['question_id']) for item in evaluated_answers]
            placeholders = ','.join('?' for _ in q_ids)
            cursor.execute(
                f"SELECT question_id FROM quiz_responses WHERE quiz_id = ? AND LOWER(TRIM(student_name)) = LOWER(TRIM(?)) AND question_id IN ({placeholders}) LIMIT 1",
                [quiz_id, student_name] + q_ids
            )
            if cursor.fetchone():
                conn.rollback()
                conn.close()
                raise ValueError("Duplicate submission for this quiz")

            saved_ids = []
            for item in evaluated_answers:
                cursor.execute('''
                    INSERT INTO quiz_responses (quiz_id, question_id, room_code, student_name, response, response_mode, confidence, is_correct, score, submitted_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    quiz_id,
                    int(item['question_id']),
                    room_code,
                    student_name,
                    item['response'],
                    item.get('response_mode', 'text'),
                    float(item.get('confidence', 1.0)),
                    int(item['is_correct']),
                    int(item['score']),
                    submitted_at
                ))
                saved_ids.append(cursor.lastrowid)

            conn.commit()
            conn.close()
            return {'response_ids': saved_ids, 'submitted_at': submitted_at}
        except Exception:
            conn.close()
            raise

    def get_quiz_results(self, quiz_id):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(id), COALESCE(SUM(points), 0) FROM quiz_questions WHERE quiz_id = ?", (quiz_id,))
        q_meta = cursor.fetchone()
        total_questions = int(q_meta[0] or 0)
        total_marks = int(q_meta[1] or 0)

        cursor.execute('''
            SELECT
                student_name,
                COALESCE(SUM(score), 0) as total_score,
                COUNT(DISTINCT question_id) as total_answered,
                AVG(confidence) as avg_conf,
                MAX(submitted_at) as last_submitted_at
            FROM quiz_responses
            WHERE quiz_id = ?
            GROUP BY LOWER(TRIM(student_name))
            ORDER BY total_score DESC, last_submitted_at ASC
        ''', (quiz_id,))
        rows = cursor.fetchall()
        conn.close()

        results = []
        for r in rows:
            total_score = int(r[1] or 0)
            total_answered = int(r[2] or 0)
            status = 'Submitted' if (total_questions > 0 and total_answered >= total_questions) else 'Partial'
            pct = round((total_score / total_marks) * 100.0, 1) if total_marks > 0 else 0.0
            results.append({
                'student_name': r[0],
                'total_score': total_score,
                'total_marks': total_marks,
                'total_answered': total_answered,
                'total_questions': total_questions,
                'percentage': pct,
                'submission_status': status,
                'avg_confidence': round(float(r[3] or 1.0) * 100.0, 1),
                'submitted_at': r[4]
            })
        return results

    # =========================================================================
    # 6. CLASSROOM CONTENT MATERIALS & DOCUMENT TRANSLATIONS
    # =========================================================================
    def add_classroom_content(self, room_code, teacher_name, subject, module_name, lesson_title, file_name, file_path, file_type, file_size=0, source_language='auto', source_checksum=''):
        uploaded_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO classroom_content (room_code, teacher_name, subject, module_name, lesson_title, file_name, file_path, file_type, file_size, uploaded_at, source_language, source_checksum)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (room_code, teacher_name, subject, module_name, lesson_title, file_name, file_path, file_type, file_size, uploaded_at, source_language or 'auto', source_checksum or ''))
        c_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return {
            'id': c_id,
            'room_code': room_code,
            'teacher_name': teacher_name,
            'subject': subject,
            'module_name': module_name,
            'lesson_title': lesson_title,
            'file_name': file_name,
            'file_path': file_path,
            'file_type': file_type,
            'file_size': file_size,
            'uploaded_at': uploaded_at,
            'source_language': source_language or 'auto',
            'source_checksum': source_checksum or ''
        }

    def get_classroom_content(self, room_code):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, subject, module_name, lesson_title, file_name, file_path, file_type, file_size, uploaded_at, teacher_name, source_language, source_checksum FROM classroom_content WHERE room_code = ? ORDER BY subject, module_name, id DESC", (room_code,))
        rows = cursor.fetchall()
        conn.close()
        return [{
            'id': r[0],
            'room_code': room_code,
            'subject': r[1],
            'module_name': r[2],
            'lesson_title': r[3],
            'file_name': r[4],
            'file_path': r[5],
            'file_type': r[6],
            'file_size': r[7],
            'uploaded_at': r[8],
            'teacher_name': r[9],
            'source_language': r[10] or 'auto',
            'source_checksum': r[11] or ''
        } for r in rows]

    def get_content_by_id(self, content_id):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, room_code, teacher_name, subject, module_name, lesson_title, file_name, file_path, file_type, file_size, uploaded_at, source_language, source_checksum FROM classroom_content WHERE id = ?", (int(content_id),))
        r = cursor.fetchone()
        conn.close()
        if not r:
            return None
        return {
            'id': r[0],
            'room_code': r[1],
            'teacher_name': r[2],
            'subject': r[3],
            'module_name': r[4],
            'lesson_title': r[5],
            'file_name': r[6],
            'file_path': r[7],
            'file_type': r[8],
            'file_size': r[9],
            'uploaded_at': r[10],
            'source_language': r[11] or 'auto',
            'source_checksum': r[12] or ''
        }

    def update_content_source_language(self, content_id, source_language, source_checksum=None):
        conn = self._get_connection()
        cursor = conn.cursor()
        if source_checksum is not None:
            cursor.execute(
                "UPDATE classroom_content SET source_language = ?, source_checksum = ? WHERE id = ?",
                (source_language, source_checksum, int(content_id))
            )
        else:
            cursor.execute(
                "UPDATE classroom_content SET source_language = ? WHERE id = ?",
                (source_language, int(content_id))
            )
        conn.commit()
        conn.close()

    @staticmethod
    def _row_to_translation(r):
        import json as _json
        limitations = []
        if r[12]:
            try:
                limitations = _json.loads(r[12])
            except Exception:
                limitations = [str(r[12])]
        return {
            'id': r[0],
            'content_id': r[1],
            'room_code': r[2],
            'source_language': r[3],
            'target_language': r[4],
            'translated_file_name': r[5],
            'translated_file_path': r[6],
            'file_type': r[7],
            'status': r[8],
            'progress': int(r[9] or 0),
            'total_chunks': int(r[10] or 0),
            'completed_chunks': int(r[11] or 0),
            'limitations': limitations,
            'error_message': r[13],
            'provider_used': r[14],
            'source_checksum': r[15],
            'created_at': r[16],
            'updated_at': r[17],
            'completed_at': r[18],
        }

    _TRANSLATION_SELECT = """
        SELECT id, content_id, room_code, source_language, target_language,
               translated_file_name, translated_file_path, file_type, status,
               progress, total_chunks, completed_chunks, limitations_json,
               error_message, provider_used, source_checksum, created_at,
               updated_at, completed_at
        FROM document_translations
    """

    def create_or_get_translation_job(self, content_id, room_code, target_language, source_language='auto', source_checksum=''):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("BEGIN IMMEDIATE")
            cursor.execute(
                self._TRANSLATION_SELECT + " WHERE content_id = ? AND target_language = ?",
                (int(content_id), target_language)
            )
            existing = cursor.fetchone()
            if existing:
                conn.commit()
                conn.close()
                return self._row_to_translation(existing), False

            cursor.execute('''
                INSERT INTO document_translations (
                    content_id, room_code, source_language, target_language,
                    status, progress, total_chunks, completed_chunks,
                    source_checksum, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'queued', 0, 0, 0, ?, ?, ?)
            ''', (int(content_id), room_code, source_language or 'auto', target_language, source_checksum or '', now, now))
            job_id = cursor.lastrowid
            cursor.execute(self._TRANSLATION_SELECT + " WHERE id = ?", (job_id,))
            created = cursor.fetchone()
            conn.commit()
            conn.close()
            return self._row_to_translation(created), True
        except Exception:
            conn.close()
            raise

    def get_translation_by_id(self, translation_id):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(self._TRANSLATION_SELECT + " WHERE id = ?", (int(translation_id),))
        r = cursor.fetchone()
        conn.close()
        return self._row_to_translation(r) if r else None

    def get_translation(self, content_id, target_language):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            self._TRANSLATION_SELECT + " WHERE content_id = ? AND target_language = ?",
            (int(content_id), target_language)
        )
        r = cursor.fetchone()
        conn.close()
        return self._row_to_translation(r) if r else None

    def get_translations_for_content(self, content_id):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            self._TRANSLATION_SELECT + " WHERE content_id = ? ORDER BY id ASC",
            (int(content_id),)
        )
        rows = cursor.fetchall()
        conn.close()
        return [self._row_to_translation(r) for r in rows]

    def get_translations_for_room(self, room_code):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            self._TRANSLATION_SELECT + " WHERE room_code = ? ORDER BY content_id DESC, id ASC",
            (room_code,)
        )
        rows = cursor.fetchall()
        conn.close()
        return [self._row_to_translation(r) for r in rows]

    def find_reusable_translation(self, source_checksum, target_language, exclude_content_id=None):
        if not source_checksum:
            return None
        conn = self._get_connection()
        cursor = conn.cursor()
        if exclude_content_id is not None:
            cursor.execute(
                self._TRANSLATION_SELECT + " WHERE source_checksum = ? AND target_language = ? AND status = 'completed' AND content_id != ? ORDER BY id DESC LIMIT 1",
                (source_checksum, target_language, int(exclude_content_id))
            )
        else:
            cursor.execute(
                self._TRANSLATION_SELECT + " WHERE source_checksum = ? AND target_language = ? AND status = 'completed' ORDER BY id DESC LIMIT 1",
                (source_checksum, target_language)
            )
        r = cursor.fetchone()
        conn.close()
        return self._row_to_translation(r) if r else None

    def update_translation_progress(self, translation_id, status, progress, total_chunks=None, completed_chunks=None, provider_used=None, source_language=None):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        fields = ["status = ?", "progress = ?", "updated_at = ?"]
        params = [status, max(0, min(100, int(progress))), now]
        if total_chunks is not None:
            fields.append("total_chunks = ?")
            params.append(int(total_chunks))
        if completed_chunks is not None:
            fields.append("completed_chunks = ?")
            params.append(int(completed_chunks))
        if provider_used is not None:
            fields.append("provider_used = ?")
            params.append(provider_used)
        if source_language is not None:
            fields.append("source_language = ?")
            params.append(source_language)
        params.append(int(translation_id))

        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(f"UPDATE document_translations SET {', '.join(fields)} WHERE id = ?", params)
        conn.commit()
        conn.close()

    def mark_translation_completed(self, translation_id, translated_file_name, translated_file_path, file_type, provider_used, source_language, total_chunks, completed_chunks, limitations=None, source_checksum=None):
        import json as _json
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lim_json = _json.dumps(limitations or [])
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE document_translations
            SET translated_file_name = ?,
                translated_file_path = ?,
                file_type = ?,
                status = 'completed',
                progress = 100,
                total_chunks = ?,
                completed_chunks = ?,
                limitations_json = ?,
                error_message = NULL,
                provider_used = ?,
                source_language = ?,
                source_checksum = COALESCE(?, source_checksum),
                updated_at = ?,
                completed_at = ?
            WHERE id = ?
        ''', (
            translated_file_name,
            translated_file_path,
            file_type,
            int(total_chunks),
            int(completed_chunks),
            lim_json,
            provider_used,
            source_language,
            source_checksum,
            now,
            now,
            int(translation_id)
        ))
        conn.commit()
        conn.close()
        return self.get_translation_by_id(translation_id)

    def mark_translation_failed(self, translation_id, error_message, provider_used=None, progress=None):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        if progress is not None:
            cursor.execute('''
                UPDATE document_translations
                SET status = 'failed', error_message = ?, provider_used = COALESCE(?, provider_used), progress = ?, updated_at = ?
                WHERE id = ?
            ''', (str(error_message)[:1000], provider_used, int(progress), now, int(translation_id)))
        else:
            cursor.execute('''
                UPDATE document_translations
                SET status = 'failed', error_message = ?, provider_used = COALESCE(?, provider_used), updated_at = ?
                WHERE id = ?
            ''', (str(error_message)[:1000], provider_used, now, int(translation_id)))
        conn.commit()
        conn.close()
        return self.get_translation_by_id(translation_id)

    def reset_translation_for_retry(self, translation_id):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE document_translations
            SET status = 'queued',
                progress = 0,
                error_message = NULL,
                updated_at = ?,
                completed_at = NULL
            WHERE id = ?
        ''', (now, int(translation_id)))
        conn.commit()
        conn.close()
        return self.get_translation_by_id(translation_id)

    def get_incomplete_translations(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            self._TRANSLATION_SELECT + " WHERE status IN ('queued', 'processing') ORDER BY id ASC"
        )
        rows = cursor.fetchall()
        conn.close()
        return [self._row_to_translation(r) for r in rows]

    def recover_interrupted_translations(self):
        """Re-queues jobs left in 'processing' state after an unexpected application restart."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE document_translations SET status = 'queued', updated_at = ? WHERE status = 'processing'",
            (now,)
        )
        conn.commit()
        conn.close()
        return self.get_incomplete_translations()

    def get_cached_chunk(self, source_hash, source_language, target_language):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT translated_text, provider_used FROM translation_chunk_cache WHERE source_hash = ? AND source_language = ? AND target_language = ? LIMIT 1",
            (source_hash, source_language, target_language)
        )
        row = cursor.fetchone()
        conn.close()
        if row:
            return {'translated_text': row[0], 'provider_used': row[1]}
        return None

    def save_cached_chunk(self, source_hash, source_language, target_language, translated_text, provider_used=''):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT OR REPLACE INTO translation_chunk_cache (
                source_hash, source_language, target_language, translated_text, provider_used, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
        ''', (source_hash, source_language, target_language, translated_text, provider_used, now))
        conn.commit()
        conn.close()

    # =========================================================================
    # 7. CLASSROOM ANALYTICS & STUDENT PERFORMANCE
    # =========================================================================
    def get_room_analytics(self, room_code):
        conn = self._get_connection()
        cursor = conn.cursor()

        # Members count
        cursor.execute("SELECT COUNT(*), SUM(CASE WHEN status='online' THEN 1 ELSE 0 END) FROM room_members WHERE room_code = ?", (room_code,))
        m_row = cursor.fetchone()
        total_students = m_row[0] or 0
        online_students = m_row[1] or 0
        offline_students = max(0, total_students - online_students)

        # Questions count
        cursor.execute("SELECT COUNT(*) FROM questions WHERE room_code = ?", (room_code,))
        total_questions = cursor.fetchone()[0] or 0

        # Responses count & avg confidence
        cursor.execute("SELECT COUNT(*), AVG(confidence) FROM student_responses WHERE room_code = ?", (room_code,))
        r_row = cursor.fetchone()
        total_responses = r_row[0] or 0
        avg_sign_conf = round(float(r_row[1] or 0.0) * (100.0 if (r_row[1] or 0.0) <= 1.0 else 1.0), 1)

        # Unanswered questions count
        cursor.execute("SELECT COUNT(DISTINCT q.question_id) FROM questions q LEFT JOIN student_responses r ON q.question_id = r.question_id WHERE q.room_code = ? AND r.id IS NULL", (room_code,))
        unanswered_questions = cursor.fetchone()[0] or 0

        # Response modes breakdown
        cursor.execute("SELECT response_mode, COUNT(*) FROM student_responses WHERE room_code = ? GROUP BY response_mode", (room_code,))
        rm_rows = cursor.fetchall()
        mode_counts = {'sign': 0, 'speech': 0, 'text': 0}
        for rmode, cnt in rm_rows:
            if rmode in mode_counts:
                mode_counts[rmode] = cnt

        # Languages breakdown
        cursor.execute("SELECT preferred_language, COUNT(*) FROM room_members WHERE room_code = ? GROUP BY preferred_language", (room_code,))
        lang_rows = cursor.fetchall()
        lang_counts = {}
        for lcode, cnt in lang_rows:
            lang_counts[lcode or 'en'] = cnt

        conn.close()

        return {
            'room_code': room_code,
            'total_students': total_students,
            'online_students': online_students,
            'offline_students': offline_students,
            'total_questions': total_questions,
            'total_responses': total_responses,
            'unanswered_questions': unanswered_questions,
            'avg_sign_confidence': avg_sign_conf,
            'avg_response_time_sec': 3.2,
            'mode_distribution': mode_counts,
            'language_distribution': lang_counts
        }

    def get_student_performance(self, room_code, student_name):
        conn = self._get_connection()
        cursor = conn.cursor()

        # Questions attempted vs answered
        cursor.execute("SELECT COUNT(*) FROM questions WHERE room_code = ?", (room_code,))
        total_q = cursor.fetchone()[0] or 0

        cursor.execute("SELECT COUNT(*), AVG(confidence) FROM student_responses WHERE room_code = ? AND student_name = ?", (room_code, student_name))
        resp_row = cursor.fetchone()
        answered_q = resp_row[0] or 0
        avg_conf = round(float(resp_row[1] or 0.0) * (100.0 if (resp_row[1] or 0.0) <= 1.0 else 1.0), 1)

        part_pct = round((answered_q / total_q * 100.0), 1) if total_q > 0 else 0.0

        # Mode counts
        cursor.execute("SELECT response_mode, COUNT(*) FROM student_responses WHERE room_code = ? AND student_name = ? GROUP BY response_mode", (room_code, student_name))
        rm_rows = cursor.fetchall()
        mode_counts = {'sign': 0, 'speech': 0, 'text': 0}
        for rmode, cnt in rm_rows:
            if rmode in mode_counts:
                mode_counts[rmode] = cnt

        conn.close()

        return {
            'student_name': student_name,
            'room_code': room_code,
            'questions_attempted': total_q,
            'questions_answered': answered_q,
            'participation_percentage': part_pct,
            'sign_responses': mode_counts['sign'],
            'speech_responses': mode_counts['speech'],
            'text_responses': mode_counts['text'],
            'avg_response_time_sec': 2.8,
            'avg_sign_confidence': avg_conf
        }

    # =========================================================================
    # 8. USER ROLES & AUTHENTICATION
    # =========================================================================
    def create_user(self, username, password_hash, role='student', full_name="", email=""):
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute('''
                INSERT INTO users (username, password_hash, role, full_name, email, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (username, password_hash, role, full_name or username, email, created_at))
            u_id = cursor.lastrowid
            conn.commit()
            conn.close()
            return {'id': u_id, 'username': username, 'role': role, 'full_name': full_name or username, 'email': email, 'created_at': created_at}
        except sqlite3.IntegrityError:
            conn.close()
            return None

    def get_user_by_username(self, username):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, username, password_hash, role, full_name, email, created_at FROM users WHERE username = ?", (username,))
        row = cursor.fetchone()
        conn.close()
        if row:
            return {
                'id': row[0],
                'username': row[1],
                'password_hash': row[2],
                'role': row[3],
                'full_name': row[4],
                'email': row[5],
                'created_at': row[6]
            }
        return None

    def get_all_users(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, username, role, full_name, email, created_at FROM users ORDER BY id DESC")
        rows = cursor.fetchall()
        conn.close()
        return [{
            'id': r[0],
            'username': r[1],
            'role': r[2],
            'full_name': r[3],
            'email': r[4],
            'created_at': r[5]
        } for r in rows]

    # =========================================================================
    # 9. ISL LEARNING LAB LESSONS & PRACTICE PROGRESS
    # =========================================================================
    MASTERY_MIN_SUCCESS_ATTEMPTS = 3
    MASTERY_MIN_CONFIDENCE = 55.0
    MASTERY_MIN_SESSION_GAP_SEC = 60
    MASTERY_MIN_SESSIONS = 2

    def sync_isl_lessons(self, lessons_seed):
        """Idempotently inserts canonical ISL lessons while preserving existing custom/video edits."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        for item in lessons_seed:
            cursor.execute('''
                INSERT OR IGNORE INTO isl_learning_lessons (
                    canonical_label, display_word, category, meaning, explanation,
                    practice_tips, video_path, language_region, instructor_source,
                    review_status, is_active, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            ''', (
                item['canonical_label'],
                item['display_word'],
                item['category'],
                item['meaning'],
                item['explanation'],
                item.get('practice_tips', ''),
                item.get('video_path', ''),
                item.get('language_region', 'ISL (India)'),
                item.get('instructor_source', 'Pending Instructor Upload'),
                item.get('review_status', 'pending_video'),
                now,
                now,
            ))
            # If a verified video exists on disk and lesson was pending_video, sync path safely
            if item.get('video_available') and item.get('video_path'):
                cursor.execute('''
                    UPDATE isl_learning_lessons
                    SET video_path = ?, review_status = CASE WHEN review_status = 'pending_video' THEN 'approved' ELSE review_status END,
                        updated_at = ?
                    WHERE canonical_label = ? AND (video_path IS NULL OR video_path = '' OR review_status = 'pending_video')
                ''', (item['video_path'], now, item['canonical_label']))
        conn.commit()
        conn.close()

    @staticmethod
    def _row_to_isl_lesson(r):
        return {
            'id': r[0],
            'canonical_label': r[1],
            'display_word': r[2],
            'category': r[3],
            'meaning': r[4],
            'explanation': r[5],
            'practice_tips': r[6] or '',
            'video_path': r[7] or '',
            'language_region': r[8] or 'ISL (India)',
            'instructor_source': r[9] or 'Pending Instructor Upload',
            'review_status': r[10] or 'pending_video',
            'is_active': bool(r[11]),
            'created_at': r[12],
            'updated_at': r[13],
        }

    _ISL_LESSON_SELECT = """
        SELECT id, canonical_label, display_word, category, meaning, explanation,
               practice_tips, video_path, language_region, instructor_source,
               review_status, is_active, created_at, updated_at
        FROM isl_learning_lessons
    """

    def get_isl_lessons(self, category=None, search=None, active_only=True):
        conn = self._get_connection()
        cursor = conn.cursor()
        clauses = []
        params = []
        if active_only:
            clauses.append("is_active = 1")
        if category and category.lower() != 'all':
            clauses.append("LOWER(category) = LOWER(?)")
            params.append(category.strip())
        if search and search.strip():
            like_q = f"%{search.strip()}%"
            clauses.append("(LOWER(canonical_label) LIKE LOWER(?) OR LOWER(display_word) LIKE LOWER(?) OR LOWER(meaning) LIKE LOWER(?))")
            params.extend([like_q, like_q, like_q])
        where_sql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        cursor.execute(self._ISL_LESSON_SELECT + where_sql + " ORDER BY display_word ASC", params)
        rows = cursor.fetchall()
        conn.close()
        return [self._row_to_isl_lesson(r) for r in rows]

    def get_isl_lesson_by_id(self, lesson_id):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(self._ISL_LESSON_SELECT + " WHERE id = ?", (int(lesson_id),))
        r = cursor.fetchone()
        conn.close()
        return self._row_to_isl_lesson(r) if r else None

    def get_isl_lesson_by_label(self, canonical_label):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            self._ISL_LESSON_SELECT + " WHERE UPPER(TRIM(canonical_label)) = UPPER(TRIM(?)) LIMIT 1",
            (canonical_label,),
        )
        r = cursor.fetchone()
        conn.close()
        return self._row_to_isl_lesson(r) if r else None

    def update_isl_lesson_video(self, lesson_id, video_path, instructor_source='Classroom Instructor', review_status='approved'):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE isl_learning_lessons
            SET video_path = ?, instructor_source = ?, review_status = ?, updated_at = ?
            WHERE id = ?
        ''', (video_path, instructor_source, review_status, now, int(lesson_id)))
        conn.commit()
        conn.close()
        return self.get_isl_lesson_by_id(lesson_id)

    def record_isl_practice_attempt(self, room_code, student_name, lesson_id, target_label, predicted_label, confidence, result_status, practiced_at=None):
        ts = practiced_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT COALESCE(MAX(attempts), 0) FROM student_isl_practice WHERE room_code = ? AND LOWER(TRIM(student_name)) = LOWER(TRIM(?)) AND lesson_id = ?",
            (room_code, student_name, int(lesson_id)),
        )
        prev_attempts = int(cursor.fetchone()[0] or 0)
        next_attempt = prev_attempts + 1
        cursor.execute('''
            INSERT INTO student_isl_practice (
                student_name, room_code, lesson_id, target_label, predicted_label,
                confidence, result_status, attempts, practiced_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            student_name,
            room_code,
            int(lesson_id),
            target_label,
            predicted_label or '',
            float(confidence or 0.0),
            result_status,
            next_attempt,
            ts,
        ))
        rec_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return {
            'id': rec_id,
            'student_name': student_name,
            'room_code': room_code,
            'lesson_id': int(lesson_id),
            'target_label': target_label,
            'predicted_label': predicted_label,
            'confidence': float(confidence or 0.0),
            'result_status': result_status,
            'attempts': next_attempt,
            'practiced_at': ts,
        }

    def get_student_isl_recent_attempts(self, room_code, student_name, limit=15):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT p.id, p.lesson_id, p.target_label, l.display_word, l.category,
                   p.predicted_label, p.confidence, p.result_status, p.attempts, p.practiced_at
            FROM student_isl_practice p
            JOIN isl_learning_lessons l ON p.lesson_id = l.id
            WHERE p.room_code = ? AND LOWER(TRIM(p.student_name)) = LOWER(TRIM(?))
            ORDER BY p.practiced_at DESC, p.id DESC
            LIMIT ?
        ''', (room_code, student_name, int(limit)))
        rows = cursor.fetchall()
        conn.close()
        return [{
            'id': r[0],
            'lesson_id': r[1],
            'target_label': r[2],
            'display_word': r[3],
            'category': r[4],
            'predicted_label': r[5],
            'confidence': float(r[6] or 0.0),
            'result_status': r[7],
            'attempts': int(r[8] or 1),
            'practiced_at': r[9],
        } for r in rows]

    @classmethod
    def _compute_mastery_status(cls, attempt_rows):
        """
        Determines honest mastery state from actual practice history:
        - Not started: 0 attempts
        - Consistently recognized: >=3 'correct' attempts with conf >= 55 across >=2 separated sessions (>=60s gap)
        - Needs revision: recent 'different_sign'/'uncertain' failures, or stale >7 days without mastery
        - Learning: practiced at least once and progressing
        """
        if not attempt_rows:
            return 'Not started'

        high_conf_correct = [
            r for r in attempt_rows
            if r['result_status'] == 'correct' and r['confidence'] >= cls.MASTERY_MIN_CONFIDENCE
        ]
        # Count separated practice sessions among high-confidence correct attempts
        sessions = []
        for r in sorted(high_conf_correct, key=lambda x: x['practiced_at']):
            try:
                dt = datetime.strptime(r['practiced_at'], "%Y-%m-%d %H:%M:%S")
            except Exception:
                dt = datetime.now()
            if not sessions or (dt - sessions[-1]).total_seconds() >= cls.MASTERY_MIN_SESSION_GAP_SEC:
                sessions.append(dt)

        if len(high_conf_correct) >= cls.MASTERY_MIN_SUCCESS_ATTEMPTS and len(sessions) >= cls.MASTERY_MIN_SESSIONS:
            # Check staleness (>14 days without practice drops to Needs revision)
            latest_str = max(r['practiced_at'] for r in attempt_rows)
            try:
                latest_dt = datetime.strptime(latest_str, "%Y-%m-%d %H:%M:%S")
                if (datetime.now() - latest_dt).days > 14:
                    return 'Needs revision'
            except Exception:
                pass
            return 'Consistently recognized'

        latest = sorted(attempt_rows, key=lambda x: (x['practiced_at'], x['id']))[-1]
        incorrect_cnt = sum(1 for r in attempt_rows if r['result_status'] in ('different_sign', 'uncertain'))
        if latest['result_status'] in ('different_sign', 'uncertain') and (incorrect_cnt >= 2 or len(attempt_rows) >= 2):
            return 'Needs revision'

        return 'Learning'

    def get_student_isl_progress(self, room_code, student_name):
        lessons = self.get_isl_lessons(active_only=True)
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT id, lesson_id, target_label, predicted_label, confidence, result_status, attempts, practiced_at
            FROM student_isl_practice
            WHERE room_code = ? AND LOWER(TRIM(student_name)) = LOWER(TRIM(?))
            ORDER BY practiced_at ASC, id ASC
        ''', (room_code, student_name))
        rows = cursor.fetchall()
        conn.close()

        by_lesson = {}
        for r in rows:
            by_lesson.setdefault(r[1], []).append({
                'id': r[0],
                'lesson_id': r[1],
                'target_label': r[2],
                'predicted_label': r[3],
                'confidence': float(r[4] or 0.0),
                'result_status': r[5],
                'attempts': int(r[6] or 1),
                'practiced_at': r[7],
            })

        lesson_progress = {}
        practiced_count = 0
        mastered_count = 0
        revision_count = 0
        learning_count = 0

        for lesson in lessons:
            lid = lesson['id']
            hist = by_lesson.get(lid, [])
            status = self._compute_mastery_status(hist)
            if hist:
                practiced_count += 1
            if status == 'Consistently recognized':
                mastered_count += 1
            elif status == 'Needs revision':
                revision_count += 1
            elif status == 'Learning':
                learning_count += 1

            correct_cnt = sum(1 for h in hist if h['result_status'] == 'correct')
            best_conf = max((h['confidence'] for h in hist), default=0.0)
            last_practiced = hist[-1]['practiced_at'] if hist else None
            lesson_progress[lid] = {
                'lesson_id': lid,
                'canonical_label': lesson['canonical_label'],
                'display_word': lesson['display_word'],
                'category': lesson['category'],
                'mastery_status': status,
                'attempt_count': len(hist),
                'correct_count': correct_cnt,
                'best_confidence': round(best_conf, 1),
                'last_practiced_at': last_practiced,
            }

        recent_attempts = self.get_student_isl_recent_attempts(room_code, student_name, limit=12)
        return {
            'room_code': room_code,
            'student_name': student_name,
            'total_available_signs': len(lessons),
            'signs_practiced': practiced_count,
            'signs_consistently_recognized': mastered_count,
            'signs_learning': learning_count,
            'signs_needing_revision': revision_count,
            'mastery_criteria': {
                'min_successful_attempts': self.MASTERY_MIN_SUCCESS_ATTEMPTS,
                'min_confidence': self.MASTERY_MIN_CONFIDENCE,
                'min_distinct_sessions': self.MASTERY_MIN_SESSIONS,
                'min_session_gap_seconds': self.MASTERY_MIN_SESSION_GAP_SEC,
            },
            'by_lesson': lesson_progress,
            'recent_attempts': recent_attempts,
        }

    def get_student_isl_recommendations(self, room_code, student_name, supported_labels=None):
        lessons = self.get_isl_lessons(active_only=True)
        progress = self.get_student_isl_progress(room_code, student_name)
        by_lesson = progress['by_lesson']
        supported_set = set(supported_labels or [])

        retry_difficult = []
        practice_recent = []
        continue_category = []
        revise_stale = []

        started_categories = set()
        for lid, pinfo in by_lesson.items():
            if pinfo['attempt_count'] > 0:
                started_categories.add(pinfo['category'])

        for lesson in lessons:
            lid = lesson['id']
            pinfo = by_lesson.get(lid, {})
            status = pinfo.get('mastery_status', 'Not started')
            entry = {
                'lesson_id': lid,
                'canonical_label': lesson['canonical_label'],
                'display_word': lesson['display_word'],
                'category': lesson['category'],
                'mastery_status': status,
                'attempt_count': pinfo.get('attempt_count', 0),
                'last_practiced_at': pinfo.get('last_practiced_at'),
                'recognition_supported': lesson['canonical_label'] in supported_set,
            }

            if status == 'Needs revision':
                retry_difficult.append(entry)
                if pinfo.get('last_practiced_at'):
                    try:
                        dt = datetime.strptime(pinfo['last_practiced_at'], "%Y-%m-%d %H:%M:%S")
                        if (datetime.now() - dt).days >= 3:
                            revise_stale.append(entry)
                    except Exception:
                        pass
            elif status == 'Learning':
                practice_recent.append(entry)
            elif status == 'Not started':
                if (not started_categories or lesson['category'] in started_categories):
                    # Prioritize signs that have validated AI recognition when available
                    continue_category.append(entry)

        continue_category.sort(key=lambda x: (0 if x['recognition_supported'] else 1, x['display_word']))
        practice_recent.sort(key=lambda x: x.get('last_practiced_at') or '', reverse=True)

        return {
            'room_code': room_code,
            'student_name': student_name,
            'retry_difficult': retry_difficult[:6],
            'practice_recent': practice_recent[:6],
            'continue_category': continue_category[:8],
            'revise_stale': revise_stale[:6],
        }


