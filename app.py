import os
if os.environ.get('DISABLE_EVENTLET_PATCH', '0') != '1':
    try:
        os.environ.setdefault('EVENTLET_NO_GREENDNS', 'yes')
        import eventlet
        eventlet.monkey_patch()
    except Exception:
        pass

import re
import sys
import json
import base64
import time
import logging
import numpy as np
import cv2
import mediapipe as mp
from flask import Flask, render_template, request, jsonify, Response, redirect, url_for, send_file
from flask_socketio import SocketIO, emit, join_room as socket_join_room, leave_room as socket_leave_room
from werkzeug.utils import secure_filename

# ---------------------------------------------------------------------------
# Structured logging — INFO level, consistent format
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger('sign_ai')

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from src.config import (
    BASE_DIR, MODELS_DIR
)
from src.realtime_engine import RealTimeInferenceEngine
from src.video_inference import run_video_file_inference
from src.database import ClassroomDatabase
from src.conversation_memory import ConversationMemoryStore
from src.translation_engine import (
    translate,
    get_supported_languages,
    get_document_supported_languages,
    is_document_translation_supported,
    is_supported_language,
    normalize_lang,
    SUPPORTED_LANGUAGES,
)
from src.document_translation_service import (
    ALLOWED_DOCUMENT_EXTENSIONS,
    DocumentTranslationService,
    compute_file_sha256,
    extract_preview_text,
    get_translated_docs_dir,
    resolve_translated_file_path,
    serialize_translation_for_api,
    validate_uploaded_file_content,
)
from src.offline_sync import get_sync_manager
from src.curriculum_assistant import generate_bilingual_lesson, list_curriculum_options
from src.worksheet_generator import generate_bilingual_worksheet, get_worksheet_by_id
from src.flashcard_generator import generate_flashcards, get_available_flashcard_packs
from src.ai_assistant import run_assistant
from src.word_level_inference import WordLevelInferenceService
from src.isl_learning_catalog import (
    CATEGORIES as ISL_CATEGORIES,
    ISL_VIDEOS_DIR,
    build_default_lessons_catalog,
    canonical_to_slug,
    get_lesson_reference_images,
    resolve_reference_image_path,
    save_videos_manifest,
)
from urllib.parse import quote as url_quote

# ---------------------------------------------------------------------------
# Flask application setup
# ---------------------------------------------------------------------------
app = Flask(__name__)

# SECRET_KEY — read from environment; never commit real keys
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'development-only-secret-change-in-production')

# Upload folder — auto-created; limited to 16 MB per request
app.config['UPLOAD_FOLDER'] = os.path.abspath(
    os.environ.get('UPLOAD_FOLDER') or os.path.join(BASE_DIR, 'static', 'uploads')
)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

# Ensure uploads and translated documents directories exist at startup
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
get_translated_docs_dir()
logger.info('Upload directory ready: %s', app.config['UPLOAD_FOLDER'])

# ---------------------------------------------------------------------------
# Flask-SocketIO — CORS origin configurable via environment variable
# ---------------------------------------------------------------------------
cors_origins = os.environ.get('SOCKETIO_CORS_ORIGINS', '*')
socketio = SocketIO(app, cors_allowed_origins=cors_origins, async_mode='eventlet')

# ---------------------------------------------------------------------------
# Database & conversation store — schema auto-initialized on construction
# ---------------------------------------------------------------------------
db = ClassroomDatabase()
conversation_store = ConversationMemoryStore()
doc_translation_service = DocumentTranslationService(db, app.config['UPLOAD_FOLDER'], socketio=socketio)
logger.info('Database initialized successfully')


def get_doc_translation_service() -> DocumentTranslationService:
    """Keeps DocumentTranslationService synchronized if tests swap app.db or UPLOAD_FOLDER."""
    doc_translation_service.db = db
    doc_translation_service.translator.db = db
    doc_translation_service.upload_folder = os.path.abspath(app.config['UPLOAD_FOLDER'])
    doc_translation_service.socketio = socketio
    return doc_translation_service


_word_engine = None
_isl_seeded_dbs = set()


def get_word_engine() -> WordLevelInferenceService:
    """Returns the singleton isolated WordLevelInferenceService (separate from sentence model)."""
    global _word_engine
    if _word_engine is None:
        _word_engine = WordLevelInferenceService()
    return _word_engine


def ensure_isl_lessons_seeded():
    """Seeds/syncs canonical 114 ISL lessons into active db cleanly once per db instance."""
    key = (id(db), getattr(db, 'db_path', None))
    if key in _isl_seeded_dbs:
        return
    try:
        lessons_seed = build_default_lessons_catalog()
        db.sync_isl_lessons(lessons_seed)
        _isl_seeded_dbs.add(key)
    except Exception as exc:
        logger.warning('Failed to seed ISL Learning Lab lessons: %s', exc)


ensure_isl_lessons_seeded()

# ---------------------------------------------------------------------------
# Cache-control headers for all responses
# ---------------------------------------------------------------------------
@app.after_request
def add_header(response):
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

# ---------------------------------------------------------------------------
# Global Real-Time Inference Engine — loaded ONCE (lazy singleton)
# model.eval() and torch.no_grad() are used inside RealTimeInferenceEngine
# ---------------------------------------------------------------------------
_engine = None

def get_engine():
    """
    Returns the singleton RealTimeInferenceEngine.
    Loads best_model_252.pth exactly once at first call.
    Raises on model file not found — logged as CRITICAL.
    """
    global _engine
    if _engine is None:
        try:
            _engine = RealTimeInferenceEngine()
            logger.info('Model loaded successfully: best_model_252.pth')
        except FileNotFoundError as e:
            logger.critical('Model file not found — inference unavailable: %s', e)
            raise
        except Exception as e:
            logger.critical('Failed to load inference engine: %s', e)
            raise
    return _engine

# ---------------------------------------------------------------------------
# Health check endpoint
# ---------------------------------------------------------------------------
@app.route('/health')
def health_check():
    """
    GET /health — Returns service status and model load state.
    Safe: does not expose internal paths or secrets.
    """
    try:
        eng = get_engine()
        model_loaded = eng is not None
    except Exception as e:
        logger.warning('Health check: engine not initialized: %s', e)
        model_loaded = False

    return jsonify({
        'status': 'ok' if model_loaded else 'degraded',
        'service': 'sign-ai',
        'model_loaded': model_loaded
    }), 200

# =========================================================================
# CLASSROOM PAGE ROUTES
# =========================================================================
@app.route('/')
def index_page():
    return render_template('index.html')

@app.route('/create-room')
def create_room_page():
    return render_template('create_room.html')

@app.route('/api/create_room', methods=['POST'])
def create_room_endpoint():
    teacher_name = request.form.get('teacher_name', '').strip()
    room_name = request.form.get('room_name', '').strip()
    subject = request.form.get('subject', '').strip()
    description = request.form.get('description', '')
    max_students = int(request.form.get('max_students', 30))
    # Do NOT log password
    password = request.form.get('password', '')

    room = db.create_room(teacher_name, room_name, subject, description, max_students, password)
    logger.info('Room created: %s by teacher: %s (subject: %s)', room['room_code'], teacher_name, subject)
    return redirect(url_for('teacher_dashboard_page', room_code=room['room_code']))

@app.route('/join-room')
def join_room_page():
    error = request.args.get('error')
    return render_template('join_room.html', error=error)

@app.route('/api/join_room', methods=['POST'])
def join_room_endpoint():
    student_name = request.form.get('student_name', '').strip()
    room_code = request.form.get('room_code', '').strip().upper()
    pref_lang = normalize_lang(request.form.get('student_preferred_language', 'en'), default='en')
    if not is_supported_language(pref_lang):
        pref_lang = 'en'
    # Do NOT log password
    password = request.form.get('password', '')

    room = db.get_room(room_code)
    if not room:
        return redirect(url_for('join_room_page', error="Invalid Room Code. Please check and try again."))

    if room['password'] and room['password'] != password:
        return redirect(url_for('join_room_page', error="Incorrect Room Password."))

    db.join_room(room_code, student_name, preferred_language=pref_lang)
    logger.info('Student joined room: %s (room: %s, lang: %s)', student_name, room_code, pref_lang)
    return redirect(url_for('student_dashboard_page', room_code=room_code, student_name=student_name))

@app.route('/teacher/<room_code>')
def teacher_dashboard_page(room_code):
    room = db.get_room(room_code)
    if not room:
        return redirect(url_for('index_page'))
    members = db.get_room_members(room_code)
    questions = db.get_questions_by_room(room_code)
    pending_requests = db.get_student_requests(room_code, status="pending")
    return render_template('teacher_dashboard.html', room=room, members=members, questions=questions, pending_requests=pending_requests)

@app.route('/student/<room_code>')
def student_dashboard_page(room_code):
    student_name = request.args.get('student_name', 'Student')
    room = db.get_room(room_code)
    if not room:
        return redirect(url_for('join_room_page', error="Room not found. Please check the Room Code."))
    member = db.get_room_member(room_code, student_name)
    preferred_language = member['preferred_language'] if member else 'hi'
    latest_question = db.get_latest_question(room_code)
    activity_logs = db.get_student_activity_logs(room_code, student_name)
    return render_template(
        'student_dashboard.html',
        room=room,
        student_name=student_name,
        preferred_language=preferred_language,
        latest_question=latest_question,
        activity_logs=activity_logs,
    )

@app.route('/history')
def history_page():
    room_code = request.args.get('room_code')
    student_name = request.args.get('student_name')
    logs = db.get_filtered_history(room_code=room_code, student_name=student_name)
    return render_template('history.html', logs=logs)

@app.route('/report/<room_code>')
def report_page(room_code):
    room = db.get_room(room_code)
    if not room:
        return redirect(url_for('index_page'))
    members = db.get_room_members(room_code)
    questions = db.get_questions_by_room(room_code)
    sign_logs = db.get_filtered_history(room_code=room_code)
    return render_template('report.html', room=room, members=members, questions=questions, sign_logs=sign_logs)

# =========================================================================
# QUESTION & ANSWER REST APIS
# =========================================================================
@app.route('/api/latest_question/<room_code>')
def latest_question_endpoint(room_code):
    q = db.get_latest_question(room_code)
    return jsonify(q or {})

@app.route('/api/question_responses/<question_id>')
def question_responses_endpoint(question_id):
    responses = db.get_responses_by_question(question_id)
    return jsonify({'responses': responses})

@app.route('/api/student_activity/<room_code>/<student_name>')
def student_activity_endpoint(room_code, student_name):
    logs = db.get_student_activity_logs(room_code, student_name)
    return jsonify({'activity_logs': logs})

# =========================================================================
# VERNACULAR SMART CLASSROOM REST APIS & OFFLINE SYNC
# =========================================================================
@app.route('/api/student/language', methods=['POST'])
def update_student_language_endpoint():
    """Persists a student's preferred language immediately via REST (alongside Socket.IO)."""
    data = request.get_json(silent=True) or {}
    room_code = str(data.get('room_code', '')).strip().upper()
    student_name = str(data.get('student_name', '')).strip()
    raw_lang = data.get('target_language') or data.get('preferred_language') or 'en'
    target_lang = normalize_lang(raw_lang, default='en')
    if not is_supported_language(target_lang):
        return jsonify({'error': f'Unsupported language: {raw_lang}', 'status': 'failed'}), 400
    if not room_code or not student_name:
        return jsonify({'error': 'Missing room_code or student_name', 'status': 'failed'}), 400
    room = db.get_room(room_code)
    if not room:
        return jsonify({'error': 'Classroom not found', 'status': 'failed'}), 404

    db.join_room(room_code, student_name, preferred_language=target_lang, preserve_existing_language=False)
    socketio.emit('student_status_broadcast', {
        'student_name': student_name,
        'room_code': room_code,
        'status': 'online',
        'preferred_language': target_lang,
    }, to=room_code)
    return jsonify({'status': 'success', 'room_code': room_code, 'student_name': student_name, 'preferred_language': target_lang})


@app.route('/api/languages', methods=['GET'])
def get_languages_endpoint():
    """Returns dictionary of supported languages and document translation capabilities."""
    return jsonify({
        'status': 'success',
        'languages': get_supported_languages(),
        'document_languages': get_document_supported_languages(),
        'provider': get_doc_translation_service().translator.get_provider_summary(),
        'default_language': 'sat'
    })

@app.route('/api/translate', methods=['POST'])
def translate_endpoint():
    """
    POST /api/translate — Real-time Vernacular Translation.
    Body: { "text": "...", "source_language": "hi", "target_language": "sat" }
    """
    data = request.json or {}
    text = data.get('text', '').strip()
    src_lang = data.get('source_language', 'hi').strip()
    target_lang = data.get('target_language', 'sat').strip()

    if not text:
        return jsonify({'error': 'Missing text parameter', 'status': 'failed'}), 400

    result = translate(text, src_lang, target_lang)
    return jsonify(result)

@app.route('/api/assistant', methods=['POST'])
def classroom_assistant_endpoint():
    """POST /api/assistant — Optional lesson-grounded assistant; keys stay server-side."""
    data = request.json or {}
    action = str(data.get('action', '')).strip().lower()
    lesson_content = data.get('lesson_content', '')
    question = data.get('question', '')
    target_language = data.get('target_language', 'en')
    if not isinstance(lesson_content, str) or not isinstance(question, str):
        return jsonify({'status': 'failed', 'error': 'lesson_content and question must be text'}), 400
    result, status_code = run_assistant(action, lesson_content, question, target_language)
    return jsonify(result), status_code

@app.route('/api/sync/status', methods=['GET'])
def sync_status_endpoint():
    """GET /api/sync/status — Returns offline readiness & sync details."""
    mgr = get_sync_manager()
    return jsonify(mgr.get_status())

@app.route('/api/sync/trigger', methods=['POST'])
def sync_trigger_endpoint():
    """POST /api/sync/trigger — Synchronizes curriculum, worksheets, and flashcards for offline mode."""
    mgr = get_sync_manager()
    res = mgr.trigger_synchronization()
    return jsonify(res)

@app.route('/api/curriculum/options', methods=['GET'])
def curriculum_options_endpoint():
    """GET /api/curriculum/options — Returns available grades, subjects, and topics."""
    return jsonify(list_curriculum_options())

@app.route('/api/curriculum/generate_lesson', methods=['POST'])
def generate_lesson_endpoint():
    """POST /api/curriculum/generate_lesson — Generates bilingual lesson plan."""
    data = request.json or {}
    grade = data.get('grade', 'class_1')
    subject = data.get('subject', 'fln_numeracy')
    topic_id = data.get('topic_id', 'c1_num_1_10')
    target_lang = data.get('target_language', 'sat')
    
    lesson = generate_bilingual_lesson(grade, subject, topic_id, target_lang)
    return jsonify(lesson)

@app.route('/api/worksheet/generate', methods=['POST'])
def generate_worksheet_endpoint():
    """POST /api/worksheet/generate — Generates bilingual worksheet."""
    data = request.json or {}
    grade = data.get('grade', 'Class 1')
    subject = data.get('subject', 'Numeracy')
    topic = data.get('topic', 'Numbers 1-10')
    target_lang = data.get('target_language', 'sat')
    difficulty = data.get('difficulty', 'Medium')

    worksheet = generate_bilingual_worksheet(grade, subject, topic, target_lang, difficulty)
    return jsonify(worksheet)

@app.route('/worksheet/print/<worksheet_id>')
def print_worksheet_page(worksheet_id):
    """GET /worksheet/print/<worksheet_id> — Renders printable bilingual worksheet HTML."""
    worksheet = get_worksheet_by_id(worksheet_id)
    if not worksheet:
        # Generate temporary worksheet if missing
        worksheet = generate_bilingual_worksheet("Class 1", "Numeracy", "Numbers 1-10", "sat", "Medium")
    return render_template('worksheet_print.html', worksheet=worksheet)

@app.route('/api/flashcards/packs', methods=['GET'])
def flashcard_packs_endpoint():
    """GET /api/flashcards/packs — Returns available flashcard categories."""
    return jsonify({'packs': get_available_flashcard_packs()})

@app.route('/api/flashcards/generate', methods=['POST'])
def generate_flashcards_endpoint():
    """POST /api/flashcards/generate — Generates visual flashcards with audio support."""
    data = request.json or {}
    pack_id = data.get('pack_id', 'classroom_objects')
    target_lang = data.get('target_language', 'sat')
    
    cards = generate_flashcards(pack_id, target_lang)
    return jsonify(cards)

# =========================================================================
# REAL-TIME SOCKET.IO EVENT HANDLERS
# =========================================================================
active_socket_sessions = {}

@socketio.on('connect')
def handle_connect():
    logger.info('Socket.IO client connected: %s', request.sid)

@socketio.on('disconnect')
def handle_disconnect():
    sid_info = active_socket_sessions.pop(request.sid, None)
    if sid_info:
        room_code = sid_info.get('room_code')
        user_name = sid_info.get('student_name')
        role = sid_info.get('role')
        logger.info('Socket.IO client disconnected: %s (%s "%s" in room %s)', request.sid, role, user_name, room_code)
        if role == 'student' and room_code and user_name:
            db.update_member_status(room_code, user_name, 'offline')
            emit('student_status_broadcast', {
                'student_name': user_name,
                'room_code': room_code,
                'status': 'offline',
                'preferred_language': sid_info.get('preferred_language', 'en')
            }, to=room_code)
    else:
        logger.info('Socket.IO client disconnected: %s', request.sid)

@socketio.on('join_room_event')
def handle_join_room_event(data):
    room_code = data.get('room_code')
    user_name = data.get('user_name')
    role = data.get('role', 'student')
    pref_lang = data.get('preferred_language', 'en')
    if room_code:
        socket_join_room(room_code)
        if user_name:
            active_socket_sessions[request.sid] = {
                'room_code': room_code,
                'student_name': user_name,
                'role': role,
                'preferred_language': pref_lang
            }
        logger.info('Socket.IO: %s "%s" joined room %s (lang: %s)', role, user_name, room_code, pref_lang)
        if role == 'student' and user_name:
            db.join_room(room_code, user_name, pref_lang, preserve_existing_language=True)
            member = db.get_room_member(room_code, user_name)
            actual_lang = member['preferred_language'] if member else pref_lang
            db.update_member_status(room_code, user_name, 'online')
            emit('student_joined_event', {
                'student_name': user_name,
                'room_code': room_code,
                'preferred_language': actual_lang,
                'status': 'online'
            }, to=room_code)
            emit('student_status_broadcast', {
                'student_name': user_name,
                'room_code': room_code,
                'status': 'online',
                'preferred_language': actual_lang
            }, to=room_code)

@socketio.on('teacher_speech_event')
def handle_teacher_speech_event(data):
    start_t = time.perf_counter()
    room_code = data.get('room_code')
    message = data.get('message', '').strip()
    teacher_name = data.get('teacher_name', 'Teacher')
    
    room = db.get_room(room_code) if room_code else None
    src_lang = data.get('source_language') or (room.get('teacher_language') if room else 'en')

    if room_code and message:
        # Create Question Entry in DB & get question_id
        q_data = db.add_question(room_code, teacher_name, message)
        
        # Determine fallback translation for global broadcast
        default_target = data.get('target_language', 'sat')
        tr_res = translate(message, src_lang, default_target)
        translated_text = tr_res.get('translated_text', message)
        measured_latency = round((time.perf_counter() - start_t) * 1000.0 + tr_res.get('latency_ms', 0.0), 1)
        
        logger.info('Teacher speech broadcast: room=%s teacher=%s src_lang=%s (lat=%.1fms)', room_code, teacher_name, src_lang, measured_latency)

        broadcast_payload = {
            'message_id': q_data['question_id'],
            'question_id': q_data['question_id'],
            'room_id': room_code,
            'room_code': room_code,
            'original_text': message,
            'question_text': message,
            'source_language': src_lang,
            'target_language': default_target,
            'translated_text': translated_text,
            'latency_ms': measured_latency,
            'backend_used': tr_res.get('backend_used', 'offline_canonical_dictionary'),
            'teacher_name': teacher_name,
            'timestamp': q_data['timestamp'],
            'created_at': q_data['created_at']
        }
        emit('teacher_question_broadcast', broadcast_payload, to=room_code)

@socketio.on('student_answer_event')
def handle_student_answer_event(data):
    start_t = time.perf_counter()
    question_id = data.get('question_id')
    room_code = data.get('room_code') or data.get('room_id')
    student_name = data.get('student_name')
    response_mode = data.get('response_mode', 'speech')  # 'speech', 'sign', 'text'
    original_pred = data.get('original_prediction') or data.get('answer', '')
    translated_text = data.get('translated_text', '')
    student_lang = data.get('target_language') or data.get('source_language') or 'en'
    confidence = data.get('confidence', 1.0)
    status = data.get('status', 'ANSWERED')

    room = db.get_room(room_code) if room_code else None
    teacher_lang = room.get('teacher_language', 'en') if room else 'en'

    # Translate student answer into Teacher Language for Teacher Dashboard
    if original_pred and not translated_text:
        src_for_trans = 'en' if response_mode == 'sign' else student_lang
        tr_res = translate(original_pred, src_for_trans, teacher_lang)
        translated_text = tr_res.get('translated_text', original_pred)
        measured_latency = round((time.perf_counter() - start_t) * 1000.0 + tr_res.get('latency_ms', 0.0), 1)
    else:
        measured_latency = round((time.perf_counter() - start_t) * 1000.0, 1)

    if question_id and room_code and student_name and original_pred:
        resp_data = db.submit_or_update_student_response(
            question_id=question_id,
            room_code=room_code,
            student_name=student_name,
            answer=original_pred,
            confidence=confidence,
            status=status,
            target_language=teacher_lang,
            translated_text=translated_text,
            original_prediction=original_pred
        )
        logger.info('Student answer received (%s): room=%s student=%s (lat=%.1fms)', response_mode, room_code, student_name, measured_latency)

        broadcast_payload = {
            'question_id': question_id,
            'room_id': room_code,
            'room_code': room_code,
            'student_name': student_name,
            'response_mode': response_mode,
            'original_prediction': original_pred,
            'predicted_answer': original_pred,
            'translated_text': translated_text,
            'teacher_language': teacher_lang,
            'target_language': teacher_lang,
            'student_language': student_lang,
            'confidence': float(confidence),
            'latency_ms': measured_latency,
            'status': status,
            'is_update': resp_data.get('is_update', False),
            'timestamp': resp_data.get('timestamp')
        }
        emit('student_answer_broadcast', broadcast_payload, to=room_code)

@socketio.on('set_language_event')
def handle_set_language_event(data):
    room_code = str(data.get('room_code', '')).strip().upper()
    student_name = str(data.get('student_name', '')).strip()
    raw_lang = data.get('target_language', 'en')
    target_lang = normalize_lang(raw_lang, default='en')
    if not is_supported_language(target_lang):
        target_lang = 'en'
    if room_code and student_name:
        db.update_member_language(room_code, student_name, target_lang)
        if request.sid in active_socket_sessions:
            active_socket_sessions[request.sid]['preferred_language'] = target_lang
        emit('student_status_broadcast', {
            'student_name': student_name,
            'room_code': room_code,
            'status': 'online',
            'preferred_language': target_lang
        }, to=room_code)
        logger.info('Language updated for %s in room %s: %s', student_name, room_code, target_lang)

@socketio.on('set_teacher_language_event')
def handle_set_teacher_language_event(data):
    room_code = data.get('room_code')
    teacher_lang = data.get('teacher_language', 'en')
    if room_code:
        db.update_teacher_language(room_code, teacher_lang)
        logger.info('Teacher language updated for room %s: %s', room_code, teacher_lang)
        emit('teacher_language_updated_broadcast', {
            'room_code': room_code,
            'teacher_language': teacher_lang
        }, to=room_code)

@socketio.on('student_status_event')
def handle_student_status_event(data):
    room_code = data.get('room_code')
    if room_code:
        emit('student_status_broadcast', data, to=room_code)

# ---------------------------------------------------------------------------
# RAISE HAND SOCKET & REST HANDLERS
# ---------------------------------------------------------------------------
@socketio.on('raise_hand_event')
def handle_raise_hand_event(data):
    room_code = data.get('room_code')
    student_name = data.get('student_name', 'Student')
    if room_code and student_name:
        hand_data = db.raise_hand(room_code, student_name)
        notif = db.create_notification(room_code, 'teacher', 'raise_hand', f'✋ {student_name} raised their hand', student_name)
        logger.info('Raise hand event: room=%s student=%s', room_code, student_name)
        emit('raise_hand_broadcast', hand_data, to=room_code)
        emit('notification_broadcast', notif, to=room_code)

@socketio.on('raise_hand_action_event')
def handle_raise_hand_action_event(data):
    hand_id = data.get('hand_id')
    status = data.get('status', 'acknowledged') # 'acknowledged', 'dismissed', 'answered'
    room_code = data.get('room_code')
    if hand_id and room_code:
        db.update_raise_hand_status(hand_id, status)
        logger.info('Raise hand action: hand_id=%s status=%s', hand_id, status)
        emit('raise_hand_action_broadcast', {'hand_id': hand_id, 'status': status, 'room_code': room_code}, to=room_code)

@app.route('/api/raise_hands/<room_code>')
def get_active_raise_hands_endpoint(room_code):
    hands = db.get_active_raise_hands(room_code)
    return jsonify({'raise_hands': hands})

# ---------------------------------------------------------------------------
# ANNOUNCEMENTS SOCKET & REST HANDLERS
# ---------------------------------------------------------------------------
@socketio.on('teacher_announcement_event')
def handle_teacher_announcement_event(data):
    room_code = data.get('room_code')
    teacher_name = data.get('teacher_name', 'Teacher')
    title = data.get('title', '').strip()
    content = data.get('content', '').strip()
    priority = data.get('priority', 'normal')
    is_pinned = data.get('is_pinned', 0)

    if room_code and title and content:
        ann = db.create_announcement(room_code, teacher_name, title, content, priority, is_pinned)
        notif = db.create_notification(room_code, 'student', 'announcement', f'📢 Announcement: {title}')
        logger.info('Announcement created: room=%s title=%s priority=%s', room_code, title, priority)
        emit('announcement_broadcast', ann, to=room_code)
        emit('notification_broadcast', notif, to=room_code)

@socketio.on('pin_announcement_event')
def handle_pin_announcement_event(data):
    ann_id = data.get('ann_id')
    room_code = data.get('room_code')
    if ann_id and room_code:
        db.toggle_pin_announcement(ann_id)
        emit('pin_announcement_broadcast', {'ann_id': ann_id, 'room_code': room_code}, to=room_code)

@app.route('/api/announcements/<room_code>')
def get_announcements_endpoint(room_code):
    announcements = db.get_announcements(room_code)
    return jsonify({'announcements': announcements})

# ---------------------------------------------------------------------------
# QUESTION CONTROL & RESPONSE REVIEW APIs
# ---------------------------------------------------------------------------
@socketio.on('question_control_event')
def handle_question_control_event(data):
    question_id = data.get('question_id')
    room_code = data.get('room_code')
    action = data.get('action') # 'close', 'reopen', 'repeat', 'timer'
    timer_seconds = data.get('timer_seconds', 0)

    if question_id and room_code and action:
        if action == 'close':
            db.update_question_status(question_id, 'closed')
        elif action == 'reopen':
            db.update_question_status(question_id, 'active')
        
        logger.info('Question control: qid=%s action=%s timer=%s', question_id, action, timer_seconds)
        emit('question_control_broadcast', {
            'question_id': question_id,
            'room_code': room_code,
            'action': action,
            'timer_seconds': timer_seconds
        }, to=room_code)

@app.route('/api/response/review', methods=['POST'])
def review_response_endpoint():
    data = request.json or {}
    resp_id = data.get('response_id')
    reviewed = data.get('reviewed', 1)
    if resp_id:
        db.mark_response_reviewed(resp_id, reviewed)
        return jsonify({'status': 'success'})
    return jsonify({'error': 'Invalid response_id'}), 400

# ---------------------------------------------------------------------------
# QUIZ & ASSESSMENT REST & SOCKET APIS
# ---------------------------------------------------------------------------
VALID_QUIZ_QUESTION_TYPES = {'mcq', 'text', 'sign'}
VALID_QUIZ_RESPONSE_MODES = {'mcq', 'text', 'sign', 'speech'}


def _normalize_quiz_answer(value):
    return re.sub(r'\s+', ' ', str(value or '').strip()).lower()


def _evaluate_quiz_question(question, response_text):
    points = max(1, int(question.get('points') or 1))
    correct_answer = _normalize_quiz_answer(question.get('correct_answer', ''))
    student_answer = _normalize_quiz_answer(response_text)
    if not correct_answer:
        return 0, 0
    is_correct = 1 if student_answer == correct_answer else 0
    score = points if is_correct else 0
    return is_correct, score


@app.route('/api/quiz/create', methods=['POST'])
def create_quiz_endpoint():
    data = request.get_json(silent=True) or {}
    room_code = str(data.get('room_code', '')).strip().upper()
    teacher_name = str(data.get('teacher_name', 'Teacher')).strip() or 'Teacher'
    title = str(data.get('title', '')).strip()
    description = str(data.get('description', '')).strip()
    questions_input = data.get('questions', [])

    if not room_code or not title:
        return jsonify({'error': 'Missing room_code or quiz title', 'status': 'failed'}), 400

    room = db.get_room(room_code)
    if not room:
        return jsonify({'error': 'Classroom not found', 'status': 'failed'}), 404

    try:
        duration_minutes = int(data.get('duration_minutes', 10))
    except (TypeError, ValueError):
        return jsonify({'error': 'Duration must be a valid number of minutes', 'status': 'failed'}), 400

    if duration_minutes < 1 or duration_minutes > 300:
        return jsonify({'error': 'Duration must be between 1 and 300 minutes', 'status': 'failed'}), 400

    if not isinstance(questions_input, list) or len(questions_input) == 0:
        return jsonify({'error': 'Quiz must contain at least one question', 'status': 'failed'}), 400

    validated_questions = []
    for idx, q in enumerate(questions_input, start=1):
        if not isinstance(q, dict):
            return jsonify({'error': f'Invalid format for question #{idx}', 'status': 'failed'}), 400

        q_text = str(q.get('question_text', '')).strip()
        if not q_text:
            return jsonify({'error': f'Question #{idx} text cannot be empty', 'status': 'failed'}), 400

        q_type = str(q.get('question_type', 'mcq')).strip().lower()
        if q_type not in VALID_QUIZ_QUESTION_TYPES:
            return jsonify({'error': f'Question #{idx} has unsupported type "{q_type}"', 'status': 'failed'}), 400

        try:
            pts = int(q.get('points', 1))
        except (TypeError, ValueError):
            return jsonify({'error': f'Question #{idx} points must be a valid integer', 'status': 'failed'}), 400
        if pts < 1 or pts > 100:
            return jsonify({'error': f'Question #{idx} points must be between 1 and 100', 'status': 'failed'}), 400

        raw_opts = q.get('options', [])
        if isinstance(raw_opts, str):
            raw_opts = [o.strip() for o in raw_opts.split(',') if o.strip()]
        elif isinstance(raw_opts, list):
            raw_opts = [str(o).strip() for o in raw_opts if str(o).strip()]
        else:
            raw_opts = []

        ans = str(q.get('correct_answer', '')).strip()
        if q_type == 'mcq':
            # Deduplicate preserving order
            dedup_opts = list(dict.fromkeys(raw_opts))
            if len(dedup_opts) < 2:
                return jsonify({'error': f'MCQ Question #{idx} must have at least 2 options', 'status': 'failed'}), 400
            if not ans:
                return jsonify({'error': f'MCQ Question #{idx} requires a correct answer', 'status': 'failed'}), 400
            matching_opt = next((opt for opt in dedup_opts if _normalize_quiz_answer(opt) == _normalize_quiz_answer(ans)), None)
            if not matching_opt:
                return jsonify({'error': f'MCQ Question #{idx} correct answer must match one of its options', 'status': 'failed'}), 400
            raw_opts = dedup_opts
            ans = matching_opt
        else:
            raw_opts = []

        validated_questions.append({
            'question_text': q_text,
            'question_type': q_type,
            'options_json': json.dumps(raw_opts),
            'correct_answer': ans,
            'points': pts
        })

    try:
        quiz = db.create_quiz(room_code, teacher_name, title, description, duration_minutes)
        for vq in validated_questions:
            db.add_quiz_question(
                quiz['quiz_id'],
                vq['question_text'],
                vq['question_type'],
                vq['options_json'],
                vq['correct_answer'],
                vq['points']
            )
        quiz['question_count'] = len(validated_questions)
        quiz['total_marks'] = sum(vq['points'] for vq in validated_questions)

        notif = db.create_notification(room_code, 'student', 'quiz', f'📝 New Quiz Available: {title}')
        socketio.emit('quiz_created_broadcast', quiz, to=room_code)
        socketio.emit('notification_broadcast', notif, to=room_code)
        return jsonify({'status': 'success', 'quiz': quiz})
    except Exception as exc:
        logger.error('Error creating quiz in room %s: %s', room_code, exc, exc_info=True)
        return jsonify({'error': 'Database error while creating quiz', 'status': 'failed'}), 500


@app.route('/api/quizzes/<room_code>')
def get_quizzes_endpoint(room_code):
    room_code = str(room_code or '').strip().upper()
    room = db.get_room(room_code)
    if not room:
        return jsonify({'error': 'Classroom not found', 'quizzes': []}), 404
    student_name = request.args.get('student_name', '').strip() or None
    try:
        quizzes = db.get_quizzes_by_room(room_code, student_name=student_name)
        return jsonify({'quizzes': quizzes})
    except Exception as exc:
        logger.error('Error fetching quizzes for room %s: %s', room_code, exc, exc_info=True)
        return jsonify({'error': 'Database error while loading quizzes', 'quizzes': []}), 500


@app.route('/api/quiz/<quiz_id>')
def get_quiz_detail_endpoint(quiz_id):
    try:
        quiz = db.get_quiz_with_questions(quiz_id, include_answers=False)
        if not quiz:
            return jsonify({'error': 'Quiz not found', 'status': 'failed'}), 404

        req_room = request.args.get('room_code', '').strip().upper()
        if req_room and quiz['room_code'] != req_room:
            return jsonify({'error': 'Quiz does not belong to this classroom', 'status': 'failed'}), 403

        student_name = request.args.get('student_name', '').strip()
        if student_name:
            submission = db.get_student_quiz_submission(quiz_id, student_name)
            quiz['student_submission'] = submission or {'submitted': False}

        return jsonify(quiz)
    except Exception as exc:
        logger.error('Error fetching quiz %s: %s', quiz_id, exc, exc_info=True)
        return jsonify({'error': 'Database error while loading quiz', 'status': 'failed'}), 500


@app.route('/api/quiz/submit', methods=['POST'])
def submit_quiz_endpoint():
    data = request.get_json(silent=True) or {}
    quiz_id = str(data.get('quiz_id', '')).strip()
    room_code = str(data.get('room_code', '')).strip().upper()
    student_name = str(data.get('student_name', '')).strip()

    if not quiz_id or not room_code or not student_name:
        return jsonify({'error': 'Missing quiz_id, room_code, or student_name', 'status': 'failed'}), 400

    try:
        room = db.get_room(room_code)
        if not room:
            return jsonify({'error': 'Classroom not found', 'status': 'failed'}), 404

        if not db.is_room_member(room_code, student_name):
            return jsonify({'error': 'Student is not enrolled in this classroom', 'status': 'failed'}), 403

        quiz = db.get_quiz_with_questions(quiz_id, include_answers=True)
        if not quiz:
            return jsonify({'error': 'Quiz not found', 'status': 'failed'}), 404

        if quiz['room_code'] != room_code:
            return jsonify({'error': 'Quiz does not belong to this classroom', 'status': 'failed'}), 403

        if quiz.get('status') != 'active':
            return jsonify({'error': 'This quiz is no longer active', 'status': 'failed'}), 400

        questions = quiz.get('questions', [])
        if not questions:
            return jsonify({'error': 'Quiz has no questions to answer', 'status': 'failed'}), 400

        question_map = {int(q['id']): q for q in questions}
        max_score = sum(max(1, int(q.get('points') or 1)) for q in questions)

        # Support batch submission (preferred for full quiz submit) and single-question submission
        answers_payload = data.get('answers')
        if isinstance(answers_payload, list):
            if len(answers_payload) == 0:
                return jsonify({'error': 'No answers provided', 'status': 'failed'}), 400

            seen_qids = set()
            evaluated_answers = []
            for entry in answers_payload:
                if not isinstance(entry, dict):
                    return jsonify({'error': 'Invalid answer entry format', 'status': 'failed'}), 400
                try:
                    qid = int(entry.get('question_id'))
                except (TypeError, ValueError):
                    return jsonify({'error': 'Invalid question_id in answers', 'status': 'failed'}), 400

                if qid not in question_map:
                    return jsonify({'error': f'Question {qid} does not belong to this quiz', 'status': 'failed'}), 400
                if qid in seen_qids:
                    return jsonify({'error': f'Duplicate answer for question {qid}', 'status': 'failed'}), 400
                seen_qids.add(qid)

                resp_text = str(entry.get('response', '')).strip()
                if not resp_text:
                    return jsonify({'error': f'Answer for question {qid} cannot be empty', 'status': 'failed'}), 400

                resp_mode = str(entry.get('response_mode', question_map[qid].get('question_type', 'text'))).strip().lower()
                if resp_mode not in VALID_QUIZ_RESPONSE_MODES:
                    resp_mode = 'text'

                try:
                    conf = max(0.0, min(1.0, float(entry.get('confidence', 1.0))))
                except (TypeError, ValueError):
                    conf = 1.0

                q_obj = question_map[qid]
                is_correct, score = _evaluate_quiz_question(q_obj, resp_text)
                evaluated_answers.append({
                    'question_id': qid,
                    'response': resp_text,
                    'response_mode': resp_mode,
                    'confidence': conf,
                    'is_correct': is_correct,
                    'score': score,
                    'max_points': max(1, int(q_obj.get('points') or 1))
                })

            missing_qids = [qid for qid in question_map if qid not in seen_qids]
            if missing_qids:
                return jsonify({
                    'error': 'Please answer all required questions before submitting.',
                    'missing_question_ids': missing_qids,
                    'status': 'failed'
                }), 400

            try:
                batch_res = db.submit_quiz_responses_batch(quiz_id, room_code, student_name, evaluated_answers)
            except ValueError:
                return jsonify({'error': 'You have already submitted this quiz.', 'status': 'duplicate'}), 409

            total_score = sum(item['score'] for item in evaluated_answers)
            total_answered = len(evaluated_answers)
            notif = db.create_notification(
                room_code,
                'teacher',
                'quiz_submission',
                f'📝 {student_name} submitted quiz "{quiz["title"]}" ({total_score}/{max_score})',
                student_name=student_name
            )
            socketio.emit('quiz_submitted_broadcast', {
                'quiz_id': quiz_id,
                'room_code': room_code,
                'student_name': student_name,
                'total_score': total_score,
                'max_score': max_score,
                'total_answered': total_answered,
                'total_questions': len(questions),
                'submitted_at': batch_res['submitted_at']
            }, to=room_code)
            socketio.emit('notification_broadcast', notif, to=room_code)

            return jsonify({
                'status': 'success',
                'submission_status': 'Submitted',
                'quiz_id': quiz_id,
                'room_code': room_code,
                'student_name': student_name,
                'total_score': total_score,
                'max_score': max_score,
                'total_answered': total_answered,
                'total_questions': len(questions),
                'percentage': round((total_score / max_score) * 100.0, 1) if max_score > 0 else 0.0,
                'submitted_at': batch_res['submitted_at'],
                'results': [{
                    'question_id': item['question_id'],
                    'response': item['response'],
                    'response_mode': item['response_mode'],
                    'is_correct': item['is_correct'],
                    'score': item['score'],
                    'max_points': item['max_points']
                } for item in evaluated_answers]
            })

        # Single-question submission fallback
        try:
            question_id = int(data.get('question_id'))
        except (TypeError, ValueError):
            return jsonify({'error': 'Missing or invalid question_id', 'status': 'failed'}), 400

        if question_id not in question_map:
            return jsonify({'error': 'Question not found in this quiz', 'status': 'failed'}), 404

        response_text = str(data.get('response', '')).strip()
        if not response_text:
            return jsonify({'error': 'Response cannot be empty', 'status': 'failed'}), 400

        response_mode = str(data.get('response_mode', 'text')).strip().lower()
        if response_mode not in VALID_QUIZ_RESPONSE_MODES:
            response_mode = 'text'

        try:
            confidence = max(0.0, min(1.0, float(data.get('confidence', 1.0))))
        except (TypeError, ValueError):
            confidence = 1.0

        q_obj = question_map[question_id]
        is_correct, score = _evaluate_quiz_question(q_obj, response_text)
        max_points = max(1, int(q_obj.get('points') or 1))

        try:
            resp_id = db.submit_quiz_response(
                quiz_id, question_id, room_code, student_name,
                response_text, response_mode, confidence, is_correct, score
            )
        except ValueError:
            return jsonify({'error': 'Duplicate submission for this question', 'status': 'duplicate'}), 409

        socketio.emit('quiz_submitted_broadcast', {
            'quiz_id': quiz_id,
            'room_code': room_code,
            'student_name': student_name
        }, to=room_code)

        return jsonify({
            'status': 'success',
            'submission_status': 'Submitted',
            'response_id': resp_id,
            'is_correct': is_correct,
            'score': score,
            'max_points': max_points
        })
    except Exception as exc:
        logger.error('Error submitting quiz %s: %s', quiz_id, exc, exc_info=True)
        return jsonify({'error': 'Database error while submitting quiz', 'status': 'failed'}), 500


@app.route('/api/quiz/results/<quiz_id>')
def get_quiz_results_endpoint(quiz_id):
    try:
        quiz = db.get_quiz_with_questions(quiz_id, include_answers=False)
        if not quiz:
            return jsonify({'error': 'Quiz not found', 'results': []}), 404
        results = db.get_quiz_results(quiz_id)
        return jsonify({
            'quiz': {
                'quiz_id': quiz['quiz_id'],
                'room_code': quiz['room_code'],
                'title': quiz['title'],
                'duration_minutes': quiz['duration_minutes'],
                'total_questions': quiz['question_count'],
                'total_marks': quiz['total_marks'],
                'status': quiz['status']
            },
            'results': results
        })
    except Exception as exc:
        logger.error('Error fetching quiz results for %s: %s', quiz_id, exc, exc_info=True)
        return jsonify({'error': 'Database error while loading quiz results', 'results': []}), 500

# ---------------------------------------------------------------------------
# CLASSROOM CONTENT & FULL DOCUMENT TRANSLATION REST APIS
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS = ALLOWED_DOCUMENT_EXTENSIONS


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _parse_target_languages(raw_value):
    if not raw_value:
        return []
    if isinstance(raw_value, list):
        items = raw_value
    else:
        txt = str(raw_value).strip()
        if txt.startswith('['):
            try:
                parsed = json.loads(txt)
                items = parsed if isinstance(parsed, list) else []
            except Exception:
                items = [x.strip() for x in txt.split(',') if x.strip()]
        else:
            items = [x.strip() for x in txt.split(',') if x.strip()]
    cleaned = []
    for item in items:
        norm = normalize_lang(str(item), default='')
        if norm and norm not in cleaned:
            cleaned.append(norm)
    return cleaned


def _authorize_room_content_access(room_code, student_name='', teacher_name=''):
    """Follows the existing classroom access model for protected document routes."""
    norm_room = str(room_code or '').strip().upper()
    if not norm_room:
        return False, None, (jsonify({'error': 'Missing room_code', 'status': 'failed'}), 400)
    room = db.get_room(norm_room)
    if not room:
        return False, None, (jsonify({'error': 'Classroom not found', 'status': 'failed'}), 404)

    t_name = str(teacher_name or '').strip()
    s_name = str(student_name or '').strip()
    if t_name and t_name.lower() == str(room.get('teacher_name', '')).strip().lower():
        return True, 'teacher', None
    if s_name and db.is_room_member(norm_room, s_name):
        return True, 'student', None
    return False, None, (jsonify({'error': 'Unauthorized classroom access for this document', 'status': 'failed'}), 403)


@app.route('/api/content/upload', methods=['POST'])
def upload_content_endpoint():
    if 'file' not in request.files:
        return jsonify({'error': 'No file payload provided', 'status': 'failed'}), 400

    file = request.files['file']
    room_code = request.form.get('room_code', '').strip().upper()
    teacher_name = request.form.get('teacher_name', 'Teacher').strip() or 'Teacher'
    subject = request.form.get('subject', 'General').strip() or 'General'
    module_name = request.form.get('module_name', 'Module 1').strip() or 'Module 1'
    lesson_title = request.form.get('lesson_title', 'Lesson 1').strip() or 'Lesson 1'
    source_language_input = request.form.get('source_language', 'auto').strip()
    translation_mode = request.form.get('translation_mode', 'auto').strip().lower() or 'auto'
    explicit_targets = _parse_target_languages(request.form.get('target_languages', ''))
    async_run = request.form.get('async_translation', '1').strip() != '0'

    if not file or file.filename == '':
        return jsonify({'error': 'No file selected', 'status': 'failed'}), 400

    if not room_code:
        return jsonify({'error': 'Missing room_code', 'status': 'failed'}), 400

    room = db.get_room(room_code)
    if not room:
        return jsonify({'error': 'Classroom not found', 'status': 'failed'}), 404

    if not allowed_file(file.filename):
        return jsonify({'error': f'File type not allowed. Supported: {", ".join(sorted(ALLOWED_EXTENSIONS))}', 'status': 'failed'}), 400

    filename = secure_filename(file.filename)
    if not filename or '.' not in filename:
        return jsonify({'error': 'Invalid filename', 'status': 'failed'}), 400

    timestamp_prefix = int(time.time() * 1000)
    unique_filename = f"{timestamp_prefix}_{filename}"
    upload_dir = os.path.realpath(app.config['UPLOAD_FOLDER'])
    os.makedirs(upload_dir, exist_ok=True)
    save_path = os.path.realpath(os.path.join(upload_dir, unique_filename))
    if not save_path.startswith(upload_dir + os.sep):
        return jsonify({'error': 'Invalid upload destination path', 'status': 'failed'}), 400

    file.save(save_path)
    file_ext = filename.rsplit('.', 1)[1].lower()
    valid, val_msg = validate_uploaded_file_content(save_path, file_ext)
    if not valid:
        try:
            os.remove(save_path)
        except OSError:
            pass
        return jsonify({'error': val_msg, 'status': 'failed'}), 400

    file_size = os.path.getsize(save_path)
    web_file_path = f"/static/uploads/{unique_filename}"
    checksum = compute_file_sha256(save_path)

    svc = get_doc_translation_service()
    detected_src = svc.detect_source_language_quick(save_path, file_ext, hint=source_language_input)

    content_item = db.add_classroom_content(
        room_code=room_code,
        teacher_name=teacher_name,
        subject=subject,
        module_name=module_name,
        lesson_title=lesson_title,
        file_name=filename,
        file_path=web_file_path,
        file_type=file_ext,
        file_size=file_size,
        source_language=detected_src,
        source_checksum=checksum,
    )

    # Validate explicit target languages if provided
    invalid_targets = [t for t in explicit_targets if not is_document_translation_supported(t)]
    if translation_mode == 'selected' and invalid_targets:
        return jsonify({
            'error': f'Unsupported target language(s) for document translation: {", ".join(invalid_targets)}',
            'status': 'failed'
        }), 400

    jobs = []
    if translation_mode != 'none':
        if translation_mode == 'selected' and explicit_targets:
            jobs = svc.queue_translations_for_upload(
                content_item,
                target_languages=explicit_targets,
                auto_from_students=False,
                async_run=async_run,
            )
        else:
            jobs = svc.queue_translations_for_upload(
                content_item,
                target_languages=explicit_targets or None,
                auto_from_students=True,
                async_run=async_run,
            )

    serialized_jobs = [serialize_translation_for_api(j) for j in jobs]
    content_item['translations'] = serialized_jobs
    content_item['original_download_url'] = f"/api/documents/original/{content_item['id']}?room_code={room_code}"

    notif = db.create_notification(room_code, 'student', 'content', f'📁 New Content Uploaded: {lesson_title} ({filename})')
    socketio.emit('content_uploaded_broadcast', content_item, to=room_code)
    socketio.emit('notification_broadcast', notif, to=room_code)

    return jsonify({
        'status': 'success',
        'content': content_item,
        'translations': serialized_jobs,
    })


@app.route('/api/content/<room_code>')
def get_classroom_content_endpoint(room_code):
    norm_room = str(room_code or '').strip().upper()
    student_name = request.args.get('student_name', '').strip()
    pref_override = request.args.get('preferred_language', '').strip()
    auto_request = request.args.get('auto_request', '0').strip() == '1'

    student_pref_lang = None
    if pref_override:
        student_pref_lang = normalize_lang(pref_override, default='en')
    elif student_name:
        member = db.get_room_member(norm_room, student_name)
        if member:
            student_pref_lang = normalize_lang(member.get('preferred_language', 'en'), default='en')

    content_list = db.get_classroom_content(norm_room)
    all_translations = db.get_translations_for_room(norm_room)
    by_content = {}
    for tr in all_translations:
        by_content.setdefault(tr['content_id'], []).append(tr)

    svc = get_doc_translation_service()
    enriched = []
    for item in content_list:
        c_id = item['id']
        tr_list = by_content.get(c_id, [])
        tr_map = {t['target_language']: t for t in tr_list}
        serialized_list = [serialize_translation_for_api(t) for t in tr_list]

        entry = dict(item)
        entry['translations'] = serialized_list
        entry['original_download_url'] = f"/api/documents/original/{c_id}?room_code={norm_room}"

        if student_pref_lang:
            entry['student_preferred_language'] = student_pref_lang
            src_lang = normalize_lang(item.get('source_language', 'auto'), default='auto')
            if src_lang != 'auto' and src_lang == student_pref_lang:
                entry['preferred_translation'] = {
                    'status': 'source_language_match',
                    'target_language': student_pref_lang,
                    'source_language': src_lang,
                    'download_url': entry['original_download_url'],
                    'message': 'Original document is already in your preferred language.',
                }
            elif not is_document_translation_supported(student_pref_lang):
                entry['preferred_translation'] = {
                    'status': 'unsupported_language',
                    'target_language': student_pref_lang,
                    'error_message': f'Full document translation is not supported for {student_pref_lang} by the active translation provider.',
                }
            else:
                pref_job = tr_map.get(student_pref_lang)
                if pref_job is None and auto_request:
                    try:
                        pref_job = svc.request_translation(c_id, student_pref_lang, async_run=True)
                        if pref_job:
                            serialized_list.append(serialize_translation_for_api(pref_job))
                    except Exception as exc:
                        logger.warning('Auto-request translation failed for content %s -> %s: %s', c_id, student_pref_lang, exc)
                entry['preferred_translation'] = serialize_translation_for_api(pref_job) if pref_job else {
                    'status': 'not_requested',
                    'target_language': student_pref_lang,
                }
        enriched.append(entry)

    return jsonify({
        'content': enriched,
        'student_preferred_language': student_pref_lang,
    })


@app.route('/api/documents/languages', methods=['GET'])
def get_document_languages_endpoint():
    return jsonify({
        'status': 'success',
        'languages': get_document_supported_languages(),
        'all_languages': get_supported_languages(),
        'provider': get_doc_translation_service().translator.get_provider_summary(),
    })


@app.route('/api/documents/<int:content_id>/translate', methods=['POST'])
def request_document_translation_endpoint(content_id):
    data = request.get_json(silent=True) or {}
    room_code = str(data.get('room_code', '')).strip().upper()
    student_name = str(data.get('student_name', '')).strip()
    teacher_name = str(data.get('teacher_name', '')).strip()
    async_run = bool(data.get('async_translation', True))

    content = db.get_content_by_id(content_id)
    if not content:
        return jsonify({'error': 'Document not found', 'status': 'failed'}), 404
    if not room_code:
        room_code = content['room_code']
    if content['room_code'] != room_code:
        return jsonify({'error': 'Document does not belong to this classroom', 'status': 'failed'}), 403

    ok, _role, err_resp = _authorize_room_content_access(room_code, student_name=student_name, teacher_name=teacher_name)
    if not ok:
        return err_resp

    targets = _parse_target_languages(data.get('target_languages') or data.get('target_language'))
    if not targets:
        return jsonify({'error': 'Missing target_language or target_languages', 'status': 'failed'}), 400

    invalid = [t for t in targets if not is_document_translation_supported(t)]
    if invalid:
        return jsonify({'error': f'Unsupported target language(s): {", ".join(invalid)}', 'status': 'failed'}), 400

    svc = get_doc_translation_service()
    jobs = []
    for tgt in targets:
        src_lang = normalize_lang(content.get('source_language', 'auto'), default='auto')
        if src_lang != 'auto' and src_lang == tgt:
            jobs.append({
                'status': 'source_language_match',
                'content_id': content_id,
                'target_language': tgt,
                'download_url': f"/api/documents/original/{content_id}?room_code={room_code}",
            })
            continue
        job = svc.request_translation(content_id, tgt, async_run=async_run)
        if job:
            jobs.append(serialize_translation_for_api(job))

    return jsonify({'status': 'success', 'translations': jobs}), 202


@app.route('/api/documents/<int:content_id>/translations', methods=['GET'])
def list_document_translations_endpoint(content_id):
    content = db.get_content_by_id(content_id)
    if not content:
        return jsonify({'error': 'Document not found', 'translations': []}), 404
    room_code = request.args.get('room_code', '').strip().upper()
    if room_code and content['room_code'] != room_code:
        return jsonify({'error': 'Document does not belong to this classroom', 'translations': []}), 403
    translations = [serialize_translation_for_api(t) for t in db.get_translations_for_content(content_id)]
    return jsonify({'status': 'success', 'content_id': content_id, 'translations': translations})


@app.route('/api/documents/<int:content_id>/status/<target_language>', methods=['GET'])
def get_document_translation_status_endpoint(content_id, target_language):
    content = db.get_content_by_id(content_id)
    if not content:
        return jsonify({'error': 'Document not found', 'status': 'failed'}), 404
    room_code = request.args.get('room_code', '').strip().upper()
    if room_code and content['room_code'] != room_code:
        return jsonify({'error': 'Document does not belong to this classroom', 'status': 'failed'}), 403

    norm_lang = normalize_lang(target_language, default='')
    if not norm_lang or not is_supported_language(norm_lang):
        return jsonify({'error': 'Invalid target language', 'status': 'failed'}), 400

    job = db.get_translation(content_id, norm_lang)
    if not job:
        return jsonify({'status': 'not_found', 'content_id': content_id, 'target_language': norm_lang}), 404
    return jsonify({'status': 'success', 'translation': serialize_translation_for_api(job)})


@app.route('/api/documents/<int:content_id>/retry/<target_language>', methods=['POST'])
def retry_document_translation_endpoint(content_id, target_language):
    data = request.get_json(silent=True) or {}
    room_code = str(data.get('room_code') or request.args.get('room_code', '')).strip().upper()
    student_name = str(data.get('student_name') or request.args.get('student_name', '')).strip()
    teacher_name = str(data.get('teacher_name') or request.args.get('teacher_name', '')).strip()
    async_run = bool(data.get('async_translation', True))

    content = db.get_content_by_id(content_id)
    if not content:
        return jsonify({'error': 'Document not found', 'status': 'failed'}), 404
    if not room_code:
        room_code = content['room_code']
    if content['room_code'] != room_code:
        return jsonify({'error': 'Document does not belong to this classroom', 'status': 'failed'}), 403

    ok, _role, err_resp = _authorize_room_content_access(room_code, student_name=student_name, teacher_name=teacher_name)
    if not ok:
        return err_resp

    norm_lang = normalize_lang(target_language, default='')
    if not is_document_translation_supported(norm_lang):
        return jsonify({'error': 'Unsupported target language', 'status': 'failed'}), 400

    job = get_doc_translation_service().retry_translation(content_id, norm_lang, async_run=async_run)
    return jsonify({'status': 'success', 'translation': serialize_translation_for_api(job)}), 202


@app.route('/api/documents/download/<int:content_id>/<target_language>', methods=['GET'])
def download_translated_document_endpoint(content_id, target_language):
    room_code = request.args.get('room_code', '').strip().upper()
    student_name = request.args.get('student_name', '').strip()
    teacher_name = request.args.get('teacher_name', '').strip()
    inline = request.args.get('inline', '0').strip() == '1'

    content = db.get_content_by_id(content_id)
    if not content:
        return jsonify({'error': 'Document not found', 'status': 'failed'}), 404
    if content['room_code'] != room_code:
        return jsonify({'error': 'Document does not belong to this classroom', 'status': 'failed'}), 403

    ok, _role, err_resp = _authorize_room_content_access(room_code, student_name=student_name, teacher_name=teacher_name)
    if not ok:
        return err_resp

    norm_lang = normalize_lang(target_language, default='')
    if not norm_lang or not is_supported_language(norm_lang):
        return jsonify({'error': 'Invalid target language', 'status': 'failed'}), 400

    job = db.get_translation(content_id, norm_lang)
    if not job:
        return jsonify({'error': 'Translation not found for this language', 'status': 'failed'}), 404
    if job['status'] != 'completed':
        return jsonify({'error': f'Translation is currently {job["status"]}', 'status': job['status']}), 409

    abs_path = resolve_translated_file_path(job.get('translated_file_path', ''))
    if not abs_path or not os.path.isfile(abs_path) or os.path.getsize(abs_path) == 0:
        return jsonify({'error': 'Translated file missing on storage', 'status': 'failed'}), 404

    download_name = job.get('translated_file_name') or os.path.basename(abs_path)
    return send_file(abs_path, as_attachment=not inline, download_name=download_name)


@app.route('/api/documents/preview/<int:content_id>/<target_language>', methods=['GET'])
def preview_translated_document_endpoint(content_id, target_language):
    room_code = request.args.get('room_code', '').strip().upper()
    student_name = request.args.get('student_name', '').strip()
    teacher_name = request.args.get('teacher_name', '').strip()

    content = db.get_content_by_id(content_id)
    if not content:
        return jsonify({'error': 'Document not found', 'status': 'failed'}), 404
    if content['room_code'] != room_code:
        return jsonify({'error': 'Document does not belong to this classroom', 'status': 'failed'}), 403

    ok, _role, err_resp = _authorize_room_content_access(room_code, student_name=student_name, teacher_name=teacher_name)
    if not ok:
        return err_resp

    norm_lang = normalize_lang(target_language, default='')
    job = db.get_translation(content_id, norm_lang)
    if not job or job['status'] != 'completed':
        return jsonify({'error': 'Completed translation not available for preview', 'status': 'failed'}), 404

    abs_path = resolve_translated_file_path(job.get('translated_file_path', ''))
    if not abs_path or not os.path.isfile(abs_path):
        return jsonify({'error': 'Translated file missing on storage', 'status': 'failed'}), 404

    preview_text = extract_preview_text(abs_path, job.get('file_type', ''))
    serialized = serialize_translation_for_api(job)
    return jsonify({
        'status': 'success',
        'translation': serialized,
        'preview_text': preview_text,
        'inline_url': f"/api/documents/download/{content_id}/{norm_lang}?room_code={room_code}&inline=1"
        + (f"&teacher_name={teacher_name}" if teacher_name else f"&student_name={student_name}"),
    })


@app.route('/api/documents/original/<int:content_id>', methods=['GET'])
def download_original_document_endpoint(content_id):
    room_code = request.args.get('room_code', '').strip().upper()
    student_name = request.args.get('student_name', '').strip()
    teacher_name = request.args.get('teacher_name', '').strip()
    inline = request.args.get('inline', '0').strip() == '1'

    content = db.get_content_by_id(content_id)
    if not content:
        return jsonify({'error': 'Document not found', 'status': 'failed'}), 404
    if room_code and content['room_code'] != room_code:
        return jsonify({'error': 'Document does not belong to this classroom', 'status': 'failed'}), 403

    effective_room = room_code or content['room_code']
    if student_name or teacher_name:
        ok, _role, err_resp = _authorize_room_content_access(effective_room, student_name=student_name, teacher_name=teacher_name)
        if not ok:
            return err_resp

    src_path = get_doc_translation_service().resolve_source_file_path(content)
    if not src_path or not os.path.isfile(src_path):
        return jsonify({'error': 'Original file missing on storage', 'status': 'failed'}), 404

    return send_file(src_path, as_attachment=not inline, download_name=content['file_name'])

# ---------------------------------------------------------------------------
# CLASSROOM ANALYTICS & STUDENT PERFORMANCE REST APIS
# ---------------------------------------------------------------------------
@app.route('/api/analytics/<room_code>')
def get_classroom_analytics_endpoint(room_code):
    analytics = db.get_room_analytics(room_code)
    return jsonify(analytics)

@app.route('/api/student_performance/<room_code>/<student_name>')
def get_student_performance_endpoint(room_code, student_name):
    perf = db.get_student_performance(room_code, student_name)
    return jsonify(perf)

@app.route('/analytics/<room_code>')
def analytics_page(room_code):
    room = db.get_room(room_code)
    if not room:
        return redirect(url_for('index_page'))
    analytics = db.get_room_analytics(room_code)
    return render_template('analytics.html', room=room, analytics=analytics)

# ---------------------------------------------------------------------------
# USER ROLES & ADMIN MANAGEMENT
# ---------------------------------------------------------------------------
@app.route('/admin')
def admin_dashboard_page():
    users = db.get_all_users()
    return render_template('admin.html', users=users)

@app.route('/api/admin/system_health')
def admin_system_health():
    try:
        eng = get_engine()
        model_ready = eng is not None
    except Exception:
        model_ready = False

    return jsonify({
        'status': 'healthy' if model_ready else 'degraded',
        'model_loaded': 'best_model_252.pth' if model_ready else None,
        'torch_device': str(DEVICE),
        'db_path': db.db_path,
        'uptime_status': 'online'
    })

@app.route('/api/admin/create_user', methods=['POST'])
def admin_create_user():
    data = request.json or {}
    username = data.get('username', '').strip()
    password = data.get('password', '').strip()
    role = data.get('role', 'student').strip()
    full_name = data.get('full_name', '').strip()
    email = data.get('email', '').strip()

    if not username or not password:
        return jsonify({'error': 'Username and password required', 'status': 'failed'}), 400

    # In production use bcrypt/scrypt; simple string hash for baseline extension
    pass_hash = base64.b64encode(password.encode()).decode()
    user = db.create_user(username, pass_hash, role, full_name, email)
    if not user:
        return jsonify({'error': 'Username already exists', 'status': 'failed'}), 400

    return jsonify({'status': 'success', 'user': user})

@app.route('/api/resolve_request', methods=['POST'])
def resolve_request_endpoint():
    data = request.json or {}
    req_id = data.get('request_id')
    if req_id:
        db.resolve_student_request(req_id)
        return jsonify({'status': 'success'})
    return jsonify({'error': 'Invalid request_id'}), 400


# =========================================================================
# REAL-TIME SIGN RECOGNITION API
# =========================================================================

@app.route('/predict_sequence', methods=['POST'])
def predict_sequence_endpoint():
    """
    POST /predict_sequence — Accepts a pre-extracted 30-frame × 126-feature landmark
    sequence from the browser (MediaPipe already ran client-side), runs BiLSTM+GRU
    inference, and returns prediction results.

    Expected JSON body:
        { "sequence": [[f0, f1, ..., f125], ..., [f0, ..., f125]] }   # shape (30, 126)

    Error handling:
      400 — Missing/invalid sequence payload
      500 — Inference engine failure (safe message only, no traceback exposed)
    """
    logger.info('predict_sequence request from %s', request.remote_addr)

    # --- Input validation ---
    data = request.json or {}
    sequence = data.get('sequence', None)

    if sequence is None:
        logger.warning('predict_sequence: missing "sequence" field')
        return jsonify({
            'status': 'failed',
            'error': 'Missing "sequence" field. Expected {"sequence": [[...126 values...] x 30]}'
        }), 400

    if not isinstance(sequence, list):
        logger.warning('predict_sequence: sequence is not a list, got %s', type(sequence).__name__)
        return jsonify({'status': 'failed', 'error': 'Invalid sequence payload: must be a JSON array'}), 400

    if len(sequence) != 30:
        logger.warning('predict_sequence: expected 30 frames, got %d', len(sequence))
        return jsonify({
            'status': 'failed',
            'error': f'Invalid sequence length: expected 30 frames, got {len(sequence)}'
        }), 400

    try:
        arr = np.array(sequence, dtype=np.float32)
        if arr.shape != (30, 126):
            raise ValueError(f'Shape mismatch: expected (30, 126), got {arr.shape}')
        if not np.isfinite(arr).all():
            raise ValueError('sequence contains non-finite landmark values')
        if float(np.max(np.abs(arr))) <= 0.001:
            raise ValueError('sequence contains no visible hand landmarks')
    except Exception as shape_err:
        logger.warning('predict_sequence: shape validation failed: %s', shape_err)
        return jsonify({'status': 'failed', 'error': f'Invalid sequence shape: {shape_err}'}), 400

    # --- Inference ---
    try:
        eng = get_engine()
        result = eng.predict_sequence(arr)
    except FileNotFoundError:
        logger.error('Inference engine unavailable: model file not found')
        return jsonify({'error': 'Inference service unavailable', 'status': 'failed'}), 500
    except Exception as inf_err:
        logger.error('predict_sequence inference error: %s', inf_err, exc_info=True)
        return jsonify({'error': 'Inference failed. Please try again.', 'status': 'failed'}), 500

    logger.info(
        'predict_sequence result: text=%r conf=%.1f stable=%s uncertain=%s',
        result.get('predicted_text', ''),
        result.get('confidence', 0.0),
        result.get('stable'),
        result.get('uncertain')
    )

    return jsonify({
        'status': 'success',
        'predicted_text': result.get('predicted_text', ''),
        'confidence': result.get('confidence', 0.0),
        'top_predictions': result.get('top_predictions', []),
        'stable': result.get('stable', False),
        'uncertain': result.get('uncertain', True),
        'people_count': 0,
        'signer_status': 'Frontend MediaPipe',
        'buffer_size': 30,
        'sequence_ready': True,
        'backend_received_shape': '(1, 30, 252)',
        'model_loaded': 'best_model_252.pth',
        'fps': 0.0
    })


@app.route('/predict', methods=['POST'])
def predict_endpoint():
    """
    POST /predict — Accepts a base64-encoded image, runs BiLSTM+GRU inference,
    returns prediction results.

    Error handling:
      400 — No image provided or image could not be decoded
      500 — Inference engine failure (safe message only, no traceback exposed)

    NOTE: The student dashboard uses /predict_sequence instead, which accepts
    pre-extracted MediaPipe landmark sequences directly from the browser.
    """
    logger.info('Prediction request received from %s', request.remote_addr)

    # --- Input validation ---
    data = request.json or {}
    image_data = data.get('image', None)
    if not image_data:
        logger.warning('Prediction request missing image field (keys present: %s)', list(data.keys()))
        return jsonify({'error': 'No image provided', 'status': 'failed',
                        'hint': 'Use /predict_sequence to send MediaPipe landmark sequences directly'}), 400

    # --- Decode base64 image ---
    try:
        if isinstance(image_data, str) and ',' in image_data:
            image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError('cv2.imdecode returned None')
    except Exception as decode_err:
        logger.warning('Image decode failed: %s', decode_err)
        return jsonify({'error': 'Invalid or corrupted image data', 'status': 'failed'}), 400

    # --- Inference ---
    try:
        eng = get_engine()
        result = eng.process_frame(frame)
    except FileNotFoundError:
        logger.error('Inference engine unavailable: model file not found')
        return jsonify({'error': 'Inference service unavailable', 'status': 'failed'}), 500
    except Exception as inf_err:
        logger.error('Inference error: %s', inf_err, exc_info=True)
        return jsonify({'error': 'Inference failed. Please try again.', 'status': 'failed'}), 500

    return jsonify({
        'status': 'success',
        'predicted_text': result.get('predicted_text', ''),
        'confidence': result.get('confidence', 0.0),
        'top_predictions': result.get('top_predictions', []),
        'stable': result.get('stable', False),
        'uncertain': result.get('uncertain', True),
        'people_count': result.get('people_count', 0),
        'signer_status': result.get('signer_status', 'No signer detected'),
        'buffer_size': result.get('buffer_size', 0),
        'sequence_ready': result.get('sequence_ready', False),
        'backend_received_shape': result.get('backend_received_shape', '(1, 0, 252)'),
        'model_loaded': result.get('model_loaded', 'best_model_252.pth'),
        'fps': result.get('fps', 0.0)
    })

# =========================================================================
# ISL LEARNING LAB ROUTES (Isolated Word-Level Engine & Lesson Progress)
# =========================================================================
ALLOWED_ISL_VIDEO_EXTENSIONS = {'mp4', 'webm', 'mov'}


def _verify_isl_video_file_exists(video_path: str) -> bool:
    if not video_path:
        return False
    fname = os.path.basename(video_path)
    if not fname:
        return False
    root = os.path.realpath(ISL_VIDEOS_DIR)
    cand = os.path.realpath(os.path.join(root, fname))
    return cand.startswith(root + os.sep) and os.path.isfile(cand) and os.path.getsize(cand) > 0


@app.route('/api/isl/model-status', methods=['GET'])
def api_isl_model_status():
    ensure_isl_lessons_seeded()
    eng = get_word_engine()
    lessons = db.get_isl_lessons(active_only=True)
    status_payload = eng.get_status()
    status_payload['categories'] = list(ISL_CATEGORIES)
    status_payload['total_lessons'] = len(lessons)
    status_payload['available_videos_count'] = sum(
        1 for item in lessons if _verify_isl_video_file_exists(item.get('video_path', ''))
    )
    return jsonify({'status': 'success', **status_payload}), 200


@app.route('/api/isl/lessons', methods=['GET'])
def api_isl_lessons():
    ensure_isl_lessons_seeded()
    category = (request.args.get('category') or '').strip()
    search = (request.args.get('search') or '').strip()
    room_code = (request.args.get('room_code') or '').strip()
    student_name = (request.args.get('student_name') or '').strip()
    target_lang = normalize_lang(request.args.get('language') or 'en')
    translate_list = str(request.args.get('translate_list', '')).strip().lower() in ('1', 'true', 'yes')

    lessons = db.get_isl_lessons(category=category or None, search=search or None, active_only=True)
    eng = get_word_engine()

    progress_by_lesson = {}
    if room_code and student_name and db.is_room_member(room_code, student_name):
        progress = db.get_student_isl_progress(room_code, student_name)
        progress_by_lesson = progress.get('by_lesson', {})

    enriched = []
    for item in lessons:
        vid_ok = _verify_isl_video_file_exists(item.get('video_path', ''))
        pinfo = progress_by_lesson.get(item['id'], {})
        localized_word = item['display_word']
        if translate_list and target_lang != 'en':
            try:
                localized_word = translate(item['display_word'], 'en', target_lang).get('translated_text', item['display_word'])
            except Exception:
                localized_word = item['display_word']

        enriched.append({
            **item,
            'video_available': vid_ok,
            'recognition_supported': eng.is_word_supported(item['canonical_label']),
            'grading_available': eng.grading_enabled and eng.is_word_supported(item['canonical_label']),
            'mastery_status': pinfo.get('mastery_status', 'Not started'),
            'attempt_count': pinfo.get('attempt_count', 0),
            'best_confidence': pinfo.get('best_confidence', 0.0),
            'localized_word': localized_word,
        })

    return jsonify({
        'status': 'success',
        'categories': list(ISL_CATEGORIES),
        'count': len(enriched),
        'supported_vocabulary_count': len(eng.supported_vocabulary),
        'lessons': enriched,
    }), 200


@app.route('/api/isl/lessons/<int:lesson_id>', methods=['GET'])
def api_isl_lesson_detail(lesson_id):
    ensure_isl_lessons_seeded()
    lesson = db.get_isl_lesson_by_id(lesson_id)
    if not lesson:
        return jsonify({'error': 'ISL lesson not found', 'status': 'failed'}), 404

    target_lang = normalize_lang(request.args.get('language') or 'en')
    room_code = (request.args.get('room_code') or '').strip()
    student_name = (request.args.get('student_name') or '').strip()

    all_lessons = db.get_isl_lessons(active_only=True)
    ordered_ids = [item['id'] for item in all_lessons]
    prev_id = None
    next_id = None
    if lesson_id in ordered_ids:
        pos = ordered_ids.index(lesson_id)
        if pos > 0:
            prev_id = ordered_ids[pos - 1]
        if pos + 1 < len(ordered_ids):
            next_id = ordered_ids[pos + 1]

    eng = get_word_engine()
    supported = eng.is_word_supported(lesson['canonical_label'])
    vid_ok = _verify_isl_video_file_exists(lesson.get('video_path', ''))

    localized_word = lesson['display_word']
    localized_meaning = lesson['meaning']
    if target_lang != 'en':
        try:
            localized_word = translate(lesson['display_word'], 'en', target_lang).get('translated_text', lesson['display_word'])
            localized_meaning = translate(lesson['meaning'], 'en', target_lang).get('translated_text', lesson['meaning'])
        except Exception:
            pass

    mastery_info = None
    if room_code and student_name and db.is_room_member(room_code, student_name):
        prog = db.get_student_isl_progress(room_code, student_name)
        mastery_info = prog.get('by_lesson', {}).get(lesson_id)

    ref_files = get_lesson_reference_images(lesson['canonical_label'], limit=4)
    reference_images = [
        f"/api/isl/lessons/{lesson_id}/reference/{url_quote(fname)}"
        for fname in ref_files
    ]

    return jsonify({
        'status': 'success',
        'lesson': {
            **lesson,
            'video_available': vid_ok,
            'video_placeholder_message': None if vid_ok else 'Demonstration video will be available soon.',
            'reference_images': reference_images,
            'reference_images_count': len(reference_images),
            'recognition_supported': supported,
            'grading_available': eng.grading_enabled and supported,
            'localized_language': target_lang,
            'localized_word': localized_word,
            'localized_meaning': localized_meaning,
            'prev_lesson_id': prev_id,
            'next_lesson_id': next_id,
            'mastery': mastery_info,
        },
        'model_status': eng.get_status(),
    }), 200


@app.route('/api/isl/lessons/<int:lesson_id>/reference/<path:filename>', methods=['GET'])
def api_isl_lesson_reference_image(lesson_id, filename):
    ensure_isl_lessons_seeded()
    lesson = db.get_isl_lesson_by_id(lesson_id)
    if not lesson:
        return jsonify({'error': 'ISL lesson not found', 'status': 'failed'}), 404
    disk_path = resolve_reference_image_path(lesson['canonical_label'], filename)
    if not disk_path:
        return jsonify({'error': 'Reference frame not found', 'status': 'failed'}), 404
    return send_file(disk_path, conditional=True)


@app.route('/api/isl/lessons/<int:lesson_id>/video', methods=['POST'])
def api_isl_upload_lesson_video(lesson_id):
    ensure_isl_lessons_seeded()
    lesson = db.get_isl_lesson_by_id(lesson_id)
    if not lesson:
        return jsonify({'error': 'ISL lesson not found', 'status': 'failed'}), 404

    room_code = (request.form.get('room_code') or '').strip()
    teacher_name = (request.form.get('teacher_name') or '').strip()
    if not room_code or not teacher_name:
        return jsonify({'error': 'Teacher authentication (room_code and teacher_name) required', 'status': 'failed'}), 403

    room = db.get_room(room_code)
    if not room or room.get('teacher_name', '').strip().lower() != teacher_name.lower():
        return jsonify({'error': 'Only the classroom teacher may upload approved ISL demonstration videos', 'status': 'failed'}), 403

    if 'file' not in request.files:
        return jsonify({'error': 'No video file uploaded', 'status': 'failed'}), 400

    file = request.files['file']
    if not file or not file.filename:
        return jsonify({'error': 'Empty filename', 'status': 'failed'}), 400

    ext = os.path.splitext(file.filename)[1].lower().lstrip('.')
    if ext not in ALLOWED_ISL_VIDEO_EXTENSIONS:
        return jsonify({
            'error': f'Unsupported video format ".{ext}". Allowed: {", ".join(sorted(ALLOWED_ISL_VIDEO_EXTENSIONS))}',
            'status': 'failed',
        }), 400

    file.seek(0, os.SEEK_END)
    size = file.tell()
    file.seek(0)
    if size <= 0 or size > 16 * 1024 * 1024:
        return jsonify({'error': 'Video file must be non-empty and under 16 MB', 'status': 'failed'}), 400

    slug = lesson.get('word_slug') or canonical_to_slug(lesson['canonical_label'])
    safe_name = f"{slug}.{ext}"
    os.makedirs(ISL_VIDEOS_DIR, exist_ok=True)
    root_real = os.path.realpath(ISL_VIDEOS_DIR)
    dest_real = os.path.realpath(os.path.join(root_real, safe_name))
    if not dest_real.startswith(root_real + os.sep):
        return jsonify({'error': 'Invalid target video path', 'status': 'failed'}), 400

    file.save(dest_real)
    web_path = f"/static/isl_lessons/videos/{safe_name}"
    updated = db.update_isl_lesson_video(
        lesson_id=lesson_id,
        video_path=web_path,
        instructor_source=f"Instructor {room['teacher_name']}",
        review_status='approved',
    )
    try:
        save_videos_manifest(build_default_lessons_catalog())
    except Exception as exc:
        logger.warning('Failed to refresh ISL video manifest: %s', exc)

    return jsonify({
        'status': 'success',
        'message': f'Approved demonstration video saved for {lesson["display_word"]}.',
        'lesson': updated,
    }), 200


@app.route('/api/isl/practice/predict', methods=['POST'])
def api_isl_practice_predict():
    ensure_isl_lessons_seeded()
    data = request.get_json(silent=True) or {}
    sequence = data.get('sequence')
    if sequence is None:
        return jsonify({'error': 'Missing landmark sequence', 'status': 'failed'}), 400

    mode = str(data.get('mode') or 'lesson').strip().lower()
    if mode not in ('lesson', 'explore'):
        return jsonify({'error': 'Invalid mode; expected "lesson" or "explore"', 'status': 'failed'}), 400

    lesson_id = data.get('lesson_id')
    target_label = (data.get('target_label') or '').strip()
    lesson = None
    if lesson_id is not None:
        try:
            lesson_id = int(lesson_id)
        except (TypeError, ValueError):
            return jsonify({'error': 'Invalid lesson_id', 'status': 'failed'}), 400
        lesson = db.get_isl_lesson_by_id(lesson_id)
        if not lesson:
            return jsonify({'error': 'ISL lesson not found', 'status': 'failed'}), 404
        if not target_label:
            target_label = lesson['canonical_label']
    elif target_label:
        lesson = db.get_isl_lesson_by_label(target_label)

    eng = get_word_engine()
    try:
        if mode == 'explore':
            result = eng.explore_sequence(sequence)
            # Enrich top_predictions with lesson IDs so UI cards can jump directly to Lesson Practice
            all_by_label = {item['canonical_label']: item for item in db.get_isl_lessons(active_only=True)}
            enriched_top = []
            for pred in result.get('top_predictions', []):
                match = all_by_label.get(pred['word'])
                enriched_top.append({
                    **pred,
                    'lesson_id': match['id'] if match else None,
                    'display_word': match['display_word'] if match else pred['word'].replace('_', ' / '),
                    'category': match['category'] if match else 'Other Vocabulary',
                })
            result['top_predictions'] = enriched_top
        else:
            if not target_label:
                return jsonify({'error': 'Missing target_label or lesson_id for lesson mode', 'status': 'failed'}), 400
            result = eng.predict_lesson_attempt(sequence, target_label=target_label)
    except ValueError as val_err:
        return jsonify({'error': str(val_err), 'status': 'failed'}), 400
    except Exception as exc:
        logger.error('Word-level inference failed: %s', exc, exc_info=True)
        return jsonify({'error': 'Word-level recognition failed', 'status': 'failed'}), 500

    record_attempt = bool(data.get('record_attempt', False))
    room_code = (data.get('room_code') or '').strip()
    student_name = (data.get('student_name') or '').strip()
    result['attempt_recorded'] = False

    if mode == 'lesson' and record_attempt and room_code and student_name and lesson:
        if not db.is_room_member(room_code, student_name):
            return jsonify({'error': 'Student is not an active member of this room', 'status': 'failed'}), 403
        if result.get('grading_available'):
            rec = db.record_isl_practice_attempt(
                room_code=room_code,
                student_name=student_name,
                lesson_id=lesson['id'],
                target_label=lesson['canonical_label'],
                predicted_label=result.get('predicted_word') or result.get('raw_top1_word') or '',
                confidence=result.get('confidence', 0.0),
                result_status=result.get('outcome', 'uncertain'),
            )
            prog = db.get_student_isl_progress(room_code, student_name)
            result['attempt_recorded'] = True
            result['attempt'] = rec
            result['lesson_progress'] = prog['by_lesson'].get(lesson['id'])

    return jsonify(result), 200


@app.route('/api/isl/practice/record', methods=['POST'])
def api_isl_practice_record():
    ensure_isl_lessons_seeded()
    data = request.get_json(silent=True) or {}
    room_code = (data.get('room_code') or '').strip()
    student_name = (data.get('student_name') or '').strip()
    lesson_id = data.get('lesson_id')
    sequence = data.get('sequence')

    if not room_code or not student_name or lesson_id is None:
        return jsonify({'error': 'room_code, student_name, and lesson_id are required', 'status': 'failed'}), 400
    if not db.is_room_member(room_code, student_name):
        return jsonify({'error': 'Access denied: student is not a member of this classroom', 'status': 'failed'}), 403

    try:
        lesson_id = int(lesson_id)
    except (TypeError, ValueError):
        return jsonify({'error': 'Invalid lesson_id', 'status': 'failed'}), 400

    lesson = db.get_isl_lesson_by_id(lesson_id)
    if not lesson:
        return jsonify({'error': 'ISL lesson not found', 'status': 'failed'}), 404

    if sequence is None:
        return jsonify({'error': 'Landmark sequence required for server-side verified grading', 'status': 'failed'}), 400

    eng = get_word_engine()
    try:
        # Strictly evaluate server-side; never trust client confidence or pass/fail flags
        eval_res = eng.predict_lesson_attempt(sequence, target_label=lesson['canonical_label'])
    except ValueError as val_err:
        return jsonify({'error': str(val_err), 'status': 'failed'}), 400

    if not eval_res.get('grading_available'):
        return jsonify({
            'status': 'grading_unavailable',
            'grading_available': False,
            'message': eval_res.get('message'),
        }), 422

    rec = db.record_isl_practice_attempt(
        room_code=room_code,
        student_name=student_name,
        lesson_id=lesson['id'],
        target_label=lesson['canonical_label'],
        predicted_label=eval_res.get('predicted_word') or eval_res.get('raw_top1_word') or '',
        confidence=eval_res.get('confidence', 0.0),
        result_status=eval_res.get('outcome', 'uncertain'),
    )
    prog = db.get_student_isl_progress(room_code, student_name)
    return jsonify({
        'status': 'success',
        'evaluation': eval_res,
        'attempt': rec,
        'lesson_progress': prog['by_lesson'].get(lesson['id']),
        'progress_summary': {
            'total_available_signs': prog['total_available_signs'],
            'signs_practiced': prog['signs_practiced'],
            'signs_consistently_recognized': prog['signs_consistently_recognized'],
            'signs_needing_revision': prog['signs_needing_revision'],
        },
    }), 201


@app.route('/api/isl/progress/<room_code>/<student_name>', methods=['GET'])
def api_isl_progress(room_code, student_name):
    ensure_isl_lessons_seeded()
    room = db.get_room(room_code)
    if not room:
        return jsonify({'error': 'Classroom not found', 'status': 'failed'}), 404
    if not db.is_room_member(room_code, student_name):
        return jsonify({'error': 'Access denied: student is not a member of this classroom', 'status': 'failed'}), 403
    prog = db.get_student_isl_progress(room_code, student_name)
    return jsonify({'status': 'success', **prog}), 200


@app.route('/api/isl/recommendations/<room_code>/<student_name>', methods=['GET'])
def api_isl_recommendations(room_code, student_name):
    ensure_isl_lessons_seeded()
    room = db.get_room(room_code)
    if not room:
        return jsonify({'error': 'Classroom not found', 'status': 'failed'}), 404
    if not db.is_room_member(room_code, student_name):
        return jsonify({'error': 'Access denied: student is not a member of this classroom', 'status': 'failed'}), 403
    eng = get_word_engine()
    recs = db.get_student_isl_recommendations(
        room_code,
        student_name,
        supported_labels=eng.supported_vocabulary,
    )
    return jsonify({'status': 'success', **recs}), 200


# =========================================================================
# APPLICATION ENTRY POINT
# =========================================================================
if __name__ == '__main__':
    # Pre-load model at startup so first request is instant
    logger.info('=== SIGN-AI Smart Inclusive Classroom Platform ===')
    logger.info('Loading inference engine at startup...')
    try:
        get_engine()
    except Exception:
        logger.warning('Inference engine failed to load at startup — /predict will be unavailable until resolved')

    try:
        recovered = get_doc_translation_service().recover_pending_jobs(async_run=True)
        if recovered:
            logger.info('Recovered %d pending/interrupted document translation job(s)', len(recovered))
    except Exception as exc:
        logger.warning('Failed to recover pending document translation jobs: %s', exc)

    port = int(os.environ.get('PORT', 5001))
    host = '0.0.0.0'
    logger.info('Starting server on %s:%d', host, port)
    logger.info('Service URLs:')
    logger.info('  Local:  http://127.0.0.1:%d', port)
    logger.info('  Health: http://127.0.0.1:%d/health', port)
    socketio.run(app, host=host, port=port, debug=False)
