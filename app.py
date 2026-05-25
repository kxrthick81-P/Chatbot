"""
backend/app.py
--------------
Flask REST API for the College Enquiry Chatbot.

Endpoints:
  POST /chat        – send a message, get a bot reply
  GET  /history     – retrieve stored chat history
  POST /clear       – clear chat history

Run:
    pip install -r requirements.txt
    python ../ml_model/train_model.py   # first time only
    python app.py
"""

import os, json, pickle, sqlite3, datetime
from flask import Flask, request, jsonify
from flask_cors import CORS

# ── App Setup ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # allow requests from the frontend

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, '..', 'data', 'college_data.json')
MODEL_PATH = os.path.join(BASE_DIR, '..', 'ml_model', 'model.pkl')
DB_PATH    = os.path.join(BASE_DIR, 'chat_history.db')

# ── Load Data ──────────────────────────────────────────────────────────────────
with open(DATA_PATH, 'r', encoding='utf-8') as f:
    COLLEGE = json.load(f)

# ── Load ML Model (if trained) ─────────────────────────────────────────────────
MODEL = None
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, 'rb') as f:
        MODEL = pickle.load(f)
    print("✅ ML model loaded.")
else:
    print("⚠️  ML model not found. Run: python ml_model/train_model.py")

# ── Database Setup ─────────────────────────────────────────────────────────────
def init_db():
    """Create chat_history table if it doesn't exist."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS chat_history (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            sender    TEXT NOT NULL,
            message   TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def save_message(sender: str, message: str):
    """Persist a message to SQLite."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        'INSERT INTO chat_history (sender, message, timestamp) VALUES (?, ?, ?)',
        (sender, message, datetime.datetime.now().isoformat())
    )
    conn.commit()
    conn.close()

# ── Response Builders ──────────────────────────────────────────────────────────

def build_courses_response():
    courses = COLLEGE['courses']
    lines = ["📚 **Courses Offered at KCE:**\n"]
    for c in courses:
        lines.append(
            f"• **{c['name']}** ({c['duration']}) – "
            f"₹{c['fee_per_year']:,}/yr | {c['seats']} seats"
        )
    lines.append("\nType the course name to know more details!")
    return "\n".join(lines)

def build_fees_response():
    f = COLLEGE['fees']
    scholarships = "\n".join(f"  • {s}" for s in f['scholarships'])
    return (
        f"💰 **Fee Structure at KCE:**\n\n"
        f"• Tuition Fee: {f['tuition_range']}\n"
        f"• Hostel Fee: {f['hostel_fee']}\n"
        f"• Transport Fee: {f['transport_fee']}\n"
        f"• Exam Fee: {f['exam_fee']}\n"
        f"• **Approx. 4-Year Total: {f['total_approx_4yr']}**\n\n"
        f"🎓 **Scholarships Available:**\n{scholarships}"
    )

def build_admission_response():
    a = COLLEGE['admission']
    steps = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(a['process']))
    docs  = "\n".join(f"  • {d}" for d in a['documents_required'])
    dates = a['important_dates']
    return (
        f"📋 **Admission Process (TNEA):**\n{steps}\n\n"
        f"📁 **Documents Required:**\n{docs}\n\n"
        f"📅 **Important Dates (2025 batch):**\n"
        f"  • Applications open: {dates['application_start']}\n"
        f"  • Counseling: {dates['counseling']}\n"
        f"  • Classes begin: {dates['classes_begin']}"
    )

def build_placements_response():
    p = COLLEGE['placements']
    companies = ", ".join(p['top_companies'][:8]) + "…"
    dream     = ", ".join(p['dream_companies'])
    return (
        f"💼 **Placement Report {p['year']} – KCE:**\n\n"
        f"📊 Placement Rate   : **{p['placement_percentage']}%**\n"
        f"💵 Average Package  : **₹{p['average_package_lpa']} LPA**\n"
        f"🏆 Highest Package  : **₹{p['highest_package_lpa']} LPA**\n"
        f"📈 Median Package   : ₹{p['median_package_lpa']} LPA\n\n"
        f"🏢 **Top Recruiters:** {companies}\n"
        f"⭐ **Dream Companies:** {dream}\n\n"
        f"Sectors: {', '.join(p['sectors'])}"
    )

def build_rating_response():
    r = COLLEGE['rating']
    b = r['breakdown']
    stars = "⭐" * round(r['overall'])

    def bar(val):
        filled = round(val)
        return "█" * filled + "░" * (5 - filled) + f" {val}/5"

    return (
        f"⭐ **KCE College Rating**\n\n"
        f"**Overall: {r['overall']}/5** {stars}\n"
        f"Based on {r['total_reviews']:,} student reviews\n\n"
        f"📊 **Breakdown:**\n"
        f"  Academics        {bar(b['academics'])}\n"
        f"  Placements       {bar(b['placements'])}\n"
        f"  Infrastructure   {bar(b['infrastructure'])}\n"
        f"  Faculty          {bar(b['faculty'])}\n"
        f"  Campus Life      {bar(b['campus_life'])}\n"
        f"  Value for Money  {bar(b['value_for_money'])}\n\n"
        f"Accreditations: {', '.join(COLLEGE['college']['accreditation'])}"
    )

def build_facilities_response():
    items = "\n".join(f"  • {f}" for f in COLLEGE['facilities'])
    return f"🏛️ **Campus Facilities at KCE:**\n{items}"

def build_contact_response():
    c = COLLEGE['contact']
    col = COLLEGE['college']
    return (
        f"📞 **Contact KCE:**\n\n"
        f"📍 Address : {c['address']}\n"
        f"📱 Phone   : {c['phone']}\n"
        f"📧 Email   : {c['email']}\n"
        f"🌐 Website : {col['website']}"
    )

def build_general_positive_response():
    r  = COLLEGE['rating']
    p  = COLLEGE['placements']
    col = COLLEGE['college']
    return (
        f"✅ **Should you join KCE? Here's our honest take:**\n\n"
        f"🎓 Established in {col['established']}, {col['name']} is an "
        f"{col['accreditation'][0]}-accredited institution affiliated with {col['affiliation']}.\n\n"
        f"⭐ Overall Rating   : {r['overall']}/5\n"
        f"💼 Placement Rate   : {p['placement_percentage']}%\n"
        f"💵 Average Package  : ₹{p['average_package_lpa']} LPA\n\n"
        f"**Verdict:** KCE offers a solid engineering education with strong industry connections. "
        f"If you're aiming for IT or core engineering roles, this is a great choice in Tamil Nadu!"
    )

# ── Intent → Response Dispatcher ──────────────────────────────────────────────

INTENT_HANDLERS = {
    'courses'          : build_courses_response,
    'fees'             : build_fees_response,
    'admission'        : build_admission_response,
    'placements'       : build_placements_response,
    'rating'           : build_rating_response,
    'facilities'       : build_facilities_response,
    'contact'          : build_contact_response,
    'general_positive' : build_general_positive_response,
}

GREETING_RESPONSES = {
    'greeting': (
        "👋 Hello! Welcome to KCE Enquiry Portal.\n\n"
        "I can help you with:\n"
        "  • 📚 Courses  • 💰 Fees  • 📋 Admission\n"
        "  • ⭐ Rating   • 💼 Placements  • 🏛️ Facilities\n\n"
        "What would you like to know?"
    ),
    'goodbye': "👋 Goodbye! Best of luck with your admissions. Feel free to return anytime!",
}

def get_bot_response(user_text: str) -> str:
    """Classify intent and return appropriate response."""
    text = user_text.strip().lower()

    # Rule-based quick shortcuts (fast path)
    if any(kw in text for kw in ['hi', 'hello', 'hey', 'namaste', 'good morning', 'good evening']):
        return GREETING_RESPONSES['greeting']
    if any(kw in text for kw in ['bye', 'goodbye', 'see you', 'exit', 'quit']):
        return GREETING_RESPONSES['goodbye']

    # ML model classification
    if MODEL:
        intent = MODEL.predict([text])[0]
        proba  = max(MODEL.predict_proba([text])[0])

        if proba >= 0.35 and intent in INTENT_HANDLERS:
            return INTENT_HANDLERS[intent]()
        elif proba >= 0.35 and intent in GREETING_RESPONSES:
            return GREETING_RESPONSES[intent]

    # Keyword fallback (if model not trained / low confidence)
    if any(k in text for k in ['course', 'branch', 'program', 'department', 'study']):
        return build_courses_response()
    if any(k in text for k in ['fee', 'cost', 'price', 'scholarship', 'expensive']):
        return build_fees_response()
    if any(k in text for k in ['admission', 'apply', 'document', 'cutoff', 'tnea', 'eligib']):
        return build_admission_response()
    if any(k in text for k in ['placement', 'package', 'salary', 'recruit', 'job', 'compan']):
        return build_placements_response()
    if any(k in text for k in ['rating', 'rank', 'review', 'good', 'worth', 'naac', 'grade']):
        return build_rating_response()
    if any(k in text for k in ['facilit', 'hostel', 'library', 'sport', 'campus', 'infra']):
        return build_facilities_response()
    if any(k in text for k in ['contact', 'phone', 'email', 'address', 'location']):
        return build_contact_response()

    # Default fallback
    return (
        "🤔 I didn't quite catch that. Here's what I can help with:\n\n"
        "  📚 **Courses** – departments & programs\n"
        "  💰 **Fees** – tuition & scholarships\n"
        "  📋 **Admission** – process & documents\n"
        "  ⭐ **Rating** – college reviews\n"
        "  💼 **Placements** – packages & companies\n"
        "  🏛️ **Facilities** – campus amenities\n\n"
        "Try one of the quick-reply buttons below! 👇"
    )

# ── API Endpoints ──────────────────────────────────────────────────────────────

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = data.get('message', '').strip()

    if not user_message:
        return jsonify({'error': 'Empty message'}), 400

    bot_reply = get_bot_response(user_message)

    # Persist both turns
    save_message('user', user_message)
    save_message('bot',  bot_reply)

    return jsonify({'reply': bot_reply})

@app.route('/history', methods=['GET'])
def history():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        'SELECT sender, message, timestamp FROM chat_history ORDER BY id ASC'
    ).fetchall()
    conn.close()
    messages = [{'sender': r[0], 'message': r[1], 'timestamp': r[2]} for r in rows]
    return jsonify({'history': messages})

@app.route('/clear', methods=['POST'])
def clear_history():
    conn = sqlite3.connect(DB_PATH)
    conn.execute('DELETE FROM chat_history')
    conn.commit()
    conn.close()
    return jsonify({'status': 'cleared'})

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_loaded': MODEL is not None})

# ── Start ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    init_db()
    print("🚀 SVCE Chatbot Backend running on http://localhost:5000")
    app.run(debug=True, port=5000)
