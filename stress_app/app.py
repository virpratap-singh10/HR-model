"""
AI-Driven Employee Stress Intelligence — Flask Backend v4
Two employees, shared HR overview + per-employee deep-dive dashboard.
AI: Google Gemini free tier (auto-fallback across models)
Run: export GEMINI_API_KEY=your_key && python app.py

URLs:
  /emp1          — Employee 1 portal
  /emp2          — Employee 2 portal
  /hr            — HR overview (both employees, live stress cards)
  /hr/emp/<id>   — HR deep-dive for a specific employee
"""

import json, time, math, os, threading, random
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO

app = Flask(__name__)
app.secret_key = "stress_secret_123"
socketio = SocketIO(app, cors_allowed_origins="*")

# ── Two employees ──────────────────────────────────────────────────────────
EMPLOYEES = {
    "EMP001": {
        "id":     "EMP001",
        "name":   "Virpratap Singh",
        "team":   "Engineering",
        "email":  "vp@company.com",
        "avatar": "VS",
        "color":  "#1565C0",
    },
    "EMP002": {
        "id":     "EMP002",
        "name":   "Amara Nwosu",
        "team":   "Product",
        "email":  "amara@company.com",
        "avatar": "AN",
        "color":  "#6A1B9A",
    },
}

def make_activity():
    return {
        "emails_sent":        [],
        "keystrokes":         [],
        "session_start":      time.time(),
        "total_keystrokes":   0,
        "after_hours_emails": 0,
        "response_lags":      [],
    }

def make_ai_state():
    return {
        "last_narrative":    None,
        "last_narrative_ts": None,
        "anomaly_history":   [],
        "r_history":         [],
        "email_tips":        [],
    }

# Per-employee state dictionaries
ACTIVITY  = {eid: make_activity()  for eid in EMPLOYEES}
AI_STATE  = {eid: make_ai_state()  for eid in EMPLOYEES}

# ── Sentiment ──────────────────────────────────────────────────────────────
POSITIVE = {"great","good","happy","excellent","wonderful","thanks","appreciate",
            "well","fantastic","pleased","glad","love","amazing","perfect",
            "brilliant","nice","enjoy","helpful","awesome","outstanding","done",
            "resolved","smooth","superb","progress","delivered"}
NEGATIVE = {"bad","terrible","urgent","asap","overdue","stress","missed","failure",
            "disappointed","issue","problem","concern","delay","mistake","wrong",
            "error","frustrated","behind","stuck","fail","critical","escalate",
            "blocked","broken","crisis","pressure","deadline","impossible","overwhelmed"}

def score_sentiment(text):
    words = text.lower().split()
    pos   = sum(1 for w in words if w in POSITIVE)
    neg   = sum(1 for w in words if w in NEGATIVE)
    return round((pos - neg) / math.sqrt(len(words) + 1), 3)

# ── Burnout formula ────────────────────────────────────────────────────────
def compute_stress(eid):
    act         = ACTIVITY[eid]
    emails      = act["emails_sent"]
    keystrokes  = act["total_keystrokes"]
    session_hrs = (time.time() - act["session_start"]) / 3600

    sentiments = [e["sentiment"] for e in emails] if emails else [0]
    sent_vol   = 0
    if len(sentiments) > 1:
        mean_s   = sum(sentiments) / len(sentiments)
        sent_vol = math.sqrt(sum((s - mean_s)**2 for s in sentiments) / len(sentiments))

    email_freq        = len(emails)
    after_hours_ratio = act["after_hours_emails"] / max(1, email_freq)

    S = min(1.0, (
        0.5 * min(1.0, sent_vol * 2) +
        0.3 * min(1.0, email_freq / 30) +
        0.2 * after_hours_ratio
    ))

    overwork           = max(0, min(1.0, (session_hrs - 8) / 8))
    keystroke_rate     = keystrokes / max(1, session_hrs * 60)
    keystroke_pressure = min(1.0, keystroke_rate / 80)
    hour               = datetime.now().hour
    late_session       = 1.0 if hour >= 19 else (0.5 if hour >= 17 else 0.0)

    D = min(1.0, (
        0.4 * overwork +
        0.3 * late_session +
        0.3 * keystroke_pressure
    ))

    R     = round(0.6 * S + 0.4 * D, 4)
    label = "High" if R >= 0.50 else "Moderate" if R >= 0.25 else "Low"
    color = "#E74C3C" if label == "High" else "#F39C12" if label == "Moderate" else "#2ECC71"

    return {
        "R": R, "S": round(S, 4), "D": round(D, 4),
        "label": label, "color": color,
        "email_count": email_freq,
        "total_keystrokes": keystrokes,
        "session_hours": round(session_hrs, 2),
        "keystroke_rate_per_min": round(keystroke_rate, 1),
        "after_hours_ratio": round(after_hours_ratio, 3),
        "sentiment_volatility": round(sent_vol, 4),
        "overwork_index": round(overwork, 4),
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "emp_id": eid,
    }

# ── AI moved to browser via Puter.js ──────────────────────────────────────
# call_ai() is no longer used on the backend.
# All AI calls are made client-side using puter.ai.chat() (free, no API key).
# Backend only handles stress computation, data storage, and socket events.

# parse_json_response removed — AI runs in browser via Puter.js

# ── AI context endpoint — browser fetches this, runs AI via Puter.js ───────
@app.route("/api/<eid>/ai_context", methods=["GET"])
def ai_context(eid):
    """Returns all data the browser needs to run AI analysis via Puter.js"""
    if eid not in EMPLOYEES: return jsonify({"error":"Unknown employee"}), 404
    emp    = EMPLOYEES[eid]
    stress = compute_stress(eid)
    emails = ACTIVITY[eid]["emails_sent"][-5:]
    subjects      = [e["subject"] for e in emails] if emails else []
    avg_sentiment = round(sum(e["sentiment"] for e in emails) / max(1, len(emails)), 3)
    neg_emails    = [e for e in ACTIVITY[eid]["emails_sent"] if e["sentiment"] < -0.05]
    return jsonify({
        "employee":       emp,
        "stress":         stress,
        "recent_subjects":subjects,
        "avg_sentiment":  avg_sentiment,
        "neg_email_count":len(neg_emails),
        "anomaly_count":  len(AI_STATE[eid]["anomaly_history"]),
        "tone_flag_count":len([t for t in AI_STATE[eid]["email_tips"] if t.get("stress_signal")]),
        "email_tips":     AI_STATE[eid]["email_tips"][-5:],
    })

@app.route("/api/<eid>/save_tone_tip", methods=["POST"])
def save_tone_tip(eid):
    """Browser sends AI-generated tone tip here after Puter.js analysis"""
    if eid not in EMPLOYEES: return jsonify({"error":"Unknown"}), 404
    tip = request.json
    tip["emp_id"]   = eid
    tip["emp_name"] = EMPLOYEES[eid]["name"]
    AI_STATE[eid]["email_tips"].append(tip)
    if len(AI_STATE[eid]["email_tips"]) > 20:
        AI_STATE[eid]["email_tips"].pop(0)
    socketio.emit("email_tone_update", tip, room="hr")
    return jsonify({"status": "saved"})

@app.route("/api/<eid>/save_narrative", methods=["POST"])
def save_narrative(eid):
    """Browser sends AI-generated narrative here"""
    if eid not in EMPLOYEES: return jsonify({"error":"Unknown"}), 404
    data = request.json
    AI_STATE[eid]["last_narrative"]    = data.get("text","")
    AI_STATE[eid]["last_narrative_ts"] = datetime.now().strftime("%H:%M:%S")
    stress = compute_stress(eid)
    socketio.emit("auto_narrative", {
        "emp_id": eid, "text": data.get("text",""),
        "timestamp": AI_STATE[eid]["last_narrative_ts"],
        "label": stress["label"], "color": stress["color"]
    }, room="hr")
    return jsonify({"status":"saved"})

# ── Standard data routes ───────────────────────────────────────────────────
@app.route("/api/<eid>/stress")
def get_stress(eid):
    if eid not in EMPLOYEES: return jsonify({"error":"Unknown"}), 404
    return jsonify(compute_stress(eid))

@app.route("/api/<eid>/emails")
def get_emails(eid):
    if eid not in EMPLOYEES: return jsonify({"error":"Unknown"}), 404
    return jsonify(ACTIVITY[eid]["emails_sent"][-20:])

@app.route("/api/<eid>/email_tips")
def get_email_tips(eid):
    if eid not in EMPLOYEES: return jsonify({"error":"Unknown"}), 404
    return jsonify(AI_STATE[eid]["email_tips"][-10:])

@app.route("/api/<eid>/send_email", methods=["POST"])
def send_email(eid):
    if eid not in EMPLOYEES: return jsonify({"error":"Unknown"}), 404
    data        = request.json
    subject     = data.get("subject", "")
    body        = data.get("body", "")
    to          = data.get("to", "")
    sentiment   = score_sentiment(subject + " " + body)
    hour        = datetime.now().hour
    after_hours = hour < 9 or hour >= 18
    ACTIVITY[eid]["emails_sent"].append({
        "subject": subject, "to": to, "body": body[:150],
        "sentiment": sentiment, "time": datetime.now().strftime("%H:%M:%S"),
        "after_hours": after_hours
    })
    if after_hours:
        ACTIVITY[eid]["after_hours_emails"] += 1
    ACTIVITY[eid]["response_lags"].append(random.uniform(2, 8))
    stress = compute_stress(eid)
    # Include the new email in the socket payload so HR browser can run tone coach via Puter.js
    stress_with_email = dict(stress)
    stress_with_email["_new_email"] = {"subject": subject, "body": body[:300], "sentiment": sentiment}
    socketio.emit("stress_update", stress_with_email, room="hr")
    # Return plain confirmation — no sentiment/stress info exposed to employee
    return jsonify({"status": "sent"})

@app.route("/api/<eid>/keystrokes", methods=["POST"])
def log_keystrokes(eid):
    if eid not in EMPLOYEES: return jsonify({"error":"Unknown"}), 404
    count = request.json.get("count", 0)
    ACTIVITY[eid]["total_keystrokes"] += count
    ACTIVITY[eid]["keystrokes"].append({"timestamp": time.time(), "count": count})
    stress = compute_stress(eid)
    if ACTIVITY[eid]["total_keystrokes"] % 15 == 0:
        socketio.emit("stress_update", stress, room="hr")
    check_anomaly(eid, stress["R"])
    return jsonify({"total": ACTIVITY[eid]["total_keystrokes"]})

@app.route("/api/<eid>/reset", methods=["POST"])
def reset(eid):
    if eid not in EMPLOYEES: return jsonify({"error":"Unknown"}), 404
    ACTIVITY[eid].update(make_activity())
    AI_STATE[eid].update(make_ai_state())
    socketio.emit("stress_update", compute_stress(eid), room="hr")
    return jsonify({"status": "reset"})

@app.route("/api/all_stress")
def all_stress():
    return jsonify({eid: compute_stress(eid) for eid in EMPLOYEES})

# ── Page routes ────────────────────────────────────────────────────────────
@app.route("/emp1")
def emp1():
    return render_template("employee.html", employee=EMPLOYEES["EMP001"])

@app.route("/emp2")
def emp2():
    return render_template("employee.html", employee=EMPLOYEES["EMP002"])

@app.route("/hr")
def hr_overview():
    return render_template("hr_overview.html", employees=list(EMPLOYEES.values()))

@app.route("/hr/emp/<eid>")
def hr_detail(eid):
    if eid not in EMPLOYEES: return "Not found", 404
    return render_template("hr.html", employee=EMPLOYEES[eid])

# ── Socket rooms — HR joins "hr" room to receive routed events ─────────────
from flask_socketio import join_room

@socketio.on("join_hr")
def on_join_hr():
    join_room("hr")

# ── All AI runs in the browser via Puter.js — no background threads needed ─

if __name__ == "__main__":
    socketio.run(app, debug=True, port=5000)
