"""
scripts/audit_telemetry.py — Phase 14.1 Production Telemetry Audit Script
Comprehensive investigation of data/monitoring.db, appointments.db,
customer_profiles.db, workflows.db, memory.db, and event pipelines.
"""

import sqlite3
import json
import math
from datetime import datetime

def analyze_durations(rows):
    if not rows:
        return {}
    s = sorted(rows)
    n = len(s)
    med = s[n // 2]
    p95 = s[min(int(n * 0.95), n - 1)]
    return {
        "count": n,
        "min": round(min(s), 4),
        "max": round(max(s), 4),
        "mean": round(sum(s) / n, 4),
        "median": round(med, 4),
        "p95": round(p95, 4),
        "under_1ms": sum(1 for x in s if x < 1.0),
        "over_100ms": sum(1 for x in s if x >= 100.0),
    }

def main():
    print("=" * 70)
    print("ESTATEVOICE AI — PHASE 14.1 TELEMETRY AUDIT")
    print("=" * 70)

    # 1. Inspect Monitoring Events Breakdown
    m_conn = sqlite3.connect("data/monitoring.db")
    m_cur = m_conn.cursor()

    print("\n--- 1. EVENT COUNTS & STATS IN data/monitoring.db ---")
    m_cur.execute("""
        SELECT category, event_type, status, count(*), min(duration_ms), max(duration_ms), avg(duration_ms)
        FROM events
        GROUP BY category, event_type, status
        ORDER BY category, event_type, status
    """)
    for row in m_cur.fetchall():
        print(f"[{row[0]}:{row[1]}] status={row[2]} count={row[3]} min={row[4]} max={row[5]} avg={round(row[6], 2)}")

    # 2. LLM Failures Analysis
    print("\n--- 2. LLM FAILURES BREAKDOWN ---")
    m_cur.execute("""
        SELECT error_message, count(*), min(duration_ms), max(duration_ms), avg(duration_ms)
        FROM events
        WHERE category = 'llm'
        GROUP BY error_message
    """)
    for row in m_cur.fetchall():
        print(f"Error: {repr(row[0])} | Count: {row[1]} | Min: {row[2]}ms | Max: {row[3]}ms | Avg: {round(row[4], 2)}ms")

    # Inspect LLM timestamps & test runs
    m_cur.execute("""
        SELECT min(timestamp), max(timestamp), count(*)
        FROM events
        WHERE category = 'llm'
    """)
    print("LLM Timestamps:", m_cur.fetchall())

    # 3. Voice Durations Breakdown (STT, TTS, Voice Turn)
    print("\n--- 3. VOICE TIMING DISTRIBUTIONS ---")
    for etype in ['stt_transcription', 'tts_synthesis', 'voice_turn']:
        m_cur.execute(f"SELECT duration_ms FROM events WHERE category='voice' AND event_type='{etype}'")
        durations = [r[0] for r in m_cur.fetchall()]
        stats = analyze_durations(durations)
        print(f"{etype}: {stats}")

        # Check values under 1ms vs over 100ms
        m_cur.execute(f"SELECT id, duration_ms, status, payload, error_message FROM events WHERE category='voice' AND event_type='{etype}' ORDER BY duration_ms ASC LIMIT 5")
        print(f"  Smallest 5 {etype} events:")
        for r in m_cur.fetchall():
            print(f"    id={r[0]} dur={r[1]}ms status={r[2]} payload={r[3]}")

        m_cur.execute(f"SELECT id, duration_ms, status, payload, error_message FROM events WHERE category='voice' AND event_type='{etype}' ORDER BY duration_ms DESC LIMIT 5")
        print(f"  Largest 5 {etype} events:")
        for r in m_cur.fetchall():
            print(f"    id={r[0]} dur={r[1]}ms status={r[2]} payload={r[3]}")

    # 4. Investigate Zero Leads
    print("\n--- 4. LEADS & CUSTOMER PROFILES RECONCILIATION ---")
    c_conn = sqlite3.connect("data/customer_profiles.db")
    c_cur = c_conn.cursor()
    c_cur.execute("SELECT name, sql FROM sqlite_master WHERE type='table'")
    print("Tables in customer_profiles.db:")
    for t in c_cur.fetchall():
        print("  Table:", t[0])
        print("  SQL:", t[1])
    
    # Check rows in customers
    c_cur.execute("SELECT count(*) FROM customers")
    cust_count = c_cur.fetchone()[0]
    print("Total rows in customers table:", cust_count)
    c_cur.execute("PRAGMA table_info(customers)")
    print("Columns in customers table:", [c[1] for c in c_cur.fetchall()])
    c_cur.execute("SELECT customer_id, full_name, phone, lead_status, lead_score, lead_category FROM customers LIMIT 10")
    print("Sample customers rows:")
    for r in c_cur.fetchall():
        print(" ", r)

    # Check lead score distribution in customers table
    c_cur.execute("SELECT count(*) FROM customers WHERE lead_score >= 60")
    print("Customers with lead_score >= 60 (Qualified):", c_cur.fetchone()[0])
    c_cur.execute("SELECT lead_category, count(*) FROM customers GROUP BY lead_category")
    print("Customers by lead_category:")
    for r in c_cur.fetchall():
        print(" ", r)

    # Check escalations
    c_cur.execute("SELECT count(*) FROM escalations")
    print("Total rows in escalations table:", c_cur.fetchone()[0])
    c_cur.execute("SELECT * FROM escalations LIMIT 5")
    for r in c_cur.fetchall():
        print(" ", r)
    c_conn.close()

    # 5. Investigate Appointments
    print("\n--- 5. APPOINTMENTS RECONCILIATION ---")
    a_conn = sqlite3.connect("data/appointments.db")
    a_cur = a_conn.cursor()
    a_cur.execute("PRAGMA table_info(appointments)")
    cols = [c[1] for c in a_cur.fetchall()]
    print("Appointments columns:", cols)

    a_cur.execute("SELECT status, count(*) FROM appointments GROUP BY status")
    print("Appointments by status:")
    for row in a_cur.fetchall():
        print(" ", row)
    
    id_col = "appointment_id" if "appointment_id" in cols else cols[0]
    a_cur.execute(f"SELECT count(DISTINCT {id_col}), count(*) FROM appointments")
    print("Unique IDs vs Total Appointments:", a_cur.fetchone())

    # Check customer associations in appointments
    a_cur.execute("SELECT count(*), count(customer_id) FROM appointments")
    print("Appointments total vs appointments with customer_id:", a_cur.fetchone())

    a_cur.execute("SELECT appointment_id, customer_id, property_id, appointment_date, appointment_time, status FROM appointments LIMIT 10")
    print("Sample appointment records:")
    for r in a_cur.fetchall():
        print(" ", r)
    a_conn.close()

    # 6. Investigate Workflows
    print("\n--- 6. WORKFLOWS RECONCILIATION ---")
    w_conn = sqlite3.connect("data/workflows.db")
    w_cur = w_conn.cursor()
    w_cur.execute("PRAGMA table_info(workflows)")
    w_cols = [c[1] for c in w_cur.fetchall()]
    print("Workflows columns:", w_cols)

    w_cur.execute("SELECT status, count(*) FROM workflows GROUP BY status")
    print("Workflows by status:")
    for row in w_cur.fetchall():
        print(" ", row)

    w_cur.execute("SELECT action, count(*) FROM workflows GROUP BY action")
    print("Workflows by action:")
    for row in w_cur.fetchall():
        print(" ", row)

    w_id_col = "workflow_id" if "workflow_id" in w_cols else w_cols[0]
    w_cur.execute(f"SELECT count(DISTINCT {w_id_col}), count(*) FROM workflows")
    print("Unique IDs vs Total Workflows:", w_cur.fetchone())
    w_conn.close()

    # 8. Detailed inspection of under-1ms events and timestamp clustering
    print("\n--- 8. UNDER 1MS STT/TTS INVESTIGATION ---")
    m_conn = sqlite3.connect("data/monitoring.db")
    m_cur = m_conn.cursor()
    m_cur.execute("""
        SELECT event_type, duration_ms, timestamp, correlation_id, payload, error_message
        FROM events
        WHERE category = 'voice' AND duration_ms < 1.0
        LIMIT 10
    """)
    for r in m_cur.fetchall():
        print("  Under 1ms voice event:", r)

    print("\n--- 9. TIMESTAMP CLUSTERING (TEST RUNS vs REAL RUNS) ---")
    m_cur.execute("""
        SELECT substr(timestamp, 1, 16) as minute_bucket, count(*)
        FROM events
        GROUP BY minute_bucket
        ORDER BY count(*) DESC
        LIMIT 10
    """)
    for r in m_cur.fetchall():
        print("  Minute bucket:", r)

    # Check successful LLM latency distribution
    print("\n--- 10. SUCCESSFUL LLM CALLS LATENCY ---")
    m_cur.execute("""
        SELECT duration_ms FROM events
        WHERE category = 'llm' AND status = 'success'
    """)
    succ_llm = [r[0] for r in m_cur.fetchall()]
    print("Successful LLM stats:", analyze_durations(succ_llm))

    # Check STT latency for REAL non-zero/over-100ms processing
    print("\n--- 11. REAL STT & TTS LATENCIES (>= 1ms) ---")
    m_cur.execute("""
        SELECT duration_ms FROM events
        WHERE category = 'voice' AND event_type = 'stt_transcription' AND duration_ms >= 1.0
    """)
    real_stt = [r[0] for r in m_cur.fetchall()]
    print("Real STT stats (>=1ms):", analyze_durations(real_stt))

    m_cur.execute("""
        SELECT duration_ms FROM events
        WHERE category = 'voice' AND event_type = 'tts_synthesis' AND duration_ms >= 1.0
    """)
    real_tts = [r[0] for r in m_cur.fetchall()]
    print("Real TTS stats (>=1ms):", analyze_durations(real_tts))

    m_conn.close()

if __name__ == "__main__":
    main()
