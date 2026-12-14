import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "satellite_system.db")

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS change_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            old_image_name TEXT NOT NULL,
            new_image_name TEXT NOT NULL,
            old_class TEXT NOT NULL,
            new_class TEXT NOT NULL,
            old_confidence REAL NOT NULL,
            new_confidence REAL NOT NULL,
            change_detected INTEGER NOT NULL,
            impact TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            old_image_url TEXT,
            new_image_url TEXT,
            old_heatmap_url TEXT,
            new_heatmap_url TEXT,
            change_mask_url TEXT,
            risk_score INTEGER,
            old_ndvi_url TEXT,
            new_ndvi_url TEXT
        )
    """)
    # Migration safety
    for col in ["change_mask_url TEXT", "risk_score INTEGER", "old_ndvi_url TEXT", "new_ndvi_url TEXT"]:
        col_name = col.split()[0]
        try:
            cursor.execute(f"ALTER TABLE change_events ADD COLUMN {col}")
        except sqlite3.OperationalError:
            pass
            
    conn.commit()
    conn.close()

def save_change_event(old_image_name, new_image_name, old_class, new_class, 
                      old_confidence, new_confidence, change_detected, impact,
                      old_image_url=None, new_image_url=None, 
                      old_heatmap_url=None, new_heatmap_url=None,
                      change_mask_url=None, risk_score=0,
                      old_ndvi_url=None, new_ndvi_url=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO change_events (
            old_image_name, new_image_name, old_class, new_class, 
            old_confidence, new_confidence, change_detected, impact,
            old_image_url, new_image_url, old_heatmap_url, new_heatmap_url,
            change_mask_url, risk_score, old_ndvi_url, new_ndvi_url
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        old_image_name, new_image_name, old_class, new_class,
        old_confidence, new_confidence, 1 if change_detected else 0, impact,
        old_image_url, new_image_url, old_heatmap_url, new_heatmap_url,
        change_mask_url, risk_score, old_ndvi_url, new_ndvi_url
    ))
    inserted_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return inserted_id

def get_history():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM change_events ORDER BY timestamp DESC")
    rows = cursor.fetchall()
    history = [dict(row) for row in rows]
    conn.close()
    return history

def delete_change_event(event_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT old_image_url, new_image_url, old_heatmap_url, new_heatmap_url, change_mask_url, old_ndvi_url, new_ndvi_url 
        FROM change_events WHERE id = ?
    """, (event_id,))
    row = cursor.fetchone()
    if row:
        backend_dir = os.path.dirname(os.path.abspath(__file__))
        for file_url in [row['old_image_url'], row['new_image_url'], row['old_heatmap_url'], row['new_heatmap_url'], row['change_mask_url'], row['old_ndvi_url'], row['new_ndvi_url']]:
            if file_url:
                clean_path = file_url.lstrip('/')
                abs_path = os.path.join(backend_dir, clean_path)
                if os.path.exists(abs_path) and os.path.isfile(abs_path):
                    try:
                        os.remove(abs_path)
                    except Exception as e:
                        print(f"Error removing file {abs_path}: {e}")
                        
    cursor.execute("DELETE FROM change_events WHERE id = ?", (event_id,))
    conn.commit()
    conn.close()
    return True

def get_analytics_stats():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # 1. Total Change Events
    cursor.execute("SELECT COUNT(*) FROM change_events")
    total_events = cursor.fetchone()[0]
    
    # 2. Total Changes Detected
    cursor.execute("SELECT COUNT(*) FROM change_events WHERE change_detected = 1")
    changes_detected = cursor.fetchone()[0]
    
    # 3. Class distributions (Before and After)
    cursor.execute("SELECT old_class, COUNT(*) as count FROM change_events GROUP BY old_class")
    old_rows = cursor.fetchall()
    old_distribution = {row['old_class']: row['count'] for row in old_rows}
    
    cursor.execute("SELECT new_class, COUNT(*) as count FROM change_events GROUP BY new_class")
    new_rows = cursor.fetchall()
    new_distribution = {row['new_class']: row['count'] for row in new_rows}
    
    # 4. Average Risk Score
    cursor.execute("SELECT AVG(risk_score) FROM change_events WHERE change_detected = 1")
    avg_risk = cursor.fetchone()[0] or 0.0
    
    # 5. Transition Matrix Flow Analysis
    cursor.execute("""
        SELECT old_class, new_class, COUNT(*) as count 
        FROM change_events 
        WHERE change_detected = 1 
        GROUP BY old_class, new_class
        ORDER BY count DESC
    """)
    transition_rows = cursor.fetchall()
    transitions = [{"from": r["old_class"], "to": r["new_class"], "count": r["count"]} for r in transition_rows]
    
    # 6. History trend (aggregated by date)
    cursor.execute("""
        SELECT DATE(timestamp) as date, COUNT(*) as count 
        FROM change_events 
        GROUP BY DATE(timestamp) 
        ORDER BY date ASC 
        LIMIT 30
    """)
    trend_rows = cursor.fetchall()
    trends = {row['date']: row['count'] for row in trend_rows}
    
    conn.close()
    
    return {
        "total_events": total_events,
        "changes_detected": changes_detected,
        "old_distribution": old_distribution,
        "new_distribution": new_distribution,
        "avg_risk": round(avg_risk, 1),
        "transitions": transitions,
        "trends": trends
    }

# Initialize database on import
init_db()
