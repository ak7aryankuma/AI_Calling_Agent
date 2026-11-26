import sqlite3
import hashlib

conn = sqlite3.connect("data/monitoring.db")
conn.execute("DELETE FROM events WHERE id > 4447")
conn.commit()
conn.execute("VACUUM")
conn.close()

with open("data/monitoring.db", "rb") as f:
    h = hashlib.sha256(f.read()).hexdigest()
print("Restored hash for <= 4447:", h)
