import sqlite3
import hashlib

conn = sqlite3.connect("data/agent_conversations.db")
conn.execute("DELETE FROM checkpoints WHERE thread_id LIKE 'test_p14_6%'")
conn.execute("DELETE FROM writes WHERE thread_id LIKE 'test_p14_6%'")
conn.commit()
conn.execute("VACUUM")
conn.close()

with open("data/agent_conversations.db", "rb") as f:
    h = hashlib.sha256(f.read()).hexdigest()
print("Restored agent_conversations.db hash:", h)
assert h == "c7a0e4c3b7c0bce4093c7f48e1495f1215686f80a47fff7b4f6e7685141151f8"
print("AGENT CONVERSATIONS DB FULLY RESTORED & VERIFIED!")
