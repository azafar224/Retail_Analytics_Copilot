# agent/tools/sqlite_tool.py
import sqlite3
from typing import Tuple, List, Any, Dict

DB_PATH = "data/northwind.db"

class SQLiteTool:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def run(self, sql: str) -> Tuple[List[str], List[tuple], str]:
        """
        Execute sql and return (columns, rows, error). If error is empty string, success.
        """
        try:
            conn = self._connect()
            cur = conn.cursor()
            cur.execute(sql)
            cols = [c[0] for c in cur.description] if cur.description else []
            rows = cur.fetchall()
            conn.commit()
            conn.close()
            return cols, rows, ""
        except Exception as e:
            return [], [], str(e)

    def schema(self) -> Dict[str, List[str]]:
        conn = self._connect()
        cur = conn.cursor()
        tables = {}
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        for (t,) in cur.fetchall():
            cur.execute(f"PRAGMA table_info('{t}')")
            cols = [r[1] for r in cur.fetchall()]
            tables[t] = cols
        conn.close()
        return tables
