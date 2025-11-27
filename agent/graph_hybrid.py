# agent/graph_hybrid.py
import json
import shlex
import subprocess
import time
from typing import Dict, Any, Tuple, List
from .rag.retrieval import Retriever
from .tools.sqlite_tool import SQLiteTool
from .dspy_signatures import Router
import re

MODEL_NAME = "phi3.5:3.8b-mini-instruct-q4_K_M"

class LocalLLM:
    """
    Small wrapper calling Ollama via CLI:
      ollama query <model> --prompt "<prompt>"
    """
    def __init__(self, model_name=MODEL_NAME, timeout=30):
        self.model = model_name
        self.timeout = timeout

    def query(self, prompt: str) -> str:
        cmd = ["ollama", "query", self.model, "--prompt", prompt]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
            if p.returncode != 0:
                return p.stderr.strip() or p.stdout.strip()
            return p.stdout.strip()
        except Exception as e:
            return f"__LLM_ERROR__ {str(e)}"

class GraphHybrid:
    def __init__(self):
        self.retriever = Retriever()
        self.sqlite = SQLiteTool()
        self.router = Router()
        self.llm = LocalLLM()
        self.trace = []

    # Node 1: Router
    def node_router(self, question: str) -> str:
        label = self.router.predict(question)
        self.trace.append(("router", question, label))
        return label

    # Node 2: Retriever
    def node_retriever(self, question: str, top_k=3):
        results = self.retriever.retrieve(question, top_k=top_k)
        self.trace.append(("retriever", question, [r["chunk_id"] for r in results]))
        return results

    # Node 3: Planner
    def node_planner(self, question: str, doc_chunks):
        dates = {}
        qlow = question.lower()

        # Seasonal date mapping from marketing_calendar.md
        season_map = {
            "summer": {"start": "2016-06-01", "end": "2016-08-31"},
            "winter": {"start": "2016-12-01", "end": "2016-12-31"},
        }

        for season, period in season_map.items():
            if season in qlow:
                dates.update(period)

        # Identify KPI requested
        kpi = None
        if "aov" in qlow or "average order value" in qlow:
            kpi = "AOV"
        if "gross margin" in qlow or "margin" in qlow:
            kpi = "GM"

        self.trace.append(("planner", question, {"dates": dates, "kpi": kpi}))
        return {"dates": dates, "kpi": kpi}

    # Node 4: NL->SQL generator
    def node_nl2sql(self, question: str, planner_out: dict, tables: dict) -> str:
        schema_snippet = "\n".join([f"{t}: {','.join(cols[:6])}..." for t, cols in tables.items()])
        prompt = (
            f"You are a SQL generator for SQLite. Produce a single valid SQL query.\n"
            f"Question: {question}\n"
            f"Planner: {planner_out}\n"
            f"Schema (showing tables and columns):\n{schema_snippet}\n"
            f"Only return SQL, no explanations. Use tables: vw_orders, vw_order_items, vw_products, vw_customers.\n"
            f"If the question asks for dates, apply WHERE OrderDate BETWEEN 'YYYY-MM-DD' AND 'YYYY-MM-DD'.\n"
            f"Make queries compact."
        )
        out = self.llm.query(prompt)
        sql = out.strip()
        if ";" in sql:
            parts = [p.strip() for p in sql.split(";") if p.strip()]
            if parts:
                sql = parts[-1]
        if not re.search(r"\bselect\b", sql.lower()):
            sql = self._fallback_sql(question, planner_out)
        self.trace.append(("nl2sql", question, sql))
        return sql

    def _fallback_sql(self, question: str, planner_out: dict) -> str:
        q = question.lower()
        dates = planner_out.get("dates", {})
        start = dates.get("start")
        end = dates.get("end")

        # Top 3 products by revenue
        if "top 3" in q or "top3" in q or "top 3 products" in q:
            return ("SELECT p.ProductName AS product, "
                    "ROUND(SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)),2) AS revenue "
                    "FROM vw_order_items od JOIN vw_products p ON od.ProductID = p.ProductID "
                    "GROUP BY p.ProductName ORDER BY revenue DESC LIMIT 3")

        # Revenue for Beverages
        if "beverages" in q:
            where = f"AND o.OrderDate BETWEEN '{start}' AND '{end}'" if start and end else ""
            return (f"SELECT ROUND(SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)),2) AS revenue "
                    "FROM vw_order_items od "
                    "JOIN vw_orders o ON od.OrderID = o.OrderID "
                    "JOIN vw_products p ON od.ProductID = p.ProductID "
                    f"WHERE p.CategoryID=1 {where}")  # Beverages = CategoryID 1

        # Average Order Value
        if "aov" in q or "average order value" in q:
            where = f"AND o.OrderDate BETWEEN '{start}' AND '{end}'" if start and end else ""
            return ("SELECT ROUND(SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) / "
                    "COUNT(DISTINCT o.OrderID),2) AS aov "
                    "FROM vw_order_items od JOIN vw_orders o ON od.OrderID = o.OrderID "
                    "WHERE 1=1 " + where)

        return ""

    # Node 5: Executor
    def node_executor(self, sql: str) -> Tuple[List[str], List[tuple], str]:
        cols, rows, error = self.sqlite.run(sql)
        self.trace.append(("executor", sql if sql else "<empty>", {"cols": cols, "rows_count": len(rows) if rows else 0, "error": error}))
        return cols, rows, error

    # Node 6: Synthesizer
    def node_synthesizer(self, qid: str, question: str, format_hint: str, cols, rows, used_tables: List[str], doc_chunks: List[dict], sql: str = ""):
        doc_ids = [c["chunk_id"] for c in doc_chunks] if doc_chunks else []
        citations = list(set(used_tables + doc_ids))
        final_answer = None

        try:
            if format_hint == "int":
                final_answer = int(rows[0][0])
            elif format_hint == "float":
                final_answer = float(round(float(rows[0][0]), 2))
            elif format_hint.startswith("list"):
                final_answer = [{"product": r[0], "revenue": round(float(r[1]),2)} for r in rows]
            else:
                final_answer = str(rows[:5])
        except Exception:
            final_answer = str(rows[:5]) if rows else None

        confidence = 0.9 if rows and len(rows) > 0 else 0.2
        explanation = f"Produced by hybrid pipeline; used tables: {', '.join(used_tables)}."

        out = {
            "id": qid,
            "final_answer": final_answer,
            "sql": sql if sql else "",
            "confidence": round(min(max(confidence, 0.0), 1.0), 2),
            "explanation": explanation,
            "citations": citations
        }
        self.trace.append(("synthesizer", qid, out))
        return out

    # High-level run
    def run_question(self, qid: str, question: str, format_hint: str):
        sql = ""
        used_tables = []
        cols, rows = [], []

        route = self.node_router(question)
        doc_chunks = self.node_retriever(question, top_k=3)
        planner_out = self.node_planner(question, doc_chunks)

        if route in ("sql", "hybrid"):
            tables = self.sqlite.schema()
            attempts = 0
            last_error = ""
            while attempts < 3:
                sql = self.node_nl2sql(question, planner_out, tables)
                if not sql:
                    last_error = "Empty SQL generated"
                    attempts += 1
                    continue
                cols, rows, error = self.node_executor(sql)
                if error:
                    last_error = error
                    attempts += 1
                    repair_prompt = f"SQL produced an error: {error}\nOriginal SQL: {sql}\nPlease produce a corrected single valid SQLite SQL statement."
                    sql = self.llm.query(repair_prompt).strip()
                    continue
                used_tables = self._infer_used_tables(sql)
                return self.node_synthesizer(qid, question, format_hint, cols, rows, used_tables, doc_chunks, sql)

            return {
                "id": qid,
                "final_answer": None,
                "sql": sql,
                "confidence": 0.0,
                "explanation": f"SQL failed after {attempts} attempts. Last error: {last_error}",
                "citations": [d["chunk_id"] for d in doc_chunks]
            }

        # RAG-only path
        text = " ".join([d["text"] for d in doc_chunks])
        nums = re.findall(r"\d+\.\d+|\d+", text)
        if format_hint == "int":
            final_answer = int(nums[0]) if nums else 0
        elif format_hint == "float":
            final_answer = float(round(float(nums[0]) if nums else 0.0, 2))
        else:
            final_answer = text[:200]

        out = {
            "id": qid,
            "final_answer": final_answer,
            "sql": "",
            "confidence": 0.5,
            "explanation": "RAG-only answer using docs.",
            "citations": [d["chunk_id"] for d in doc_chunks]
        }
        self.trace.append(("rag_only", qid, out))
        return out

    def _infer_used_tables(self, sql: str) -> List[str]:
        used = []
        s = sql.lower()
        if "vw_order_items" in s:
            used.append("vw_order_items")
        if "vw_orders" in s:
            used.append("vw_orders")
        if "vw_products" in s:
            used.append("vw_products")
        if "vw_customers" in s:
            used.append("vw_customers")
        return used
