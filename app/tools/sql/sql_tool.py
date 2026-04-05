# app/tools/sql_tool.py

# =========================
# Imports
# =========================
import re
import sqlite3

import sqlparse
from sqlalchemy import create_engine
from langchain_community.utilities import SQLDatabase
from langchain_ollama import ChatOllama

from app.config import get_sql_db_path, ollama_kwargs
from app.observability.logger import get_logger

# =========================
# Config
# =========================
DB_PATH = get_sql_db_path()

INCLUDE_TABLES = [
    "Categories",
    "Customers",
    "Employees",
    "Order Details",
    "Orders",
    "Products"
]


# =========================
# Database Setup
# =========================
engine = create_engine(
    f"sqlite:///{DB_PATH.as_posix()}",
    connect_args={"check_same_thread": False}
)

db = SQLDatabase(
    engine=engine,
    include_tables=INCLUDE_TABLES
)


# =========================
# LLM (local, low-RAM)
# =========================
llm = ChatOllama(
    **ollama_kwargs("SQL_AGENT_MODEL", "kimi-k2.5:cloud")
)


# =========================
# LOV (List of Values) Extraction
# =========================
KEY_COLUMNS = {
    "Customers": ["Country"],
    "Products": ["ProductName"],
    "Categories": ["CategoryName"],
    "Employees": ["LastName"]
}

def extract_lovs(limit: int = 5) -> dict:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    lovs = {}

    for table, columns in KEY_COLUMNS.items():
        lovs[table] = {}
        for col in columns:
            cursor.execute(
                f'SELECT DISTINCT "{col}" FROM "{table}" LIMIT {limit}'
            )
            lovs[table][col] = [row[0] for row in cursor.fetchall()]

    conn.close()
    return lovs


# =========================
# Schema Grounding (Core Tables)
# =========================
SCHEMA_GROUNDING = """
KEY TABLES & COLUMNS:
- Employees: EmployeeID, LastName, FirstName, Title, BirthDate, HireDate, Address, City, Region, PostalCode, Country, ReportsTo
- Orders: OrderID, CustomerID, EmployeeID, OrderDate, RequiredDate, ShippedDate, ShipVia, Freight, ShipName, ShipAddress, ShipCity
- Customers: CustomerID, CompanyName, ContactName, City, Country
- Products: ProductID, ProductName, SupplierID, CategoryID, QuantityPerUnit, UnitPrice, UnitsInStock, UnitsOnOrder, ReorderLevel, Discontinued
- "Order Details": OrderID, ProductID, UnitPrice, Quantity, Discount
- Categories: CategoryID, CategoryName, Description

CORE RELATIONSHIPS (JOIN PATHS):
- Orders.EmployeeID = Employees.EmployeeID (Find which employee handled an order)
- Orders.CustomerID = Customers.CustomerID (Find which customer placed an order)
- "Order Details".OrderID = Orders.OrderID (Link order items to orders)
- "Order Details".ProductID = Products.ProductID (Link order items to product names)
- Products.CategoryID = Categories.CategoryID (Find product categories)
"""

# =========================
# Prompt Builder
# =========================
def build_prompt(schema: str, lovs: dict, question: str) -> str:
    return f"""
You are a senior data engineer and an expert SQLite SQL generator.

Convert the user question into ONE correct SQLite SELECT query.

{SCHEMA_GROUNDING}

CRITICAL RULES:
- IMPORTANT: DO NOT add any WHERE filters (like IS NULL checks) unless the user explicitly asks for them.
- When asked for "most", "top", or "highest", use: GROUP BY + ORDER BY DESC + LIMIT.
- DO NOT use subqueries unless explicitly required. Prefer simple JOINs.
- "UnitPrice", "Quantity", and "Discount" are in the "Order Details" table.
- "UnitPrice" is NOT in the "Orders" table.
- "ProductName" is in the "Products" table.
- Use: SUM(OD.UnitPrice * OD.Quantity * (1 - OD.Discount)) for total sales if Discount exists, otherwise SUM(OD.UnitPrice * OD.Quantity).
- Output ONLY a single SELECT query.
- Use ONLY SQLite-compatible syntax.
- Use "Order Details" with double quotes when referring to that table.
- NO markdown, NO explanations, NO comments.

SCHEMA:
{schema}

SAMPLE VALUES:
{lovs}

QUESTION:
{question}

Return ONLY the SQL SELECT query.
"""

REFORMULATION_PROMPT = """
You previously generated this SQLite query:

{sql}

It failed with the following error:

{error}

Your task:
- Correct the SQL query.
- Use standard SQLite features ONLY.
- Output ONLY a valid SQLite SELECT query.
- Do NOT explain.
"""

# =========================
# SQL Extraction
# =========================
def extract_select_sql(text: str) -> str:
    if not text:
        raise ValueError("Empty LLM response")

    text = text.replace("```sql", "").replace("```", "").strip()

    match = re.search(
        r"(SELECT[\s\S]+?)(;|$)",
        text,
        re.IGNORECASE
    )

    if not match:
        raise ValueError("No SELECT statement found")

    sql = match.group(1).strip()
    if not sql.endswith(";"):
        sql += ";"

    return sql


# =========================
# Identifier Fixer
# =========================
def fix_sql_identifiers(sql: str) -> str:
    # Avoid double quoting if already quoted
    replacements = {
        "Order Details": '"Order Details"',
        "Customer Customer Demo": '"Customer Customer Demo"',
        "Customer Demographics": '"Customer Demographics"',
        "Employee Territories": '"Employee Territories"',
    }

    for raw, quoted in replacements.items():
        # Only replace if raw is not already inside double quotes
        # Simple regex to find the word not surrounded by "
        pattern = rf'(?<!"){re.escape(raw)}(?!")'
        sql = re.sub(pattern, quoted, sql)

    return sql


# =========================
# SQL Validator
# =========================
def validate_sql(sql: str):
    if not sql.lower().startswith("select"):
        raise ValueError("Only SELECT queries allowed")

    forbidden = ["insert", "update", "delete", "drop", "alter", "truncate"]
    for word in forbidden:
        if word in sql.lower():
            raise ValueError(f"Forbidden SQL operation: {word}")

    parsed = sqlparse.parse(sql)
    if not parsed:
        raise ValueError("Invalid SQL syntax")

    return True

def reformulate_sql(sql: str, error: str) -> str:
    prompt = REFORMULATION_PROMPT.format(
        sql=sql,
        error=error
    )

    response = llm.invoke(prompt)
    return extract_select_sql(
        response.content if isinstance(response.content, str) else str(response)
    )




# =========================
# GROUP BY Fix (Common Bug)
# =========================
def fix_group_by_for_counts(sql: str) -> str:
    sql_lower = sql.lower()

    if "count(o.orderid)" in sql_lower and "group by" in sql_lower:
        sql = sql.replace(", o.OrderID", "")
        sql = sql.replace("o.OrderID,", "")

    return sql


# =========================
# Error Handler
# =========================
def handle_sql_error(error, question):
    return {
        "error": str(error),
        "question": question,
        "suggestion": "The database query failed due to an internal SQL generation error. The system is being improved to handle this case."
    }

def fix_group_by_safe(sql: str) -> str:
    """
    Safely fix GROUP BY by removing aggregated columns
    without corrupting ORDER BY / LIMIT clauses.
    """

    sql_original = sql

    # Split ORDER BY / LIMIT (preserve them)
    tail_match = re.search(r"(ORDER BY|LIMIT)\s+.+$", sql, re.IGNORECASE | re.DOTALL)
    tail = tail_match.group(0) if tail_match else ""
    sql_head = sql[:tail_match.start()] if tail_match else sql

    # Extract GROUP BY
    group_match = re.search(
        r"GROUP BY\s+(.+)$",
        sql_head,
        re.IGNORECASE | re.DOTALL
    )

    if not group_match:
        return sql_original

    group_clause = group_match.group(1)

    # Find aggregated expressions
    aggregates = re.findall(
        r"(SUM|COUNT|AVG|MIN|MAX)\s*\((.*?)\)",
        sql,
        re.IGNORECASE
    )

    aggregated_cols = set()
    for _, expr in aggregates:
        parts = re.split(r"\*|\+|\-|\s+", expr)
        for p in parts:
            if "." in p:
                aggregated_cols.add(p.lower())

    # Clean GROUP BY columns
    group_cols = [c.strip() for c in group_clause.split(",")]

    safe_cols = [
        c for c in group_cols
        if not any(agg in c.lower() for agg in aggregated_cols)
    ]

    if not safe_cols:
        return sql_original

    # Rebuild SQL cleanly
    sql_fixed = re.sub(
        r"GROUP BY\s+(.+)$",
        f"GROUP BY {', '.join(safe_cols)}",
        sql_head,
        flags=re.IGNORECASE | re.DOTALL
    )

    return sql_fixed + ("\n" + tail if tail else "")

# =========================
# 🔥 MAIN SQL AGENT TOOL
# =========================
def run_sql_agent(question: str) -> dict:
    try:

        schema = db.get_table_info()
        lovs = extract_lovs()

        prompt = build_prompt(schema, lovs, question)
        response = llm.invoke(prompt)

        sql = extract_select_sql(response.content)
        sql = fix_sql_identifiers(sql)
        sql = fix_group_by_safe(sql)
        validate_sql(sql)

        logger = get_logger("SQL_AGENT")

        logger.info("Generating SQL")

        logger.info(f"Generated SQL:\n{sql}")

        logger.info("Executing SQL")


        try:

            result = db.run(sql)
            return {
                "agent": "sql",
                "sql": sql,
                "result": result
            }

        except Exception as exec_error:
            # 🔁 One reformulation attempt
            logger.error(f"SQL execution failed: {exec_error}")
            repaired_sql = reformulate_sql(sql, str(exec_error))
            repaired_sql = fix_sql_identifiers(repaired_sql)
            repaired_sql = fix_group_by_safe(repaired_sql)
            validate_sql(repaired_sql)
            logger.warning("Attempting SQL reformulation")

            result = db.run(repaired_sql)

            return {
                "agent": "sql",
                "sql": repaired_sql,
                "result": result,
                "note": "SQL auto-reformulated after execution error"
            }

    except Exception as e:
        return handle_sql_error(e, question)

