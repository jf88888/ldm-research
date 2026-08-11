import psycopg2
from psycopg2.extras import RealDictCursor

DB_CONFIG = {
    "host": "localhost",
    "port": 5439,
    "dbname": "ldm_poc",
    "user": "ldm",
    "password": "ldm123",
}


def get_conn():
    return psycopg2.connect(**DB_CONFIG)


def fetch_all(conn, query, params=None):
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(query, params)
        return cur.fetchall()


def execute(conn, query, params=None):
    with conn.cursor() as cur:
        cur.execute(query, params)
    conn.commit()
