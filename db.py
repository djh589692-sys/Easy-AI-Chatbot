import sqlite3
import uuid
from datetime import datetime

DB_PATH = "chat_history.db"


def get_conn():
    """获取数据库连接（同一线程内复用）"""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row  # 让查询结果可以用列名访问
    return conn


def init_db():
    """初始化数据库，创建表（程序启动时调用一次）"""
    with get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id       TEXT PRIMARY KEY,
                title    TEXT NOT NULL DEFAULT '新对话',
                summary  TEXT,
                model    TEXT,
                role     TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role       TEXT NOT NULL,   -- 'user' 或 'assistant'
                content    TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            );
        """)


# ────────────── Session（会话）操作 ──────────────

def create_session(model: str = "", role: str = "") -> str:
    """新建一个会话，返回会话 ID"""
    session_id = str(uuid.uuid4())
    now = datetime.now().isoformat()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO sessions (id, title, summary, model, role, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
            (session_id, "新对话", "", model, role, now, now),
        )
    return session_id


def list_sessions(limit: int = 30) -> list[dict]:
    """按更新时间倒序返回最近的会话列表"""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, title, summary, model, role, created_at, updated_at FROM sessions ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def rename_session(session_id: str, title: str):
    """重命名会话标题"""
    now = datetime.now().isoformat()
    with get_conn() as conn:
        conn.execute(
            "UPDATE sessions SET title=?, updated_at=? WHERE id=?",
            (title[:60], now, session_id),  # 标题最多60字符
        )


def update_session_summary(session_id: str, summary: str):
    """更新会话摘要"""
    now = datetime.now().isoformat()
    with get_conn() as conn:
        conn.execute(
            "UPDATE sessions SET summary=?, updated_at=? WHERE id=?",
            (summary[:200], now, session_id),  # 摘要最多200字符
        )


def delete_session(session_id: str):
    """删除会话及其所有消息"""
    with get_conn() as conn:
        conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))


def touch_session(session_id: str):
    """更新会话的 updated_at 时间戳"""
    now = datetime.now().isoformat()
    with get_conn() as conn:
        conn.execute(
            "UPDATE sessions SET updated_at=? WHERE id=?",
            (now, session_id),
        )


# ────────────── Message（消息）操作 ──────────────

def save_message(session_id: str, role: str, content: str):
    """保存一条消息到数据库"""
    now = datetime.now().isoformat()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, created_at) VALUES (?,?,?,?)",
            (session_id, role, content, now),
        )
    touch_session(session_id)


def load_messages(session_id: str) -> list[dict]:
    """加载某个会话的全部消息，按时间升序"""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id=? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def auto_title_from_first_message(session_id: str, user_message: str):
    """用第一条用户消息的前20字作为标题（如果还是默认标题）"""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT title FROM sessions WHERE id=?", (session_id,)
        ).fetchone()
    if row and row["title"] == "新对话":
        title = user_message.strip().replace("\n", " ")[:20]
        rename_session(session_id, title)


def search_sessions(keyword: str) -> list[dict]:
    """在所有消息里搜索关键词，返回匹配的会话列表"""
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT s.id, s.title, s.summary, s.updated_at
            FROM sessions s
            JOIN messages m ON m.session_id = s.id
            WHERE m.content LIKE ?
            ORDER BY s.updated_at DESC
            LIMIT 20
            """,
            (f"%{keyword}%",),
        ).fetchall()
    return [dict(r) for r in rows]
