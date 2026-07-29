"""
[底层数据] SQLite 数据库初始化与基础 CRUD
"""
import sqlite3
import hashlib
from contextlib import contextmanager
from config import DB_PATH


@contextmanager
def get_connection():
    """统一的连接上下文管理器，自动处理 commit / close"""
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """初始化现金流底层数据表"""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,          -- 交易日期 YYYY-MM-DD
                type TEXT NOT NULL,          -- '支出' 或 '收入'
                category TEXT,               -- '餐饮', '交通', '育儿', '投资' 等（已归一化的大类）
                sub_category TEXT,           -- 子分类，如 '加油', '地铁', '打车', '火车'（供LLM查询时直接GROUP BY）
                entity TEXT,                 -- 清洗后的商家/交易对方名称
                raw_category TEXT,           -- 平台原始分类，便于溯源
                amount REAL NOT NULL,
                description TEXT,
                source TEXT DEFAULT 'manual',-- 数据来源: manual / alipay / wechat
                fingerprint TEXT UNIQUE,     -- 去重指纹（同一笔交易只入库一次）
                created_at TEXT DEFAULT (datetime('now', 'localtime'))
            )
        ''')
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_transactions_date ON transactions(date)
        ''')
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_transactions_category ON transactions(category)
        ''')
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_transactions_subcategory ON transactions(sub_category)
        ''')

        # 分类缓存表：同一个商家/描述文本只需要分类一次（规则命中或LLM分类过一次），
        # 以后无论哪次导入、哪一行遇到同样的文本，都直接查表复用，不再重复调用LLM。
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS classification_cache (
                cache_key TEXT PRIMARY KEY,   -- 归一化后的描述/商家文本
                category TEXT,
                sub_category TEXT,
                entity TEXT,
                classified_by TEXT,           -- 'rule' 或 'llm'，便于排查
                created_at TEXT DEFAULT (datetime('now', 'localtime'))
            )
        ''')

        # 对已存在的旧数据库做兼容：如果表已存在但缺少新列，自动补列
        cursor.execute("PRAGMA table_info(transactions)")
        existing_cols = {row[1] for row in cursor.fetchall()}
        if "sub_category" not in existing_cols:
            cursor.execute("ALTER TABLE transactions ADD COLUMN sub_category TEXT")
        if "entity" not in existing_cols:
            cursor.execute("ALTER TABLE transactions ADD COLUMN entity TEXT")


def make_fingerprint(date_str, amount, description, source):
    """生成交易指纹，用于去重（同一天/同一金额/同一备注/同一来源视为重复）"""
    raw = f"{date_str}|{amount}|{description}|{source}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def insert_transaction(date_str, trans_type, category, amount, description,
                        source="manual", raw_category=None,
                        sub_category=None, entity=None):
    """单条插入（主要给自然语言记账用）"""
    fingerprint = make_fingerprint(date_str, amount, description, source)
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute('''
            INSERT OR IGNORE INTO transactions
            (date, type, category, sub_category, entity, raw_category, amount, description, source, fingerprint)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (date_str, trans_type, category, sub_category, entity, raw_category or category,
              amount, description, source, fingerprint))
        return cursor.rowcount  # 1 = 新增成功, 0 = 重复被忽略


def bulk_insert_transactions(records):
    """
    批量插入（导入账单用）
    records: list of tuples
      (date, type, category, sub_category, entity, raw_category, amount, description, source, fingerprint)
    返回实际新增的行数
    """
    if not records:
        return 0
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.executemany('''
            INSERT OR IGNORE INTO transactions
            (date, type, category, sub_category, entity, raw_category, amount, description, source, fingerprint)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', records)
        return cursor.rowcount


def get_cached_classifications(cache_keys):
    """批量查询分类缓存，返回 {cache_key: (category, sub_category, entity)}"""
    if not cache_keys:
        return {}
    with get_connection() as conn:
        cursor = conn.cursor()
        placeholders = ",".join("?" * len(cache_keys))
        cursor.execute(
            f"SELECT cache_key, category, sub_category, entity FROM classification_cache "
            f"WHERE cache_key IN ({placeholders})",
            list(cache_keys),
        )
        return {row[0]: (row[1], row[2], row[3]) for row in cursor.fetchall()}


def upsert_classification_cache(entries):
    """
    批量写入/更新分类缓存
    entries: list of tuples (cache_key, category, sub_category, entity, classified_by)
    """
    if not entries:
        return
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.executemany('''
            INSERT INTO classification_cache (cache_key, category, sub_category, entity, classified_by)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                category = excluded.category,
                sub_category = excluded.sub_category,
                entity = excluded.entity,
                classified_by = excluded.classified_by
        ''', entries)


def delete_transaction(trans_id):
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute('DELETE FROM transactions WHERE id = ?', (trans_id,))
        return cursor.rowcount


def count_transactions():
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT COUNT(*) FROM transactions')
        return cursor.fetchone()[0]
