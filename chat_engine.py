"""
[交互层] 对话式财务问答引擎

设计思路（区别于 analytics_engine 的"一次性报告"模式）：
  报告模式：数据 -> 摘要 -> LLM 自由发挥点评（适合宏观诊断）
  问答模式：用户问题 -> LLM 生成只读 SQL -> 执行查询拿到真实数据 -> LLM 基于真实数据组织回答
            （适合"购物主要花在哪/什么时候"这类需要精确检索的问题，避免模型凭空编数据）

安全性：
  - 只允许生成/执行 SELECT 语句，包含任何写操作关键字直接拒绝
  - 用 SQLite 的只读 URI 模式打开连接，双重保险，即使 SQL 校验被绕过也无法写入
"""
import json
import re
import sqlite3

import requests

from config import LLM_API_URL, LLM_MODEL, LLM_TIMEOUT_LONG, DB_PATH

SCHEMA_DESCRIPTION = """表名: transactions
字段:
  id INTEGER            主键
  date TEXT             交易日期，格式 YYYY-MM-DD
  type TEXT             '支出' 或 '收入'
  category TEXT         归一化大类，如 餐饮/交通/购物/娱乐/教育/住房/投资/转账/其他
  sub_category TEXT     子分类（已在导入时清洗好，如 加油/地铁/打车/火车/机票/外卖/网购/红包 等）
                        !! 重要：问"细分XX类支出"这类问题时，优先用 GROUP BY sub_category，
                        !! 不要在 description 上拼接一堆 LIKE 关键词去猜测分类。
  entity TEXT           清洗后的商家/交易对方名称（已去除公司后缀等噪音）
  raw_category TEXT     平台原始分类（支付宝/微信原始类目），仅在追溯来源时使用
  amount REAL           金额（元）
  description TEXT      备注，通常是"交易对方 - 商品说明"，信息较杂，仅在 sub_category/entity
                        都无法满足需求时才作为兜底模糊匹配字段
  source TEXT           数据来源: manual / alipay / wechat
"""

FORBIDDEN_KEYWORDS = ("insert", "update", "delete", "drop", "alter",
                      "attach", "pragma", "create", "replace", "vacuum")

MAX_ROWS_TO_LLM = 50  # 查询结果超过这么多行只截取前N行喂给LLM，避免prompt过大


def _call_llm_stream(prompt, temperature=0.1, timeout=LLM_TIMEOUT_LONG):
    """流式调用本地 Ollama，返回完整文本（避免长生成触发read timeout，逻辑同ingestor._call_llm）"""
    res = requests.post(
        LLM_API_URL,
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": True,
            "options": {"temperature": temperature},
        },
        timeout=timeout,
        stream=True,
    )
    res.raise_for_status()

    chunks = []
    for line in res.iter_lines():
        if not line:
            continue
        obj = json.loads(line.decode("utf-8"))
        if "error" in obj:
            raise RuntimeError(obj["error"])
        chunks.append(obj.get("response", ""))
        if obj.get("done"):
            break

    content = "".join(chunks).strip()
    if content.startswith("```"):
        content = re.sub(r"^```(sql|json)?", "", content).strip()
        content = re.sub(r"```$", "", content).strip()
    return content


def _generate_sql(question, history):
    """把用户的自然语言问题转成只读 SQL"""
    history_text = ""
    if history:
        history_text = (
            "以下是最近几轮对话的问题和结论，用来帮你理解当前问题里的指代"
            "（例如用户说'9月'，可能指的是上一轮结论中提到的具体某年9月，而不是默认当前年份）：\n"
        )
        for h in history[-3:]:
            history_text += f"- 用户问: {h['question']}\n  上轮SQL: {h['sql']}\n  上轮结论: {h['answer']}\n"

    prompt = f"""你是一个 SQLite 查询生成器。数据库结构如下：
{SCHEMA_DESCRIPTION}
{history_text}
用户当前问题: "{question}"

请只输出一条合法的 SQLite SELECT 查询语句，用来回答这个问题，不要输出任何解释或markdown代码块。
要求：
- 只能是 SELECT 语句，绝不能包含任何写操作
- 如果问题里的时间指代不完整（如只说"9月"没说年份），优先参考上面历史结论中已经出现过的具体年份，而不是默认当前年份
- 涉及"最近"、"这个月"、"上个月"等模糊时间且历史中无更具体年份线索时，用 date('now','localtime') 或字符串比较合理换算
- 涉及"细分XX类支出"、"XX主要花在哪"这类问题，优先用 sub_category 或 entity 做 GROUP BY，
  不要对 description 拼接大量 LIKE 关键词去猜测分类
- 直接输出 SQL 本身，以分号结尾
"""
    sql = _call_llm_stream(prompt, temperature=0.0)
    return sql.strip().rstrip(";").strip()


def _is_safe_select(sql):
    lowered = sql.lower().strip()
    if not lowered.startswith("select"):
        return False
    return not any(re.search(rf"\b{kw}\b", lowered) for kw in FORBIDDEN_KEYWORDS)


def _execute_readonly_sql(sql):
    """以只读 URI 模式执行 SQL，即使校验被绕过，物理上也无法写入数据库"""
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        cursor = conn.cursor()
        cursor.execute(sql)
        columns = [d[0] for d in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
        return columns, rows
    finally:
        conn.close()


def _answer_from_data(question, sql, columns, rows):
    """把真实查询结果交给 LLM，让它组织自然语言回答（而不是自由发挥）"""
    if not rows:
        data_text = "(查询结果为空，没有匹配的数据)"
    else:
        preview = rows[:MAX_ROWS_TO_LLM]
        lines = [", ".join(str(c) for c in columns)]
        lines += [", ".join(str(v) for v in row) for row in preview]
        data_text = "\n".join(lines)
        if len(rows) > MAX_ROWS_TO_LLM:
            data_text += f"\n... (共 {len(rows)} 行，仅展示前 {MAX_ROWS_TO_LLM} 行)"

    prompt = f"""你是家庭财务助手。用户问题："{question}"

系统执行了以下 SQL 查询真实数据库得到结果：
SQL: {sql}

查询结果（第一行是列名）：
{data_text}

请只根据上面的真实查询结果，用自然、口语化的中文回答用户的问题。
要求：
- 严禁编造数据中不存在的信息
- 如果数据支持，给出具体金额、占比或时间分布
- 回答简洁，2-5句话即可
"""
    return _call_llm_stream(prompt, temperature=0.2)


def ask(question, history=None):
    """
    对外主入口。
    返回: (answer: str, sql: str or None)
    """
    history = history or []

    try:
        sql = _generate_sql(question, history)
    except Exception as e:
        return f"❌ 生成查询失败: {e}", None

    if not _is_safe_select(sql):
        return f"⚠️ 生成的查询未通过安全校验，已拒绝执行：\n{sql}", sql

    try:
        columns, rows = _execute_readonly_sql(sql)
    except Exception as e:
        return f"❌ 执行查询失败（可能是SQL有误）: {e}\n生成的SQL: {sql}", sql

    try:
        answer = _answer_from_data(question, sql, columns, rows)
    except Exception as e:
        return f"❌ 根据数据生成回答失败: {e}", sql

    return answer, sql


def chat_loop(show_sql=True):
    """命令行交互式问答循环，支持多轮上下文"""
    print("\n💬 进入对话式财务问答（输入 q / 退出 结束）")
    print("   示例：'购物支出主要花在哪些商家？' '这个月餐饮花了多少？' '和上个月比呢？'\n")

    history = []
    while True:
        question = input("你: ").strip()
        if question.lower() in ("q", "quit", "exit", "退出"):
            print("已退出问答模式。\n")
            break
        if not question:
            continue

        answer, sql = ask(question, history)
        print(f"\n🤖 {answer}\n")

        if sql:
            if show_sql:
                print(f"   （依据查询: {sql}）\n")
            history.append({"question": question, "sql": sql, "answer": answer})
