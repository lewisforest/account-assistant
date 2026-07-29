"""
[底层数据] 现金流数据采集入口
  1. parse_and_save_text_entry   —— 自然语言记账（本地 LLM 解析）
  2. import_financial_file       —— 支付宝/微信 账单批量导入（CSV / Excel）
"""
import json
import re
import csv
from datetime import datetime

import pandas as pd
import requests

from config import LLM_API_URL, LLM_MODEL, LLM_TIMEOUT_SHORT, CSV_ENCODINGS, CATEGORY_MAP, DEFAULT_CATEGORY
from db_engine import insert_transaction, bulk_insert_transactions, make_fingerprint
import classifier


# ======================================================================
# 1. 自然语言记账（LLM 解析）
# ======================================================================
def normalize_category(raw_category):
    """把各种原始分类归一化成统一口径，找不到映射就原样返回"""
    if not raw_category:
        return DEFAULT_CATEGORY
    key = str(raw_category).strip()
    return CATEGORY_MAP.get(key, key)


def _call_llm(prompt, temperature=0.1, timeout=LLM_TIMEOUT_SHORT):
    """
    统一的 LLM 调用封装，带错误处理。
    适配 Ollama 原生接口: POST /api/generate

    关键点：使用 stream=True 边生成边接收。
    非流式模式下 requests 必须等模型完全生成完才收到数据，
    一旦总生成时间较长（复杂 prompt / 长输出）极易触发 read timeout；
    流式模式下只要 token 之间的间隔不超过 timeout，无论总耗时多久都不会超时。
    """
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
            raise RuntimeError(f"Ollama 返回错误: {obj['error']}")
        chunks.append(obj.get("response", ""))
        if obj.get("done"):
            break

    content = "".join(chunks).strip()
    # 去除可能的 markdown 代码块包裹
    if content.startswith("```"):
        content = re.sub(r"^```(json)?", "", content).strip()
        content = re.sub(r"```$", "", content).strip()
    return content


def parse_and_save_text_entry(user_input):
    """【底层数据处理】利用本地 LLM 提取自然语言并转化为结构化现金流数据"""
    prompt = f"""你是一个家庭财务助手。请将用户的描述解析为格式严格的 JSON 对象（不要包含任何 markdown 符号，不要输出多余文字）：
"{user_input}"

输出格式要求：
{{
    "type": "支出" 或 "收入",
    "category": "消费/收入分类（如：餐饮、交通、育儿、投资、工资等）",
    "amount": 数值,
    "description": "简短备注（包含上下文/原因）"
}}
"""
    try:
        content = _call_llm(prompt)
        data = json.loads(content)

        if data.get("type") not in ("支出", "收入"):
            raise ValueError(f"LLM 返回的 type 字段非法: {data.get('type')}")

        amount = float(data["amount"])
        category = normalize_category(data.get("category", DEFAULT_CATEGORY))
        description = str(data.get("description", "")).strip()
        today = datetime.now().strftime("%Y-%m-%d")

        # 手动记账只做免费的规则匹配，不为单条记录额外触发LLM批量分类调用（保持记账手感流畅）
        rule_category, rule_sub = classifier.rule_classify(description)
        sub_category = rule_sub or category
        entity = classifier.normalize_entity(description)

        rowcount = insert_transaction(
            today, data["type"], category, amount, description,
            source="manual", raw_category=data.get("category"),
            sub_category=sub_category, entity=entity,
        )
        if rowcount == 0:
            print("⚠️ 该记录与已有记录重复，已跳过。")
            return None

        return {
            "type": data["type"],
            "category": category,
            "amount": amount,
            "description": description,
        }
    except requests.exceptions.RequestException as e:
        print(f"❌ 无法连接本地 LLM 服务 ({LLM_API_URL})，请确认服务已启动: {e}")
        return None
    except (KeyError, ValueError, json.JSONDecodeError) as e:
        print(f"❌ LLM 返回内容解析失败: {e}")
        return None
    except Exception as e:
        print(f"❌ 数据解析或写入错误: {e}")
        return None


# ======================================================================
# 2. 账单文件导入（支付宝 / 微信，CSV / Excel 通用）
# ======================================================================
def _clean_amount(val):
    """清理金额字段：去掉 ¥、千分位逗号、空格"""
    if val is None:
        return None
    s = str(val).replace("¥", "").replace(",", "").replace("，", "").strip()
    if s in ("", "nan", "None", "/"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _clean_date(val):
    """从各种日期时间格式中提取 YYYY-MM-DD"""
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    # 常见格式: 2024-01-01 12:00:00 / 2024/01/01 / 2024年01月01日
    s = s.split(" ")[0]
    s = s.replace("/", "-").replace(".", "-")
    m = re.match(r"(\d{4})年(\d{1,2})月(\d{1,2})日", s)
    if m:
        s = f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    try:
        dt = datetime.strptime(s, "%Y-%m-%d")
        return dt.strftime("%Y-%m-%d")  # 强制重新格式化，保证 YYYY-MM-DD 定长补零
    except ValueError:
        return None


def _read_csv_text_lines(file_path):
    """按候选编码尝试把 CSV 读成纯文本行列表"""
    last_err = None
    for enc in CSV_ENCODINGS:
        try:
            with open(file_path, encoding=enc) as f:
                return f.readlines()
        except (UnicodeDecodeError, UnicodeError) as e:
            last_err = e
            continue
    raise ValueError(f"无法用 {CSV_ENCODINGS} 任一编码读取文件: {last_err}")


def _locate_header_and_build_df(file_path, header_keyword):
    """
    动态定位表头行（支付宝/微信账单文件前面通常有若干行说明文字，
    结尾也常有"共X笔记录"这类字段数不一致的页脚），找到包含 header_keyword
    的那一行作为列名，返回真正的数据 DataFrame。

    关键点：判断"脏行"的基准是【表头行本身的字段数】，而不是文件第一行
    （文件第一行通常是说明文字，只有1个字段，如果拿它当基准，会连真正的
    表头和数据行一起被误判为"脏行"全部丢弃——这是本函数早期版本踩过的坑）。
    """
    lower = file_path.lower()

    if lower.endswith((".xlsx", ".xls")):
        raw = pd.read_excel(file_path, header=None, dtype=str)
        rows = [raw.iloc[i].tolist() for i in range(len(raw))]
    else:
        lines = _read_csv_text_lines(file_path)
        rows = list(csv.reader(lines))

    header_row_idx = None
    header_field_count = None
    for i, fields in enumerate(rows):
        if any(header_keyword in str(f) for f in fields):
            header_row_idx = i
            header_field_count = len(fields)
            break

    if header_row_idx is None:
        raise ValueError(f"未能在文件中定位到表头行（关键字：'{header_keyword}'），请检查文件格式是否为标准导出账单。")

    columns = [str(c).strip() for c in rows[header_row_idx]]

    data_rows = []
    skipped_malformed = 0
    for fields in rows[header_row_idx + 1:]:
        # 跳过全空行
        if all(str(f).strip() in ("", "nan") for f in fields):
            continue
        # 字段数与表头对不上的行（常见于文件末尾"共X笔记录"这类页脚），跳过而不报错
        if len(fields) != header_field_count:
            skipped_malformed += 1
            continue
        data_rows.append(fields)

    if skipped_malformed:
        print(f"ℹ️ 已自动跳过 {skipped_malformed} 行字段数异常的说明/页脚行")

    df = pd.DataFrame(data_rows, columns=columns)
    return df


def _get_col(row, *candidates, default=""):
    """按候选列名依次尝试取值，兼容不同版本账单的列名差异"""
    for c in candidates:
        if c in row and pd.notna(row[c]) and str(row[c]).strip() != "":
            return row[c]
    return default


def _import_generic(file_path, source, header_keyword, field_map):
    """
    通用导入逻辑
    field_map: {
        'type_cols': [...],       # 收/支 列的候选名
        'date_cols': [...],
        'amount_cols': [...],
        'category_cols': [...],
        'counterparty_cols': [...],
        'item_cols': [...],
    }
    """
    df = _locate_header_and_build_df(file_path, header_keyword)

    # 第一遍：先做基础清洗（日期/金额/大类），暂不分类子分类，收集原始行
    raw_rows = []
    skipped_dirty = 0
    skipped_non_flow = 0

    for _, row in df.iterrows():
        trans_type = str(_get_col(row, *field_map["type_cols"])).strip()
        if trans_type not in ("收入", "支出"):
            skipped_non_flow += 1  # 例如"不计收支"的转账、退款等
            continue

        amount = _clean_amount(_get_col(row, *field_map["amount_cols"]))
        date_str = _clean_date(_get_col(row, *field_map["date_cols"]))

        if amount is None or date_str is None:
            skipped_dirty += 1
            continue

        raw_category = str(_get_col(row, *field_map["category_cols"], default=DEFAULT_CATEGORY)).strip()
        category = normalize_category(raw_category)

        counterparty = str(_get_col(row, *field_map["counterparty_cols"])).strip()
        item = str(_get_col(row, *field_map["item_cols"])).strip()
        description = f"{counterparty} - {item}".strip(" -")

        raw_rows.append({
            "date": date_str, "type": trans_type, "category": category,
            "raw_category": raw_category, "amount": amount, "description": description,
        })

    # 第二遍：对本批次去重后的 description 统一跑一次分类流水线
    # （规则匹配 -> 查缓存 -> 剩余未知商户打包批量问LLM），而不是逐行调用
    unique_descriptions = [r["description"] for r in raw_rows]
    category_lookup = {r["description"]: r["category"] for r in raw_rows}
    print(f"🔎 正在对本批次 {len(raw_rows)} 条流水做子分类（去重后约 "
          f"{len(set(unique_descriptions))} 个不同商户/描述）...")
    classification_map = classifier.classify_batch(
        unique_descriptions,
        fallback_category_for=lambda text: category_lookup.get(text, DEFAULT_CATEGORY),
    )

    records = []
    for r in raw_rows:
        sub_category_info = classification_map.get(r["description"])
        if sub_category_info:
            _, sub_category, entity = sub_category_info
        else:
            sub_category, entity = r["category"], classifier.normalize_entity(r["description"])

        fingerprint = make_fingerprint(r["date"], r["amount"], r["description"], source)
        records.append((
            r["date"], r["type"], r["category"], sub_category, entity,
            r["raw_category"], r["amount"], r["description"], source, fingerprint,
        ))

    inserted = bulk_insert_transactions(records)
    duplicate = len(records) - inserted

    print(f"✅ [{source}] 解析到有效流水 {len(records)} 条，其中新增 {inserted} 条，"
          f"重复跳过 {duplicate} 条，脏数据跳过 {skipped_dirty} 条，非收支记录跳过 {skipped_non_flow} 条。")
    return inserted


def import_alipay_file(file_path):
    """导入支付宝账单（CSV 或 Excel）"""
    field_map = {
        "type_cols": ["收/支"],
        "date_cols": ["交易创建时间", "交易时间", "付款时间"],
        "amount_cols": ["金额", "金额（元）", "金额(元)"],
        "category_cols": ["交易分类"],
        "counterparty_cols": ["交易对方"],
        "item_cols": ["商品说明", "商品名称"],
    }
    return _import_generic(file_path, source="alipay", header_keyword="收/支", field_map=field_map)


def import_wechat_file(file_path):
    """导入微信账单（CSV 或 Excel）"""
    field_map = {
        "type_cols": ["收/支"],
        "date_cols": ["交易时间"],
        "amount_cols": ["金额(元)", "金额（元）", "金额"],
        "category_cols": ["交易类型", "当前状态"],
        "counterparty_cols": ["交易对方"],
        "item_cols": ["商品", "商品名称"],
    }
    return _import_generic(file_path, source="wechat", header_keyword="收/支", field_map=field_map)


def import_financial_file(file_path, platform=None):
    """
    统一导入入口。
    platform: 'alipay' / 'wechat'，不传则根据文件名自动猜测。
    """
    if platform is None:
        name = file_path.lower()
        if "alipay" in name or "支付宝" in file_path:
            platform = "alipay"
        elif "wechat" in name or "微信" in file_path or "weixin" in name:
            platform = "wechat"
        else:
            raise ValueError(
                "无法从文件名自动识别平台（未包含 'alipay'/'支付宝' 或 'wechat'/'微信'），"
                "请显式指定 platform 参数，例如 import_financial_file(path, platform='alipay')"
            )

    if platform == "alipay":
        return import_alipay_file(file_path)
    elif platform == "wechat":
        return import_wechat_file(file_path)
    else:
        raise ValueError(f"不支持的平台: {platform}，目前仅支持 'alipay' / 'wechat'")
