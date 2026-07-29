"""
[数据挖掘] 汇总统计与本地 LLM 管理会计决策引擎
"""
import json

import pandas as pd
import requests

from config import LLM_API_URL, LLM_MODEL, LLM_TIMEOUT_LONG
from db_engine import get_connection


def get_cashflow_dataframe():
    """【挖掘层-数据预处理】提取底层数据为 DataFrame"""
    with get_connection() as conn:
        df = pd.read_sql_query(
            "SELECT date, type, category, amount, description, source "
            "FROM transactions ORDER BY date",
            conn,
        )
    return df


def get_summary(df=None):
    """按 type + category 汇总，返回 DataFrame（供命令行展示/前端表格使用）"""
    if df is None:
        df = get_cashflow_dataframe()
    if df.empty:
        return df
    return df.groupby(["type", "category"])["amount"].sum().reset_index().sort_values(
        ["type", "amount"], ascending=[True, False]
    )


def _build_llm_context(df, top_n=15):
    """
    【挖掘层-数据压缩】把全量流水压缩为「月度分类汇总 + 大额支出明细」，
    避免原始流水过大超出本地模型上下文窗口 / 拖慢推理。
    """
    df = df.copy()
    df["month"] = df["date"].str[:7]

    monthly_summary = (
        df.groupby(["month", "type", "category"])["amount"]
        .sum()
        .reset_index()
        .sort_values(["month", "type"])
    )

    top_expenses = (
        df[df["type"] == "支出"]
        .nlargest(top_n, "amount")[["date", "category", "amount", "description"]]
    )

    overall = (
        df.groupby("type")["amount"].sum().to_dict()
    )

    return (
        monthly_summary.to_csv(index=False),
        top_expenses.to_csv(index=False),
        overall,
    )


def generate_management_accounting_report(top_n=15):
    """【挖掘层-决策引擎】管理会计 ROI 与结构化洞察"""
    df = get_cashflow_dataframe()
    if df.empty:
        return "⚠️ 当前无足够的底层现金流数据，请先记账或导入账单。"

    monthly_csv, top_expenses_csv, overall = _build_llm_context(df, top_n=top_n)
    total_income = overall.get("收入", 0.0)
    total_expense = overall.get("支出", 0.0)

    prompt = f"""你是一位精通家庭资产与个人财务的管理会计专家（CIMA 视角）。

【总体概况】
累计总收入：{total_income:.2f} 元
累计总支出：{total_expense:.2f} 元
结余：{(total_income - total_expense):.2f} 元

【月度分类汇总】（月份, 收支类型, 分类, 金额合计）
```csv
{monthly_csv}
```

【近期最大额的 {top_n} 笔支出明细】
```csv
{top_expenses_csv}
```

请基于管理会计原则（关注投入产出比 ROI、边际效益、沉没成本、机会成本），进行数据挖掘并输出一份【家庭管理会计决策报告】，包含以下三部分：

1. ⚠️ 低效/溢价/不划算开支：挖掘隐性浪费，指出哪些开支类别或大额支出 ROI 极低。
2. 🚀 高回报/建议增加的投入：哪些开支提升了人力资本、健康或长期效率，值得继续或加大投入。
3. 💡 结构优化指南：给出 2-3 条具体的、可量化的优化方案（如"XX类支出建议压缩至月收入的X%以内"）。

语言请保持专业、客观且直接，不要使用免责声明式的空话。
"""
    print("🧠 管理会计引擎正在分析底层数据，进行高阶挖掘...\n")
    try:
        # 适配 Ollama 原生接口: POST /api/generate，使用 stream=True 边生成边接收
        # 非流式模式下必须等模型完全生成完才收到数据，报告篇幅长、耗时不确定，
        # 极易触发 read timeout；流式模式下只要 token 间隔不超过 timeout 就不会超时。
        res = requests.post(
            LLM_API_URL,
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": True,
                "options": {"temperature": 0.3},
            },
            timeout=LLM_TIMEOUT_LONG,
            stream=True,
        )
        res.raise_for_status()

        chunks = []
        for line in res.iter_lines():
            if not line:
                continue
            obj = json.loads(line.decode("utf-8"))
            if "error" in obj:
                return f"❌ Ollama 返回错误: {obj['error']}"
            piece = obj.get("response", "")
            chunks.append(piece)
            if obj.get("done"):
                break

        return "".join(chunks).strip()
    except requests.exceptions.RequestException as e:
        return f"❌ 无法连接本地 LLM 服务 ({LLM_API_URL})，请确认服务已启动: {e}"
    except (KeyError, IndexError) as e:
        return f"❌ LLM 响应格式异常: {e}"
    except Exception as e:
        return f"❌ 报告生成失败: {e}"
