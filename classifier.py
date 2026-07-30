"""
[数据清洗层] 两级分类流水线：规则匹配 -> 去重 -> LLM批量兜底 -> 持久化缓存

设计目标：解决"每次问细分品类都要手动枚举关键词"的断层问题。
在导入账单时就把 sub_category（子分类）和 entity（清洗后的商家名）打好，
以后查询时一条 GROUP BY sub_category 就能覆盖任何细分需求，不再依赖
聊天当轮临时拼接一堆 LIKE 关键词。

三级成本控制（从便宜到贵）：
  1. 规则层：命中 config.SUBCATEGORY_RULES 直接判定，零成本
  2. 缓存层：同一个商家/描述文本之前被规则或LLM分类过，直接查表复用
  3. LLM层：只有前两层都没命中的"新商户"才会被送去问模型，
            而且是把同一批未知文本去重后打包，一次调用分类几十个，
            而不是一行一行地问。
"""
import json
import re
from collections import Counter

import jieba
import requests

from config import (
    LLM_API_URL, LLM_MODEL,
    SUBCATEGORY_RULES, ENTITY_STRIP_SUFFIXES, DEFAULT_CATEGORY,
)
from db_engine import get_cached_classifications, upsert_classification_cache

LLM_BATCH_SIZE = 15  # 每次批量请求LLM分类的未知文本数量上限
                      # （原为40，实测本地小模型生成40条结构化JSON耗时容易失控，
                      #  调小批次能让单次生成时间更可控、更容易在合理时间内完成）


def normalize_entity(raw_text):
    """
    清洗商家名称：
    1. description 通常是 "交易对方 - 商品说明" 拼接而成，先取 '-' 前面的商户部分
    2. 再去除常见公司后缀，得到更简洁的 entity
    """
    if not raw_text:
        return ""
    name = str(raw_text).strip()
    # 只取分隔符前的商户名部分（若存在该分隔符）
    if " - " in name:
        name = name.split(" - ")[0].strip()
    for suffix in ENTITY_STRIP_SUFFIXES:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name.strip()


def rule_classify(text):
    """
    规则层：在文本中查找 SUBCATEGORY_RULES 命中的关键词。
    返回 (category, sub_category) 或 (None, None) 表示未命中。
    """
    if not text:
        return None, None
    for keywords, category, sub_category in SUBCATEGORY_RULES:
        for kw in keywords:
            if kw in text:
                return category, sub_category
    return None, None


def _cache_key(text):
    """缓存键归一化：去除多余空格，避免"壳牌 - 加油"和"壳牌-加油"被当成两个不同key"""
    return re.sub(r"\s+", " ", str(text).strip())


def suggest_rule_candidates(unknown_texts, top_n=15, min_freq=2):
    """
    对"规则层没命中、需要送去LLM"的文本做中文分词+词频统计，
    找出反复出现但还没被规则字典覆盖的高频词，方便你手动补充到
    config.SUBCATEGORY_RULES 里，长期降低需要调用LLM的比例。

    这不影响实际分类结果，只是一个辅助提示，打印在导入过程中。
    """
    if not unknown_texts:
        return []

    counter = Counter()
    for text in unknown_texts:
        # 去掉分隔符和常见停用符号，只保留有意义的词
        cleaned = re.sub(r"[-—_/\d]", " ", text)
        for word in jieba.lcut(cleaned):
            word = word.strip()
            if len(word) >= 2:  # 过滤单字和空白
                counter[word] += 1

    candidates = [(w, c) for w, c in counter.most_common(top_n) if c >= min_freq]
    return candidates


def _call_llm_batch_classify(unknown_texts, fallback_category="其他"):
    """
    把一批未知文本打包送去本地LLM分类，一次调用处理多条，降低调用次数。
    要求LLM返回JSON数组，每项对应一个输入文本的分类结果。
    """
    if not unknown_texts:
        return {}

    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(unknown_texts))
    prompt = f"""你是一个家庭财务分类助手。下面是 {len(unknown_texts)} 条交易描述文本，
请为每一条判断它的【大类】(category) 和【子分类】(sub_category)，以及清洗后的【商家名】(entity)。

大类请从以下范围里选（没有合适的就用"其他"）：
餐饮、交通、购物、娱乐、教育、住房、医疗、投资、转账、其他

子分类请用简短的具体词语（如：加油、地铁、打车、火车、机票、外卖、买菜、网购、数码、服饰、红包、还款等），
如果实在无法判断具体子分类，sub_category 可以和 category 相同。

交易描述列表：
{numbered}

请严格按以下JSON数组格式输出，不要输出markdown代码块，不要输出多余解释，
数组长度必须正好是 {len(unknown_texts)}，顺序与输入一一对应：
[
  {{"index": 0, "category": "...", "sub_category": "...", "entity": "..."}},
  {{"index": 1, "category": "...", "sub_category": "...", "entity": "..."}}
]
"""
    # 预估这批数据合理的输出token数上限：每条分类结果大约 25~35 token，
    # 给到 50/条 的宽松上限做安全边界，硬性防止模型生成失控/陷入重复循环无限拖长时间。
    max_tokens = 50 * len(unknown_texts) + 100

    res = requests.post(
        LLM_API_URL,
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": True,
            "format": "json",  # 强制Ollama用受限解码输出合法JSON，
                                # 避免模型夹带解释文字/markdown导致输出变长、变慢、变得难解析
            "options": {
                "temperature": 0.1,
                "num_predict": max_tokens,  # 硬性上限：generation超过这个token数直接截断停止
            },
        },
        timeout=60,  # 流式模式下这是"两个token间最长静默秒数"的探测阈值，不是总耗时预算，
                     # 用固定值即可，不需要跟着批次大小换算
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
        content = re.sub(r"^```(json)?", "", content).strip()
        content = re.sub(r"```$", "", content).strip()

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        # 模型偶尔会输出格式不完全规范的JSON，尝试提取数组片段兜底解析一次
        match = re.search(r"\[.*\]", content, re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))

    result = {}
    for item in parsed:
        idx = item.get("index")
        if idx is None or not (0 <= idx < len(unknown_texts)):
            continue
        text = unknown_texts[idx]
        category = item.get("category") or fallback_category
        sub_category = item.get("sub_category") or category
        entity = item.get("entity") or normalize_entity(text)
        result[text] = (category, sub_category, entity)

    return result


def classify_batch(texts, fallback_category_for=None):
    """
    主入口：对一批文本做分类，返回 {text: (category, sub_category, entity)}

    texts: 需要分类的原始文本列表（通常传 description，可能有重复）
    fallback_category_for: 可选函数 text -> 已知的大类（比如账单自带的 category 字段），
                            用于规则和LLM都无法判断子分类时的兜底大类

    处理顺序：去重 -> 规则匹配 -> 查缓存 -> 剩余的批量丢给LLM -> 结果写回缓存
    """
    unique_texts = list(dict.fromkeys(t for t in texts if t))  # 去重，保留顺序
    if not unique_texts:
        return {}

    results = {}
    still_unknown = []

    # 第一级：规则匹配
    for text in unique_texts:
        category, sub_category = rule_classify(text)
        if category:
            entity = normalize_entity(text)
            results[text] = (category, sub_category, entity)
        else:
            still_unknown.append(text)

    # 第二级：查持久化缓存（可能是之前某次LLM分类过的相同文本）
    if still_unknown:
        cache_keys = {_cache_key(t): t for t in still_unknown}
        cached = get_cached_classifications(list(cache_keys.keys()))
        remaining = []
        for text in still_unknown:
            key = _cache_key(text)
            if key in cached:
                results[text] = cached[key]
            else:
                remaining.append(text)
        still_unknown = remaining

    # 规则命中的先写入缓存（这部分零成本，立刻持久化，不用等LLM）
    rule_cache_entries = []
    for text in unique_texts:
        if text not in still_unknown and text in results:
            category, sub_category, entity = results[text]
            rule_cache_entries.append((_cache_key(text), category, sub_category, entity, "rule"))
    if rule_cache_entries:
        upsert_classification_cache(rule_cache_entries)

    # 第三级：剩余的未知文本才真正调用LLM，按批次分组，减少调用次数
    if still_unknown:
        candidates = suggest_rule_candidates(still_unknown)
        if candidates:
            hint = ", ".join(f"{w}(×{c})" for w, c in candidates)
            print(f"💡 提示：以下高频词多次出现但规则字典未覆盖，可考虑加入 config.SUBCATEGORY_RULES："
                  f"\n   {hint}")

        total_batches = (len(still_unknown) + LLM_BATCH_SIZE - 1) // LLM_BATCH_SIZE
        print(f"🤖 共 {len(still_unknown)} 个未知商户需要询问本地LLM，"
              f"将分 {total_batches} 批处理（每批最多{LLM_BATCH_SIZE}个），本地模型推理可能较慢，请耐心等待...")

    for batch_no, i in enumerate(range(0, len(still_unknown), LLM_BATCH_SIZE), start=1):
        batch = still_unknown[i:i + LLM_BATCH_SIZE]
        print(f"   ⏳ 正在处理第 {batch_no}/{total_batches} 批（{len(batch)}个商户）...", flush=True)
        try:
            llm_results = _call_llm_batch_classify(batch)
        except Exception as e:
            print(f"   ⚠️ 第 {batch_no}/{total_batches} 批调用LLM失败（{len(batch)}条降级为'其他'）: {e}")
            llm_results = {}

        batch_cache_entries = []
        for text in batch:
            if text in llm_results:
                category, sub_category, entity = llm_results[text]
            else:
                fallback = fallback_category_for(text) if fallback_category_for else DEFAULT_CATEGORY
                category, sub_category, entity = fallback, fallback, normalize_entity(text)
            results[text] = (category, sub_category, entity)
            batch_cache_entries.append((_cache_key(text), category, sub_category, entity, "llm"))

        # 关键：每批处理完立刻写入缓存表，而不是等全部批次跑完才一起写。
        # 这样即使中途中断（Ctrl+C / 程序崩溃 / 网络问题），已完成批次的分类结果也不会丢失，
        # 下次重新导入时这些商户会直接命中缓存，不用重新问LLM。
        if batch_cache_entries:
            upsert_classification_cache(batch_cache_entries)
        print(f"   ✅ 第 {batch_no}/{total_batches} 批完成，已写入缓存。")

    return results
