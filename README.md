# 📊 Privacy-First Family Management Accounting Engine
**隐私优先·家庭管理会计与手工记账数据挖掘引擎**

A dual-mode personal cashflow & management accounting toolkit:
1. **Zero-Upload Web App (GitHub Pages):** 100% client-side in-browser parsing, rule-based categorization, instant CIMA-style diagnostic reporting, and prompt compression for external LLMs. **Ephemeral by design — nothing is ever uploaded to any server.**
2. **Local Full-Stack Python Engine:** SQLite ledger storage, two-tier rule + local Ollama LLM batch classification with caching, Text-to-SQL natural language querying, and CIMA management accounting report generation.

---

## 🌐 Live Web Version (Zero-Upload, Runs Locally in Browser RAM)
- **Try Online:** `https://github.io`
- **Features:**
  - Quick manual entry & direct spreadsheet paste (Tab / CSV)
  - Local CSV / TXT statement parsing (auto-detects UTF-8 / GBK encoding and skips header/footer noise)
  - Instant CIMA-inspired cashflow health diagnosis & compressed prompt export

---

## 🐍 Local Python Full-Stack Setup (SQLite + Local Ollama)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Core Modules
- `config.py`: Category normalization maps (`CATEGORY_MAP`), keyword sub-category rules (`SUBCATEGORY_RULES`), and local LLM endpoint settings.
- `db_engine.py`: SQLite schema initialization, MD5 transaction deduplication, and classification cache.
- `ingestor.py`: WeChat / Alipay CSV & Excel statement parser plus natural language transaction entry.
- `classifier.py`: Three-tier classification pipeline (`Rule Matching -> Persistent Cache -> Batch Local LLM`).
- `analytics_engine.py`: Context compression (Monthly Summary + Top-N Outflows) & CIMA management accounting report generator.

---

## 📜 License & Privacy
Open-source for personal finance management and educational use. 

## 🤝 Collaboration & Contact
Open for data analysis, computational modeling, and custom tooling collaborations.

欢迎数据分析、算法建模及定制开发合作，如有需求请通过 **GitHub Issues** 联系作者。
