"""
[一次性迁移脚本] 给已导入的历史流水回填 sub_category / entity 字段
（适用于：升级到分类流水线功能之前就已经导入过账单的用户）

用法：
    python3 backfill_subcategory.py

同样会先备份数据库，走"规则匹配 -> 缓存 -> LLM批量兜底"的两级分类流水线，
本质上和导入新账单时的分类逻辑完全一致，只是数据源变成了数据库里已有的行，
而不是刚解析出来的CSV/Excel行。
"""
import shutil

from config import DB_PATH
from db_engine import get_connection
import classifier


def main():
    backup_path = f"{DB_PATH}.bak2"
    shutil.copy(DB_PATH, backup_path)
    print(f"已备份原数据库到: {backup_path}")

    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, description, category FROM transactions "
            "WHERE sub_category IS NULL OR sub_category = ''"
        )
        rows = cursor.fetchall()

        if not rows:
            print("✅ 没有需要回填的记录，所有数据都已经有子分类。")
            return

        descriptions = [r[1] for r in rows]
        category_lookup = {r[1]: r[2] for r in rows}

        print(f"🔎 共 {len(rows)} 条记录待分类，去重后约 {len(set(descriptions))} 个不同商户/描述...")
        classification_map = classifier.classify_batch(
            descriptions,
            fallback_category_for=lambda text: category_lookup.get(text, "其他"),
        )

        updated = 0
        for row_id, description, category in rows:
            info = classification_map.get(description)
            if info:
                _, sub_category, entity = info
            else:
                sub_category, entity = category, classifier.normalize_entity(description)

            cursor.execute(
                "UPDATE transactions SET sub_category = ?, entity = ? WHERE id = ?",
                (sub_category, entity, row_id),
            )
            updated += 1

        print(f"\n✅ 回填完成：共更新 {updated} 条记录。")


if __name__ == "__main__":
    main()
