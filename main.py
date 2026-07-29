"""
[统一入口] 命令行交互主程序
"""
import os

from db_engine import init_db, count_transactions
from ingestor import parse_and_save_text_entry, import_financial_file
from analytics_engine import get_cashflow_dataframe, get_summary, generate_management_accounting_report
from chat_engine import chat_loop
import backfill_subcategory


def print_menu():
    print("\n" + "=" * 44)
    print(" 🤖 智能家庭财务系统 (Smart Finance Agent)")
    print(f"    当前底层记录数: {count_transactions()} 条")
    print("=" * 44)
    print(" 1. 📥 [底层数据] 记账 (输入自然语言)")
    print(" 2. 📊 [底层数据] 查看底层现金流汇总")
    print(" 3. 🧠 [高阶分析] 运行管理会计挖掘诊断")
    print(" 4. 📂 [底层数据] 导入账单文件 (支付宝/微信, csv/xlsx)")
    print(" 5. 💬 [对话交互] 追问细节 (基于真实数据库查询)")
    print(" 6. 🔧 [维护工具] 回填历史数据的子分类 (老数据升级用)")
    print(" 7. 🚪 退出系统")
    print("=" * 44)


def handle_manual_entry():
    text = input("\n请输入消费/收入描述 (如: '打车花了50,为了赶早会'): ").strip()
    if not text:
        return
    data = parse_and_save_text_entry(text)
    if data:
        print(f"✅ 录入成功: [{data['type']}] {data['category']} - {data['amount']}元 ({data['description']})")


def handle_summary():
    df = get_cashflow_dataframe()
    if df.empty:
        print("\n暂无数据。")
        return

    summary = get_summary(df)
    print("\n--- 现金流汇总（按分类）---")
    print(summary.to_string(index=False))

    total_expense = df[df["type"] == "支出"]["amount"].sum()
    total_income = df[df["type"] == "收入"]["amount"].sum()
    print(f"\n累计总支出: {total_expense:.2f} 元")
    print(f"累计总收入: {total_income:.2f} 元")
    print(f"结          余: {(total_income - total_expense):.2f} 元")


def handle_report():
    report = generate_management_accounting_report()
    print("\n" + report)


def handle_import():
    path = input("\n请输入账单文件的完整路径 (.csv / .xlsx): ").strip().strip('"').strip("'")
    if not path:
        return
    if not os.path.exists(path):
        print(f"❌ 文件不存在: {path}")
        return

    platform = input("平台类型 [1] 支付宝  [2] 微信  [回车=自动识别]: ").strip()
    platform_map = {"1": "alipay", "2": "wechat", "": None}
    platform_val = platform_map.get(platform)

    try:
        import_financial_file(path, platform=platform_val)
    except Exception as e:
        print(f"❌ 导入失败: {e}")


def main():
    # 自动建立底层数据库
    init_db()

    actions = {
        "1": handle_manual_entry,
        "2": handle_summary,
        "3": handle_report,
        "4": handle_import,
        "5": chat_loop,
        "6": backfill_subcategory.main,
    }

    while True:
        print_menu()
        choice = input("请选择操作 (1-7): ").strip()

        if choice == "7":
            print("\n感谢使用，系统已退出。")
            break

        action = actions.get(choice)
        if action:
            action()
        else:
            print("⚠️ 无效选项，请输入 1-7。")


if __name__ == "__main__":
    main()
