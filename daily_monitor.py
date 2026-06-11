import argparse
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "cleaned_data"
OUTPUT_FILE = BASE_DIR / "report_daily.md"


def pct(numerator, denominator):
    if denominator == 0:
        return "0.00%"
    return f"{numerator / denominator * 100:.2f}%"


def money(value):
    return f"¥{value:,.2f}"


def load_data():
    behavior = pd.read_csv(DATA_DIR / "user_behavior_cleaned.csv", encoding="utf-8-sig")
    orders = pd.read_csv(DATA_DIR / "order_details_cleaned.csv", encoding="utf-8-sig")
    refunds = pd.read_csv(DATA_DIR / "refund_records_cleaned.csv", encoding="utf-8-sig")

    behavior["访问时间"] = pd.to_datetime(behavior["访问时间"], errors="coerce")
    behavior["访问日期"] = behavior["访问时间"].dt.date
    behavior["是否加购"] = pd.to_numeric(behavior["是否加购"], errors="coerce").fillna(0).astype(int)
    behavior["是否下单"] = pd.to_numeric(behavior["是否下单"], errors="coerce").fillna(0).astype(int)
    behavior["是否支付"] = pd.to_numeric(behavior["是否支付"], errors="coerce").fillna(0).astype(int)
    behavior["是否退款"] = pd.to_numeric(behavior["是否退款"], errors="coerce").fillna(0).astype(int)
    behavior["支付金额"] = pd.to_numeric(behavior["支付金额"], errors="coerce").fillna(0)

    orders["支付时间"] = pd.to_datetime(orders["支付时间"], errors="coerce")
    refunds["退款时间"] = pd.to_datetime(refunds["退款时间"], errors="coerce")
    refunds["退款日期"] = refunds["退款时间"].dt.date
    refunds["退款金额"] = pd.to_numeric(refunds["退款金额"], errors="coerce").fillna(0)

    return behavior, orders, refunds


def build_daily_report(run_date):
    behavior, orders, refunds = load_data()
    yesterday = (run_date - timedelta(days=1)).date()
    start_7d = yesterday - timedelta(days=6)

    paid_yesterday = behavior[(behavior["访问日期"] == yesterday) & (behavior["是否支付"] == 1)]
    yesterday_paid_users = paid_yesterday["user_id"].nunique()
    yesterday_paid_amount = paid_yesterday["支付金额"].sum()

    refund_joined = refunds.merge(orders[["订单id", "user_id"]], on="订单id", how="left")
    refund_yesterday = refund_joined[refund_joined["退款日期"] == yesterday]
    yesterday_refund_users = refund_yesterday["user_id"].nunique()
    yesterday_refund_amount = refund_yesterday["退款金额"].sum()

    rows = []
    for i in range(7):
        day = start_7d + timedelta(days=i)
        day_data = behavior[behavior["访问日期"] == day]
        visits = len(day_data)
        carts = int(day_data["是否加购"].sum())
        orders_count = int(day_data["是否下单"].sum())
        pays = int(day_data["是否支付"].sum())
        completes = int(((day_data["是否支付"] == 1) & (day_data["是否退款"] == 0)).sum())
        rows.append({
            "日期": day.strftime("%Y-%m-%d"),
            "访问数": visits,
            "加购数": carts,
            "下单数": orders_count,
            "支付数": pays,
            "完成数": completes,
            "访问→加购": pct(carts, visits),
            "加购→下单": pct(orders_count, carts),
            "下单→支付": pct(pays, orders_count),
            "访问→支付": pct(pays, visits),
            "支付→完成": pct(completes, pays),
        })

    trend = pd.DataFrame(rows)

    md = [
        "# 电商日常监控报告",
        "",
        f"- 统计日期：{yesterday.strftime('%Y-%m-%d')}",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 昨日支付概览",
        "",
        f"- 昨日支付人数：{yesterday_paid_users:,}",
        f"- 昨日支付金额：{money(yesterday_paid_amount)}",
        "",
        "## 昨日退款概览",
        "",
        f"- 昨日退款人数：{yesterday_refund_users:,}",
        f"- 昨日退款金额：{money(yesterday_refund_amount)}",
        "",
        "## 近 7 日转化率趋势",
        "",
        trend.to_markdown(index=False),
        "",
        "## 说明",
        "",
        "- 支付人数按 `user_id` 去重统计，支付金额来自用户行为表中的 `支付金额`。",
        "- 退款人数通过退款表关联订单表后按 `user_id` 去重统计，退款金额来自退款记录表。",
        "- 近 7 日区间包含统计日期当天及向前 6 天。",
    ]

    OUTPUT_FILE.write_text("\n".join(md), encoding="utf-8")
    return OUTPUT_FILE


def main():
    parser = argparse.ArgumentParser(description="生成电商每日监控 Markdown 报告")
    parser.add_argument("--date", help="统计基准日期，格式 YYYY-MM-DD；默认使用今天，报告统计昨日")
    args = parser.parse_args()

    run_date = datetime.strptime(args.date, "%Y-%m-%d") if args.date else datetime.now()
    output = build_daily_report(run_date)
    print(f"日报已生成：{output}")


if __name__ == "__main__":
    main()
