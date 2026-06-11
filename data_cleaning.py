import argparse
import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
MASTER_DIR = DATA_DIR / "master"
CLEANED_DIR = BASE_DIR / "cleaned_data"

MASTER_DIR.mkdir(parents=True, exist_ok=True)
CLEANED_DIR.mkdir(parents=True, exist_ok=True)


TABLES = {
    "user_behavior": {
        "base_file": DATA_DIR / "user_behavior.csv",
        "raw_pattern": "user_behavior*.csv",
        "master_file": MASTER_DIR / "user_behavior_master.csv",
        "cleaned_file": CLEANED_DIR / "user_behavior_cleaned.csv",
        "dedupe_keys": ["user_id", "访问时间", "浏览商品id"],
    },
    "order_details": {
        "base_file": DATA_DIR / "order_details.csv",
        "raw_pattern": "order_details*.csv",
        "master_file": MASTER_DIR / "order_details_master.csv",
        "cleaned_file": CLEANED_DIR / "order_details_cleaned.csv",
        "dedupe_keys": ["订单id"],
    },
    "refund_records": {
        "base_file": DATA_DIR / "refund_records.csv",
        "raw_pattern": "refund_records*.csv",
        "master_file": MASTER_DIR / "refund_records_master.csv",
        "cleaned_file": CLEANED_DIR / "refund_records_cleaned.csv",
        "dedupe_keys": ["退款单id"],
    },
}


def read_csv_if_exists(path):
    if path.exists():
        return pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    return None


def read_sources(name, rebuild=False):
    cfg = TABLES[name]
    frames = []

    master = read_csv_if_exists(cfg["master_file"])
    if master is not None and not rebuild:
        frames.append(master)
    else:
        base = read_csv_if_exists(cfg["base_file"])
        if base is not None:
            frames.append(base)

    if RAW_DIR.exists():
        for path in sorted(RAW_DIR.glob(cfg["raw_pattern"])):
            frame = read_csv_if_exists(path)
            if frame is not None:
                frames.append(frame)

    if not frames:
        raise FileNotFoundError(f"未找到 {name} 的数据源，请检查 data/ 或 data/raw/ 目录")

    return pd.concat(frames, ignore_index=True)


def normalize_flag(series):
    s = series.astype(str).str.strip().str.lower()
    mapping = {
        "1": 1,
        "是": 1,
        "true": 1,
        "yes": 1,
        "y": 1,
        "0": 0,
        "否": 0,
        "false": 0,
        "no": 0,
        "n": 0,
        "nan": 0,
        "none": 0,
        "": 0,
    }
    return s.map(mapping).fillna(0).astype(int)


def missing_count(df):
    result = {}
    for col in df.columns:
        text_blank = df[col].astype(str).str.strip().isin(["", "nan", "None"])
        result[col] = int((df[col].isna() | text_blank).sum())
    return result


def dedupe(df, keys):
    valid_keys = [key for key in keys if key in df.columns]
    before = len(df)
    if valid_keys:
        df = df.drop_duplicates(subset=valid_keys, keep="last")
    else:
        df = df.drop_duplicates(keep="last")
    return df, before - len(df)


def clean_behavior(df):
    required = ["user_id", "访问时间", "浏览商品id", "是否加购", "是否下单", "是否支付", "支付金额", "是否退款", "用户设备", "用户地区"]
    for col in required:
        if col not in df.columns:
            df[col] = ""

    df = df[required].copy()
    for col in ["是否加购", "是否下单", "是否支付", "是否退款"]:
        df[col] = normalize_flag(df[col])

    df["访问时间"] = pd.to_datetime(df["访问时间"], errors="coerce")
    df["支付金额"] = pd.to_numeric(df["支付金额"], errors="coerce").fillna(0).clip(lower=0).round(2)
    df["是否流失"] = ((df["是否加购"] == 1) & (df["是否下单"] == 0)).astype(int)
    df["用户行为状态"] = "仅浏览"
    df.loc[df["是否流失"] == 1, "用户行为状态"] = "流失"
    df.loc[(df["是否下单"] == 1) & (df["是否支付"] == 0), "用户行为状态"] = "下单未支付"
    df.loc[df["是否支付"] == 1, "用户行为状态"] = "已支付"
    df.loc[df["是否退款"] == 1, "用户行为状态"] = "已退款"
    df["访问时间"] = df["访问时间"].dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    return df


def clean_orders(df):
    required = ["订单id", "user_id", "商品id", "单价", "数量", "下单时间", "支付时间"]
    for col in required:
        if col not in df.columns:
            df[col] = ""

    df = df[required].copy()
    df["单价"] = pd.to_numeric(df["单价"], errors="coerce").fillna(0).clip(lower=0).round(2)
    df["数量"] = pd.to_numeric(df["数量"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df["下单时间"] = pd.to_datetime(df["下单时间"], errors="coerce")
    df["支付时间"] = pd.to_datetime(df["支付时间"], errors="coerce")
    df["订单应付金额"] = (df["单价"] * df["数量"]).round(2)
    df["下单时间"] = df["下单时间"].dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    df["支付时间"] = df["支付时间"].dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    return df


def clean_refunds(df):
    required = ["退款单id", "订单id", "退款金额", "退款原因", "退款时间"]
    for col in required:
        if col not in df.columns:
            df[col] = ""

    df = df[required].copy()
    df["退款金额"] = pd.to_numeric(df["退款金额"], errors="coerce").fillna(0).clip(lower=0).round(2)
    df["退款时间"] = pd.to_datetime(df["退款时间"], errors="coerce")
    return df


def remove_invalid_refunds(refunds, behavior, orders):
    paid_behavior = behavior.copy()
    paid_behavior["访问时间_dt"] = pd.to_datetime(paid_behavior["访问时间"], errors="coerce")
    paid_behavior = paid_behavior[paid_behavior["是否支付"] == 1].sort_values("访问时间_dt")
    paid_behavior["支付匹配序号"] = paid_behavior.groupby(["user_id", "浏览商品id"]).cumcount() + 1

    paid_orders = orders.copy()
    paid_orders["下单时间_dt"] = pd.to_datetime(paid_orders["下单时间"], errors="coerce")
    paid_orders = paid_orders[paid_orders["支付时间"].astype(str).str.strip() != ""].sort_values("下单时间_dt")
    paid_orders["支付匹配序号"] = paid_orders.groupby(["user_id", "商品id"]).cumcount() + 1

    pay_map = paid_orders[["订单id", "user_id", "商品id", "支付匹配序号", "订单应付金额"]].merge(
        paid_behavior[["user_id", "浏览商品id", "支付匹配序号", "支付金额"]],
        left_on=["user_id", "商品id", "支付匹配序号"],
        right_on=["user_id", "浏览商品id", "支付匹配序号"],
        how="left",
    )
    pay_map["校验支付金额"] = pay_map["支付金额"].fillna(pay_map["订单应付金额"]).round(2)
    checked = refunds.merge(pay_map[["订单id", "校验支付金额"]], on="订单id", how="left")
    invalid = checked["校验支付金额"].isna() | (checked["退款金额"] > checked["校验支付金额"])
    cleaned = refunds.loc[~invalid].copy()
    cleaned["退款时间"] = cleaned["退款时间"].dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    return cleaned, int(invalid.sum())


def main():
    parser = argparse.ArgumentParser(description="合并、去重并清洗电商用户行为项目数据")
    parser.add_argument("--rebuild", action="store_true", help="忽略 data/master/ 历史总表，从 data/ 基础文件和 data/raw/ 增量文件重新构建")
    args = parser.parse_args()

    report = {
        "输入行数": {},
        "去重删除行数": {},
        "缺失值": {},
        "异常处理": {},
        "输出行数": {},
    }

    raw_behavior = read_sources("user_behavior", rebuild=args.rebuild)
    raw_orders = read_sources("order_details", rebuild=args.rebuild)
    raw_refunds = read_sources("refund_records", rebuild=args.rebuild)

    report["输入行数"] = {
        "user_behavior": int(len(raw_behavior)),
        "order_details": int(len(raw_orders)),
        "refund_records": int(len(raw_refunds)),
    }
    report["缺失值"] = {
        "user_behavior": missing_count(raw_behavior),
        "order_details": missing_count(raw_orders),
        "refund_records": missing_count(raw_refunds),
    }

    raw_behavior, dup_behavior = dedupe(raw_behavior, TABLES["user_behavior"]["dedupe_keys"])
    raw_orders, dup_orders = dedupe(raw_orders, TABLES["order_details"]["dedupe_keys"])
    raw_refunds, dup_refunds = dedupe(raw_refunds, TABLES["refund_records"]["dedupe_keys"])
    report["去重删除行数"] = {
        "user_behavior": int(dup_behavior),
        "order_details": int(dup_orders),
        "refund_records": int(dup_refunds),
    }

    raw_behavior.to_csv(TABLES["user_behavior"]["master_file"], index=False, encoding="utf-8-sig")
    raw_orders.to_csv(TABLES["order_details"]["master_file"], index=False, encoding="utf-8-sig")
    raw_refunds.to_csv(TABLES["refund_records"]["master_file"], index=False, encoding="utf-8-sig")

    behavior = clean_behavior(raw_behavior)
    orders = clean_orders(raw_orders)
    refunds = clean_refunds(raw_refunds)
    refunds, invalid_refunds = remove_invalid_refunds(refunds, behavior, orders)

    behavior.to_csv(TABLES["user_behavior"]["cleaned_file"], index=False, encoding="utf-8-sig")
    orders.to_csv(TABLES["order_details"]["cleaned_file"], index=False, encoding="utf-8-sig")
    refunds.to_csv(TABLES["refund_records"]["cleaned_file"], index=False, encoding="utf-8-sig")

    report["异常处理"] = {
        "加购但未下单_标记为流失": int(behavior["是否流失"].sum()),
        "退款金额大于支付金额或找不到支付订单_已剔除": invalid_refunds,
        "是否支付字段": "已标准化为 0/1",
    }
    report["输出行数"] = {
        "user_behavior_cleaned": int(len(behavior)),
        "order_details_cleaned": int(len(orders)),
        "refund_records_cleaned": int(len(refunds)),
    }

    with (CLEANED_DIR / "cleaning_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
