from pathlib import Path
from statistics import NormalDist
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_FOLDER = ROOT / "zippto_night_owl_v1 (1)"
CLEANED_FOLDER = ROOT / "Cleaned_data"
OUTPUT_FOLDER = ROOT / "Analysis_outputs_final"

CITY_MAP = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}

NORMAL = NormalDist()


def canonicalize_city(series):
    return series.astype("string").str.strip().str.lower().map(CITY_MAP)


def parse_mixed_timestamps(series):
    text = series.astype("string").str.strip()
    is_utc = text.str.endswith("Z") | text.str.endswith("+00:00")

    utc_values = pd.to_datetime(
        text.where(is_utc),
        format="mixed",
        errors="coerce",
        utc=True,
    )
    ist_values = pd.to_datetime(
        text.where(~is_utc),
        format="mixed",
        errors="coerce",
    )
    ist_values = (
        ist_values.dt.tz_localize(
            "Asia/Kolkata",
            ambiguous="infer",
            nonexistent="shift_forward",
        )
        .dt.tz_convert("UTC")
    )
    return utc_values.fillna(ist_values)


def clean_data():
    CLEANED_FOLDER.mkdir(parents=True, exist_ok=True)
    cleaning_counts = {}

    cost_rider = pd.read_csv(RAW_FOLDER / "cost_rider_by_hour.csv")
    cost_rider.columns = cost_rider.columns.str.strip()
    cost_rider["hour"] = pd.to_numeric(cost_rider["hour"], errors="coerce")
    cost_rider["rider_cost_per_order"] = pd.to_numeric(
        cost_rider["rider_cost_per_order"], errors="coerce"
    )
    valid = (
        cost_rider["hour"].between(0, 23)
        & cost_rider["hour"].mod(1).eq(0)
        & np.isfinite(cost_rider["rider_cost_per_order"])
        & cost_rider["rider_cost_per_order"].gt(0)
    )
    cost_rider = (
        cost_rider.loc[valid]
        .drop_duplicates(subset=["hour"], keep="first")
        .assign(hour=lambda frame: frame["hour"].astype(int))
        .sort_values("hour")
        .reset_index(drop=True)
    )
    cost_rider.to_csv(CLEANED_FOLDER / "cost_rider_by_hour.csv", index=False)

    customers = pd.read_csv(RAW_FOLDER / "customers.csv")
    customers.columns = customers.columns.str.strip()
    customers["customer_id"] = customers["customer_id"].astype("string").str.strip()
    customers["city"] = canonicalize_city(customers["city"])
    customers["signup_date"] = pd.to_datetime(
        customers["signup_date"], errors="coerce"
    )
    valid = (
        customers["customer_id"].str.match(r"^C\d{6}$", na=False)
        & customers["city"].isin(set(CITY_MAP.values()))
        & customers["signup_date"].notna()
    )
    customers = (
        customers.loc[valid]
        .drop_duplicates(subset=["customer_id"], keep="first")
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    customers.to_csv(CLEANED_FOLDER / "customers.csv", index=False)

    experiment = pd.read_csv(RAW_FOLDER / "experiment_assignment.csv")
    experiment.columns = experiment.columns.str.strip()
    experiment["customer_id"] = experiment["customer_id"].astype("string").str.strip()
    experiment["experiment_group"] = (
        experiment["experiment_group"].astype("string").str.strip().str.lower()
    )
    experiment["assigned_at"] = pd.to_datetime(
        experiment["assigned_at"], errors="coerce"
    )
    valid = (
        experiment["customer_id"].str.match(r"^C\d{6}$", na=False)
        & experiment["customer_id"].isin(customers["customer_id"])
        & experiment["experiment_group"].isin(["control", "free_delivery"])
        & experiment["assigned_at"].notna()
    )
    experiment = (
        experiment.loc[valid]
        .drop_duplicates(subset=["customer_id"], keep="first")
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    experiment.to_csv(CLEANED_FOLDER / "experiment_assignment.csv", index=False)

    riders = pd.read_csv(RAW_FOLDER / "riders.csv")
    riders.columns = riders.columns.str.strip()
    riders["rider_id"] = riders["rider_id"].astype("string").str.strip()
    riders["city"] = canonicalize_city(riders["city"])
    valid = (
        riders["rider_id"].str.match(r"^R[A-Z]{3}\d{3}$", na=False)
        & riders["city"].isin(set(CITY_MAP.values()))
    )
    riders = (
        riders.loc[valid]
        .drop_duplicates(subset=["rider_id"], keep="first")
        .sort_values("rider_id")
        .reset_index(drop=True)
    )
    riders.to_csv(CLEANED_FOLDER / "riders.csv", index=False)

    stores = pd.read_csv(RAW_FOLDER / "stores.csv")
    stores.columns = stores.columns.str.strip()
    stores["store_id"] = stores["store_id"].astype("string").str.strip()
    stores["city"] = canonicalize_city(stores["city"])
    valid = (
        stores["store_id"].str.match(r"^S[A-Z]{3}\d{2}$", na=False)
        & stores["city"].isin(set(CITY_MAP.values()))
    )
    stores = (
        stores.loc[valid]
        .drop_duplicates(subset=["store_id"], keep="first")
        .sort_values("store_id")
        .reset_index(drop=True)
    )
    stores.to_csv(CLEANED_FOLDER / "stores.csv", index=False)

    raw_orders = pd.read_csv(RAW_FOLDER / "orders.csv")
    raw_orders.columns = raw_orders.columns.str.strip()
    cleaning_counts["raw_rows"] = len(raw_orders)
    cleaning_counts["utc_rows"] = int(
        raw_orders["created_at"]
        .astype("string")
        .str.endswith(("Z", "+00:00"))
        .sum()
    )
    cleaning_counts["naive_rows"] = (
        cleaning_counts["raw_rows"] - cleaning_counts["utc_rows"]
    )
    cleaning_counts["city_alias_rows"] = int(
        (
            ~raw_orders["city"]
            .astype("string")
            .str.strip()
            .isin(set(CITY_MAP.values()))
        ).sum()
    )
    cleaning_counts["refund_negative_rows"] = int(
        (raw_orders["status"].eq("REFUNDED") & raw_orders["gmv"].lt(0)).sum()
    )
    cleaning_counts["raw_duplicate_order_ids"] = int(
        raw_orders["order_id"].duplicated(keep=False).sum()
    )

    orders = raw_orders.copy()
    for column in [
        "order_id",
        "customer_id",
        "store_id",
        "rider_id",
        "source_system",
        "status",
        "promo_code",
    ]:
        orders[column] = orders[column].astype("string").str.strip()

    test_mask = orders["is_test"].fillna(False).astype(bool)
    cleaning_counts["test_rows_removed"] = int(test_mask.sum())
    orders = orders.loc[~test_mask].copy()

    orders["city"] = canonicalize_city(orders["city"])
    orders["created_at"] = parse_mixed_timestamps(orders["created_at"])
    for column in [
        "gmv",
        "discount",
        "delivery_fee",
        "promised_minutes",
        "delivered_minutes",
    ]:
        orders[column] = pd.to_numeric(orders[column], errors="coerce")

    valid = (
        orders["order_id"].str.match(r"^O\d{7}(?:-R)?$", na=False)
        & orders["customer_id"].isin(customers["customer_id"])
        & orders["store_id"].isin(stores["store_id"])
        & orders["rider_id"].isin(riders["rider_id"])
        & orders["city"].isin(set(CITY_MAP.values()))
        & orders["city"].eq(
            orders["store_id"].map(stores.set_index("store_id")["city"])
        )
        & orders["city"].eq(
            orders["rider_id"].map(riders.set_index("rider_id")["city"])
        )
        & orders["created_at"].notna()
        & orders["source_system"].isin(["app", "legacy_pos"])
        & orders["status"].isin(["DELIVERED", "REFUNDED", "CANCELLED"])
        & (
            orders["promo_code"].isna()
            | orders["promo_code"].isin(["SAVE15", "NIGHT15"])
        )
        & np.isfinite(orders["gmv"])
        & np.isfinite(orders["discount"])
        & np.isfinite(orders["delivery_fee"])
        & orders["discount"].ge(0)
        & orders["delivery_fee"].ge(0)
        & orders["promised_minutes"].ge(0)
        & orders["promised_minutes"].mod(1).eq(0)
        & (
            orders["delivered_minutes"].isna()
            | orders["delivered_minutes"].ge(0)
        )
        & (
            (
                orders["status"].eq("DELIVERED")
                & orders["delivered_minutes"].notna()
            )
            | orders["status"].isin(["REFUNDED", "CANCELLED"])
        )
        & (
            (
                orders["status"].eq("REFUNDED")
                & orders["gmv"].lt(0)
            )
            | (
                orders["status"].ne("REFUNDED")
                & orders["gmv"].ge(0)
            )
        )
    )
    cleaning_counts["invalid_rows_removed"] = int((~valid).sum())
    orders = orders.loc[valid].copy()

    before_dedup = len(orders)
    orders = orders.drop_duplicates(subset=["order_id"], keep="first")
    cleaning_counts["duplicate_rows_removed"] = before_dedup - len(orders)
    cleaning_counts["cleaned_rows"] = len(orders)
    orders = orders.sort_values("order_id").reset_index(drop=True)
    orders.to_csv(CLEANED_FOLDER / "orders.csv", index=False)

    return cleaning_counts


def load_cleaned():
    return {
        "orders": pd.read_csv(CLEANED_FOLDER / "orders.csv"),
        "customers": pd.read_csv(CLEANED_FOLDER / "customers.csv"),
        "experiment": pd.read_csv(CLEANED_FOLDER / "experiment_assignment.csv"),
        "stores": pd.read_csv(CLEANED_FOLDER / "stores.csv"),
        "riders": pd.read_csv(CLEANED_FOLDER / "riders.csv"),
        "rider_costs": pd.read_csv(CLEANED_FOLDER / "cost_rider_by_hour.csv"),
    }


def load_rules():
    with open(RAW_FOLDER / "cost_sheet.json", encoding="utf-8") as file:
        return json.load(file)


def prepare_orders(data):
    orders = data["orders"].copy()
    orders["created_at"] = pd.to_datetime(orders["created_at"], utc=True)
    orders["ist"] = orders["created_at"].dt.tz_convert("Asia/Kolkata")
    launch_at = pd.Timestamp(
        data["experiment"]["assigned_at"].min(),
        tz="Asia/Kolkata",
    )
    return orders, launch_at


def build_m1_quality_table(cleaning_counts):
    raw_rows = cleaning_counts["raw_rows"]
    after_test = raw_rows - cleaning_counts["test_rows_removed"]
    after_invalid = after_test - cleaning_counts["invalid_rows_removed"]
    after_dedup = after_invalid - cleaning_counts["duplicate_rows_removed"]
    rows = [
        {
            "issue": "Test orders",
            "rows_affected": cleaning_counts["test_rows_removed"],
            "before_rows": raw_rows,
            "after_rows": after_test,
            "fix": "Removed rows where is_test is true.",
        },
        {
            "issue": "City spelling/alias variants",
            "rows_affected": cleaning_counts["city_alias_rows"],
            "before_rows": raw_rows,
            "after_rows": cleaning_counts["cleaned_rows"],
            "fix": "Mapped Bombay, Bangalore, BLR, Gurgaon and Hyd variants to canonical cities.",
        },
        {
            "issue": "UTC timestamps",
            "rows_affected": cleaning_counts["utc_rows"],
            "before_rows": raw_rows,
            "after_rows": cleaning_counts["cleaned_rows"],
            "fix": "Parsed Z/+00:00 timestamps as UTC, then converted to IST for analysis.",
        },
        {
            "issue": "Naive timestamps",
            "rows_affected": cleaning_counts["naive_rows"],
            "before_rows": raw_rows,
            "after_rows": cleaning_counts["cleaned_rows"],
            "fix": "Localized naive timestamps to Asia/Kolkata before converting to UTC.",
        },
        {
            "issue": "Refund rows with negative GMV",
            "rows_affected": cleaning_counts["refund_negative_rows"],
            "before_rows": raw_rows,
            "after_rows": cleaning_counts["cleaned_rows"],
            "fix": "Preserved negative refund rows; used absolute GMV for refund calculations.",
        },
        {
            "issue": "Duplicate order IDs",
            "rows_affected": cleaning_counts["raw_duplicate_order_ids"],
            "before_rows": after_invalid,
            "after_rows": after_dedup,
            "fix": "Kept the first valid row for each order_id.",
        },
        {
            "issue": "Invalid rows",
            "rows_affected": cleaning_counts["invalid_rows_removed"],
            "before_rows": after_test,
            "after_rows": after_invalid,
            "fix": "Removed rows failing referential, status, numeric or timing validation.",
        },
    ]
    return pd.DataFrame(rows)


def build_unit_economics(data, rules):
    orders, launch_at = prepare_orders(data)
    delivered = orders.loc[
        orders["ist"].ge(launch_at)
        & orders["status"].eq("DELIVERED")
    ].copy()
    delivered["night"] = delivered["ist"].dt.hour.lt(4)
    delivered["hour"] = delivered["ist"].dt.hour
    delivered["hour_band"] = pd.cut(
        delivered["hour"],
        bins=[0, 4, 8, 12, 16, 20, 24],
        right=False,
        labels=["00-04", "04-08", "08-12", "12-16", "16-20", "20-24"],
        include_lowest=True,
    )
    delivered["net_revenue"] = (
        rules["gross_margin_on_goods"]
        * (delivered["gmv"] - delivered["discount"])
        + delivered["delivery_fee"]
    )
    rider_cost_by_hour = data["rider_costs"].set_index("hour")[
        "rider_cost_per_order"
    ]
    delivered["rider_cost"] = delivered["hour"].map(rider_cost_by_hour)
    delivered["packaging_cost"] = rules["packaging_cost_per_order"]
    delivered["pre_store_cm"] = (
        delivered["net_revenue"]
        - delivered["rider_cost"]
        - delivered["packaging_cost"]
    )

    store_nights = pd.date_range(
        launch_at.normalize(),
        delivered["ist"].max().normalize(),
        freq="D",
    ).size
    night_enabled_by_city = data["stores"].groupby("city")["night_enabled"].sum()
    night_orders_by_city = (
        delivered.loc[delivered["night"]].groupby("city").size()
    )
    night_store_pool_by_city = (
        rules["night_store_cost_per_store_per_night_inr"]
        * night_enabled_by_city
        * store_nights
    )
    night_store_cost_per_order_by_city = (
        night_store_pool_by_city / night_orders_by_city
    )
    delivered["night_store_cost"] = (
        delivered["night"].astype(float)
        * delivered["city"].map(night_store_cost_per_order_by_city)
    )
    delivered["contribution_margin"] = (
        delivered["pre_store_cm"] - delivered["night_store_cost"]
    )

    table = (
        delivered.groupby(["city", "hour_band"], observed=True)
        .agg(
            orders=("order_id", "size"),
            gmv=("gmv", "sum"),
            net_revenue=("net_revenue", "sum"),
            rider_cost=("rider_cost", "sum"),
            packaging_cost=("packaging_cost", "sum"),
            night_store_cost=("night_store_cost", "sum"),
            contribution_margin=("contribution_margin", "sum"),
        )
        .reset_index()
    )
    table["contribution_margin_per_order"] = (
        table["contribution_margin"] / table["orders"]
    )
    table["night_margin_positive"] = (
        table["hour_band"].eq("00-04")
        & table["contribution_margin_per_order"].gt(0)
    )
    table["store_nights_included"] = store_nights
    table["night_enabled_stores_by_city"] = table["city"].map(
        night_enabled_by_city
    )
    return table.sort_values(["city", "hour_band"]).reset_index(drop=True)


def normal_ci_difference(control, free, alpha=0.05):
    control = np.asarray(control, dtype=float)
    free = np.asarray(free, dtype=float)
    difference = free.mean() - control.mean()
    se = np.sqrt(
        free.var(ddof=1) / len(free)
        + control.var(ddof=1) / len(control)
    )
    z = difference / se
    p_value = 2 * (1 - NORMAL.cdf(abs(z)))
    z_critical = NORMAL.inv_cdf(1 - alpha / 2)
    return difference, difference - z_critical * se, difference + z_critical * se, p_value


def proportion_difference(control_successes, control_n, free_successes, free_n):
    control_rate = control_successes / control_n
    free_rate = free_successes / free_n
    difference = free_rate - control_rate
    se = np.sqrt(
        control_rate * (1 - control_rate) / control_n
        + free_rate * (1 - free_rate) / free_n
    )
    z = difference / se
    p_value = 2 * (1 - NORMAL.cdf(abs(z)))
    z_critical = NORMAL.inv_cdf(0.975)
    return (
        difference,
        difference - z_critical * se,
        difference + z_critical * se,
        p_value,
    )


def build_m4_experiment(data, rules):
    orders, launch_at = prepare_orders(data)
    experiment = data["experiment"].copy()
    customers = data["customers"].copy()
    experiment = experiment.merge(
        customers[["customer_id", "city", "signup_date"]],
        on="customer_id",
        how="left",
    )
    experiment["signup_cohort"] = pd.to_datetime(
        experiment["signup_date"]
    ).dt.to_period("M").astype("string")

    since_launch = orders.loc[orders["ist"].ge(launch_at)].copy()
    since_launch["night"] = since_launch["ist"].dt.hour.lt(4)
    night_orders = since_launch.loc[since_launch["night"]]

    assigned_users = experiment.groupby("experiment_group").size()
    night_counts = (
        night_orders.groupby(["customer_id"])
        .size()
        .reindex(experiment["customer_id"], fill_value=0)
        .to_numpy()
    )
    experiment["night_order_count"] = night_counts
    experiment["converted"] = experiment["night_order_count"].gt(0)

    delivered_night = since_launch.loc[
        since_launch["night"] & since_launch["status"].eq("DELIVERED")
    ].merge(experiment[["customer_id", "experiment_group"]], on="customer_id")
    delivered_night["hour"] = delivered_night["ist"].dt.hour
    delivered_night["net_revenue"] = (
        rules["gross_margin_on_goods"]
        * (delivered_night["gmv"] - delivered_night["discount"])
        + delivered_night["delivery_fee"]
    )
    rider_cost_by_hour = data["rider_costs"].set_index("hour")[
        "rider_cost_per_order"
    ]
    delivered_night["rider_cost"] = delivered_night["hour"].map(
        rider_cost_by_hour
    )
    delivered_night["pre_store_cm"] = (
        delivered_night["net_revenue"]
        - delivered_night["rider_cost"]
        - rules["packaging_cost_per_order"]
    )

    store_nights = pd.date_range(
        launch_at.normalize(),
        since_launch["ist"].max().normalize(),
        freq="D",
    ).size
    night_store_pool = (
        rules["night_store_cost_per_store_per_night_inr"]
        * data["stores"]["night_enabled"].sum()
        * store_nights
    )
    global_night_store_cost_per_order = (
        night_store_pool / len(delivered_night)
    )
    delivered_night["contribution_margin"] = (
        delivered_night["pre_store_cm"] - global_night_store_cost_per_order
    )

    control = experiment.loc[experiment["experiment_group"].eq("control")]
    free = experiment.loc[experiment["experiment_group"].eq("free_delivery")]
    control_converted = int(control["converted"].sum())
    free_converted = int(free["converted"].sum())
    conversion = proportion_difference(
        control_converted,
        len(control),
        free_converted,
        len(free),
    )
    frequency = normal_ci_difference(
        control["night_order_count"],
        free["night_order_count"],
    )

    control_aov = delivered_night.loc[
        delivered_night["experiment_group"].eq("control"), "gmv"
    ]
    free_aov = delivered_night.loc[
        delivered_night["experiment_group"].eq("free_delivery"), "gmv"
    ]
    aov = normal_ci_difference(control_aov, free_aov)

    control_margin = delivered_night.loc[
        delivered_night["experiment_group"].eq("control"),
        "contribution_margin",
    ]
    free_margin = delivered_night.loc[
        delivered_night["experiment_group"].eq("free_delivery"),
        "contribution_margin",
    ]
    margin = normal_ci_difference(control_margin, free_margin)

    metric_rows = []
    metric_specs = [
        ("conversion", control_converted / len(control), free_converted / len(free), conversion),
        (
            "frequency",
            control["night_order_count"].mean(),
            free["night_order_count"].mean(),
            frequency,
        ),
        ("AOV", control_aov.mean(), free_aov.mean(), aov),
        (
            "margin_per_night_order",
            control_margin.mean(),
            free_margin.mean(),
            margin,
        ),
    ]
    for metric, control_value, free_value, stats in metric_specs:
        difference, ci_low, ci_high, p_value = stats
        metric_rows.append(
            {
                "metric": metric,
                "control": control_value,
                "free_delivery": free_value,
                "difference_free_minus_control": difference,
                "relative_lift_pct": (
                    (free_value / control_value - 1) * 100
                    if control_value
                    else np.nan
                ),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "p_value": p_value,
                "significant_95pct": bool(p_value < 0.05),
            }
        )
    experiment_metrics = pd.DataFrame(metric_rows)

    randomisation_rows = []
    for dimension in ["city", "signup_cohort"]:
        table = pd.crosstab(experiment[dimension], experiment["experiment_group"])
        chi_square = 0.0
        for row in table.index:
            for column in table.columns:
                expected = table.loc[row].sum() * table[column].sum() / table.values.sum()
                chi_square += (
                    (table.loc[row, column] - expected) ** 2 / expected
                )
        degrees_of_freedom = (table.shape[0] - 1) * (table.shape[1] - 1)
        if degrees_of_freedom:
            z = (
                (chi_square / degrees_of_freedom) ** (1 / 3)
                - (1 - 2 / (9 * degrees_of_freedom))
            ) / np.sqrt(2 / (9 * degrees_of_freedom))
            p_value = 2 * (1 - NORMAL.cdf(abs(z)))
        else:
            p_value = np.nan
        randomisation_rows.append(
            {
                "dimension": dimension,
                "chi_square": chi_square,
                "degrees_of_freedom": degrees_of_freedom,
                "approx_p_value": p_value,
                "balanced_95pct": bool(p_value >= 0.05),
            }
        )
    randomisation = pd.DataFrame(randomisation_rows)

    night_orders = night_orders.merge(
        experiment[["customer_id", "experiment_group"]],
        on="customer_id",
        how="inner",
    )
    night_orders["week"] = (
        (night_orders["ist"] - launch_at).dt.days // 7 + 1
    )
    weekly_counts = (
        night_orders.groupby(["week", "experiment_group"])
        .size()
        .unstack(fill_value=0)
    )
    weekly_counts = weekly_counts.reindex(
        range(1, int(night_orders["week"].max()) + 1),
        fill_value=0,
    )
    weekly_counts["control_per_user"] = (
        weekly_counts.get("control", 0) / assigned_users["control"]
    )
    weekly_counts["free_delivery_per_user"] = (
        weekly_counts.get("free_delivery", 0) / assigned_users["free_delivery"]
    )
    weekly_counts["lift_pct"] = (
        weekly_counts["free_delivery_per_user"]
        / weekly_counts["control_per_user"]
        - 1
    ) * 100
    weekly_counts = weekly_counts.reset_index()

    early = weekly_counts.loc[weekly_counts["week"].le(4)]
    late = weekly_counts.loc[weekly_counts["week"].ge(6)]
    novelty_summary = pd.DataFrame(
        [
            {
                "period": "Early weeks 1-4",
                "lift_pct": early["lift_pct"].mean(),
            },
            {
                "period": "Later weeks 6-9",
                "lift_pct": late["lift_pct"].mean(),
            },
            {
                "period": "Change in lift (late - early)",
                "lift_pct": late["lift_pct"].mean() - early["lift_pct"].mean(),
            },
        ]
    )

    return experiment_metrics, randomisation, weekly_counts, novelty_summary


def build_answer_table(data, cleaning_counts, rules, unit_economics, experiment):
    orders, launch_at = prepare_orders(data)
    since_launch = orders.loc[orders["ist"].ge(launch_at)].copy()
    since_launch["night"] = since_launch["ist"].dt.hour.lt(4)
    delivered = since_launch.loc[since_launch["status"].eq("DELIVERED")].copy()
    delivered["on_time"] = delivered["delivered_minutes"].le(
        delivered["promised_minutes"]
    )

    net_gmv = (
        since_launch.loc[
            since_launch["status"].isin(["DELIVERED", "REFUNDED"])
        ]
        .groupby("city")["gmv"]
        .sum()
        .sort_values(ascending=False)
    )
    net_gmv_answer = "; ".join(
        f"{city}: INR {value:,.2f}"
        for city, value in net_gmv.items()
    )

    average_gmv = delivered.groupby("night")["gmv"].mean()
    on_time = delivered.groupby("night")["on_time"].mean() * 100
    night_rows = unit_economics.loc[
        unit_economics["hour_band"].eq("00-04")
    ]
    day_rows = unit_economics.loc[
        unit_economics["hour_band"].ne("00-04")
    ]
    night_cm = (
        night_rows["contribution_margin"].sum() / night_rows["orders"].sum()
    )
    day_cm = day_rows["contribution_margin"].sum() / day_rows["orders"].sum()

    night_repeat_counts = (
        since_launch.loc[since_launch["night"]]
        .groupby("customer_id")
        .size()
    )
    repeat_rate = night_repeat_counts.ge(2).mean() * 100

    gross_gmv = (
        since_launch.loc[since_launch["status"].eq("DELIVERED")]
        .groupby("night")["gmv"]
        .sum()
    )
    refund_gmv = (
        since_launch.loc[since_launch["status"].eq("REFUNDED")]
        .groupby("night")["gmv"]
        .apply(lambda values: values.abs().sum())
    )
    refund_rate = refund_gmv / gross_gmv * 100

    city_night_cm = (
        unit_economics.loc[
            unit_economics["hour_band"].eq("00-04")
        ]
        .groupby("city")["contribution_margin_per_order"]
        .mean()
    )
    most_negative_city = city_night_cm.idxmin()

    experiment_rows = experiment.set_index("metric")
    frequency = experiment_rows.loc["frequency"]
    lift = frequency["relative_lift_pct"]

    raw_orders = pd.read_csv(RAW_FOLDER / "orders.csv")
    utc_rows = int(
        raw_orders["created_at"]
        .astype("string")
        .str.endswith(("Z", "+00:00"))
        .sum()
    )

    answers = [
        (
            1,
            "How many delivered orders are there after cleaning (all 16 weeks)?",
            int((orders["status"].eq("DELIVERED")).sum()),
            'orders.loc[orders["status"].eq("DELIVERED")].shape[0]',
        ),
        (
            2,
            "Net GMV by city since launch, ranked",
            net_gmv_answer,
            'since_launch.loc[status.isin(["DELIVERED","REFUNDED"])].groupby("city")["gmv"].sum().sort_values(ascending=False)',
        ),
        (
            3,
            "Share of orders since launch that are night orders (%)",
            float(since_launch["night"].mean() * 100),
            'since_launch["ist"].dt.hour.lt(4).mean() * 100',
        ),
        (
            4,
            "Average GMV of night and day orders since launch",
            f"Night: INR {average_gmv[True]:,.2f}; Day: INR {average_gmv[False]:,.2f}",
            'delivered.groupby(delivered["ist"].dt.hour.lt(4))["gmv"].mean()',
        ),
        (
            5,
            "On-time % for night and day orders since launch",
            f"Night: {on_time[True]:.2f}%; Day: {on_time[False]:.2f}%",
            'delivered.groupby(night)["on_time"].mean() * 100',
        ),
        (
            6,
            "Contribution margin per order for night and day orders",
            f"Night: INR {night_cm:,.2f}; Day: INR {day_cm:,.2f}",
            "net_revenue - rider_cost - packaging_cost - allocated_night_store_cost",
        ),
        (
            7,
            "City with most negative contribution margin per night order",
            f"{most_negative_city}: INR {city_night_cm.min():,.2f}",
            'unit_economics.loc[hour_band.eq("00-04")].groupby("city")["contribution_margin_per_order"].mean().idxmin()',
        ),
        (
            8,
            "Night repeat rate (%)",
            float(repeat_rate),
            'night_order_counts.groupby("customer_id").size().ge(2).mean() * 100',
        ),
        (
            9,
            "Refund rate for night and day orders (%)",
            f"Night: {refund_rate[True]:.2f}%; Day: {refund_rate[False]:.2f}%",
            'refunded_gmv.abs().groupby(night).sum() / delivered_gmv.groupby(night).sum() * 100',
        ),
        (
            10,
            "Duplicate order rows removed",
            int(cleaning_counts["duplicate_rows_removed"]),
            'valid_orders["order_id"].duplicated(keep="first").sum()',
        ),
        (
            11,
            "Raw rows with UTC timestamps",
            utc_rows,
            'raw_orders["created_at"].astype("string").str.endswith(("Z","+00:00")).sum()',
        ),
        (
            12,
            "Experiment night orders per assigned user and lift",
            (
                f"Control: {frequency['control']:.6f}; "
                f"Free delivery: {frequency['free_delivery']:.6f}; "
                f"Lift: {lift:.2f}%"
            ),
            'night_orders.groupby(experiment_group).size() / assigned_users.groupby(experiment_group).size()',
        ),
    ]
    return pd.DataFrame(
        answers,
        columns=["question", "question_text", "answer", "query"],
    )


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    cleaning_counts = clean_data()
    data = load_cleaned()
    rules = load_rules()

    m1 = build_m1_quality_table(cleaning_counts)
    m2 = build_unit_economics(data, rules)
    experiment_metrics, randomisation, novelty_weekly, novelty_summary = (
        build_m4_experiment(data, rules)
    )
    answer_table = build_answer_table(
        data,
        cleaning_counts,
        rules,
        m2,
        experiment_metrics,
    )

    m1.to_csv(OUTPUT_FOLDER / "m1_quality_table.csv", index=False)
    m2.to_csv(OUTPUT_FOLDER / "m2_unit_economics.csv", index=False)
    experiment_metrics.to_csv(
        OUTPUT_FOLDER / "m4_experiment_metrics.csv", index=False
    )
    randomisation.to_csv(
        OUTPUT_FOLDER / "m4_randomisation.csv", index=False
    )
    novelty_weekly.to_csv(
        OUTPUT_FOLDER / "m4_novelty_weekly.csv", index=False
    )
    novelty_summary.to_csv(
        OUTPUT_FOLDER / "m4_novelty_summary.csv", index=False
    )
    answer_table.to_csv(OUTPUT_FOLDER / "answer_table.csv", index=False)
    pd.DataFrame([cleaning_counts]).to_csv(
        OUTPUT_FOLDER / "cleaning_counts.csv", index=False
    )

    print(m1.to_string(index=False))
    print("\nM2 unit economics:")
    print(m2.to_string(index=False))
    print("\nM4 experiment:")
    print(experiment_metrics.to_string(index=False))
    print("\nM4 randomisation:")
    print(randomisation.to_string(index=False))
    print("\nM4 novelty:")
    print(novelty_summary.to_string(index=False))
    print("\nAnswer table:")
    print(answer_table.to_string(index=False))


if __name__ == "__main__":
    main()
