from pathlib import Path

import pandas as pd
import streamlit as st


DATA_PATH = Path(__file__).resolve().parent / "data" / "cleaned_dataset.csv"


@st.cache_data(ttl="10m")
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dashboard dataset was not found at {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    data["signup_date"] = pd.to_datetime(data["signup_date"], errors="coerce")
    data["last_purchase_date"] = pd.to_datetime(
        data["last_purchase_date"], errors="coerce"
    )
    data["age"] = pd.to_numeric(data["age"], errors="coerce")
    data["total_spend"] = pd.to_numeric(data["total_spend"], errors="coerce")
    return data


def filter_data(
    data: pd.DataFrame,
    regions: list[str],
    statuses: list[str],
    date_range: tuple[pd.Timestamp, pd.Timestamp],
) -> pd.DataFrame:
    start_date, end_date = date_range
    return data[
        data["region"].isin(regions)
        & data["status"].isin(statuses)
        & data["signup_date"].between(start_date, end_date, inclusive="both")
    ].copy()


def format_currency(value: float) -> str:
    return f"${value:,.2f}"


st.set_page_config(
    page_title="Customer Analytics",
    page_icon=":material/analytics:",
    layout="wide",
)

st.title("Customer analytics dashboard")
st.caption(
    ":rainbow[Explore customer spend, status, region, and purchase activity.]"
)

try:
    data = load_data()
except (FileNotFoundError, pd.errors.EmptyDataError) as error:
    st.error(str(error))
    st.stop()

if data.empty:
    st.warning("The dataset is empty.")
    st.stop()

minimum_date = data["signup_date"].min()
maximum_date = data["signup_date"].max()

with st.sidebar:
    st.header("Filters")
    selected_regions = st.multiselect(
        "Regions",
        options=sorted(data["region"].dropna().unique()),
        default=sorted(data["region"].dropna().unique()),
    )
    selected_statuses = st.multiselect(
        "Statuses",
        options=sorted(data["status"].dropna().unique()),
        default=sorted(data["status"].dropna().unique()),
    )
    selected_dates = st.date_input(
        "Signup date range",
        value=(minimum_date.date(), maximum_date.date()),
        min_value=minimum_date.date(),
        max_value=maximum_date.date(),
    )

if not isinstance(selected_dates, tuple) or len(selected_dates) != 2:
    st.warning("Select both a start and end signup date.")
    st.stop()

date_range = (
    pd.Timestamp(selected_dates[0]),
    pd.Timestamp(selected_dates[1]),
)
filtered = filter_data(
    data,
    selected_regions,
    selected_statuses,
    date_range,
)

if filtered.empty:
    st.warning("No customers match the selected filters.")
    st.stop()

st.subheader("Key results")
with st.container(horizontal=True):
    st.metric(
        "Customers",
        f"{len(filtered):,}",
        border=True,
    )
    st.metric(
        "Total spend",
        format_currency(filtered["total_spend"].sum()),
        border=True,
    )
    st.metric(
        "Average spend",
        format_currency(filtered["total_spend"].mean()),
        border=True,
    )
    completion_rate = (
        filtered["status"].eq("completed").mean() * 100
        if len(filtered)
        else 0
    )
    st.metric(
        "Completed",
        f"{completion_rate:.1f}%",
        border=True,
    )

st.subheader("Recurring questions")
st.markdown(
    """
- Which region contributes the most customer spend?
- What is the mix of completed and pending customers?
- How does age relate to total spend?
- Which customers are the highest spenders?
- How have customer signups changed over time?
- Which customers have no recorded purchase date?
"""
)

region_spend = (
    filtered.groupby("region", as_index=False)["total_spend"]
    .sum()
    .sort_values("total_spend", ascending=False)
)
status_counts = (
    filtered.groupby("status", as_index=False)
    .size()
    .rename(columns={"size": "customers"})
)

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.markdown("**Which region contributes the most spend?**")
        st.bar_chart(
            region_spend,
            x="region",
            y="total_spend",
            color="region",
            horizontal=True,
            alt="Customer spend by region",
        )

with right:
    with st.container(border=True):
        st.markdown("**What is the customer status mix?**")
        st.bar_chart(
            status_counts,
            x="status",
            y="customers",
            color="status",
            alt="Customer count by status",
        )

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.markdown("**How does age relate to total spend?**")
        st.scatter_chart(
            filtered,
            x="age",
            y="total_spend",
            color="status",
            alt="Age versus total spend by customer status",
        )

with right:
    with st.container(border=True):
        st.markdown("**How have signups changed over time?**")
        signup_trend = (
            filtered.assign(
                signup_month=filtered["signup_date"].dt.to_period("M").dt.to_timestamp()
            )
            .groupby("signup_month")
            .size()
            .rename("customers")
            .reset_index()
        )
        st.line_chart(
            signup_trend,
            x="signup_month",
            y="customers",
            color="#22D3EE",
            alt="Monthly customer signup trend",
        )

with st.container(border=True):
    st.markdown("**Which customers are the highest spenders?**")
    top_customers = filtered.nlargest(10, "total_spend")
    st.dataframe(
        top_customers[
            [
                "customer_id",
                "region",
                "status",
                "age",
                "total_spend",
                "signup_date",
                "last_purchase_date",
            ]
        ],
        column_config={
            "customer_id": st.column_config.NumberColumn("Customer ID"),
            "region": st.column_config.TextColumn("Region"),
            "status": st.column_config.TextColumn("Status"),
            "age": st.column_config.NumberColumn("Age", format="%d"),
            "total_spend": st.column_config.NumberColumn(
                "Total spend", format="$%.2f"
            ),
            "signup_date": st.column_config.DateColumn(
                "Signup date", format="MMM DD, YYYY"
            ),
            "last_purchase_date": st.column_config.DateColumn(
                "Last purchase", format="MMM DD, YYYY"
            ),
        },
        hide_index=True,
        alt="Top customers by total spend",
    )

with st.container(border=True):
    st.markdown("**Which customers have no recorded purchase date?**")
    missing_purchases = filtered[filtered["last_purchase_date"].isna()]
    if missing_purchases.empty:
        st.info("Every customer in the filtered view has a purchase date.")
    else:
        st.dataframe(
            missing_purchases[
                [
                    "customer_id",
                    "region",
                    "status",
                    "age",
                    "total_spend",
                    "signup_date",
                ]
            ],
            hide_index=True,
            alt="Customers without a recorded purchase date",
        )

with st.expander("View filtered source data"):
    st.dataframe(
        filtered,
        hide_index=True,
        alt="Filtered customer source data",
    )
