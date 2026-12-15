
import sys
import pandas as pd
import matplotlib.pyplot as plt
import os


def load_raw(path):
    """Load the customer CSV without automatic type conversion."""
    # AI-assisted (ChatGPT), checked by me.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_customers(raw):
    """Clean customer data according to the assessment rules."""
    # AI-assisted (ChatGPT), checked by me.
    df = raw.copy()

    # Rule 1: Trim spaces from every value.
    for column in df.columns:
        df[column] = df[column].str.strip()

    # Rule 2: Convert plan and area_type to Title Case.
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # Rule 3: Convert monthly_fee to integer.
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )

    # Rule 4: Convert churned Yes/No to 1/0.
    df["churned"] = df["churned"].str.lower()
    df = df[df["churned"].isin(["yes", "no"])].copy()
    df["churned"] = df["churned"].map({"yes": 1, "no": 0})

    # Rule 5: Remove duplicate customer IDs, keeping first.
    df = df.drop_duplicates(subset="customer_id", keep="first")

    # Rule 6: Remove missing, zero, and negative tenure.
    df["tenure_months"] = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )
    df = df[df["tenure_months"].notna()].copy()
    df = df[df["tenure_months"] > 0].copy()
    df["tenure_months"] = df["tenure_months"].astype(int)

    # Rule 7: Convert average speed to numeric.
    # Missing values are preserved as NaN.
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    # Rule 8: Convert service-count columns to integers.
    count_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for column in count_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        ).fillna(0).astype(int)

    # Reset the index after removing rows.
    df = df.reset_index(drop=True)

    return df


def create_eda_charts(df, output_dir="out"):
    """Create and save exploratory data analysis charts."""
    # AI-assisted (ChatGPT), checked by me.
    os.makedirs(output_dir, exist_ok=True)

    categories = [
        ("plan", "Churn Rate by Broadband Plan",
         "churn_by_plan.png"),
        ("area_type", "Churn Rate by Area Type",
         "churn_by_area.png"),
        ("payment_mode", "Churn Rate by Payment Mode",
         "churn_by_payment.png")
    ]

    for column, title, filename in categories:
        rates = df.groupby(column)["churned"].mean() * 100

        plt.figure(figsize=(8, 5))
        ax = rates.plot(kind="bar")

        plt.title(title)
        plt.xlabel(column.replace("_", " ").title())
        plt.ylabel("Churn Rate (%)")
        plt.xticks(rotation=0)
        plt.ylim(0, 100)

        for container in ax.containers:
            ax.bar_label(container, fmt="%.1f%%")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, filename))
        plt.close()

    print("EDA charts created successfully!")


def churn_rate_by(df, column):
    """Calculate churn percentage for each category."""
    # AI-assisted (ChatGPT), checked by me.
    return (
        df.groupby(column)["churned"]
        .mean()
        .mul(100)
        .round(2)
    )


def main(argv=None):
    """Run the customer data preparation workflow."""
    # AI-assisted (ChatGPT), checked by me.
    if argv is None:
        argv = sys.argv[1:]

    input_path = argv[0] if len(argv) > 0 else "data/customers.csv"
    output_path = argv[1] if len(argv) > 1 else "out/customers_clean.csv"

    raw = load_raw(input_path)
    cleaned = clean_customers(raw)

    # Create output directory if it does not exist.
    import os
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    cleaned.to_csv(output_path, index=False)
    create_eda_charts(cleaned)

    print("Customer data preparation completed!")
    print("Original rows:", len(raw))
    print("Cleaned rows:", len(cleaned))
    print("Rows removed:", len(raw) - len(cleaned))
    print("Missing average speed:", cleaned["avg_speed_mbps"].isna().sum())
    print("Overall churn rate:", round(cleaned["churned"].mean() * 100, 2), "%")
    print("Saved to:", output_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
