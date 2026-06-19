import numpy as np
import pandas as pd
import os

np.random.seed(42)


def generate_ab_test_data(n_control=5000, n_treatment=5000):
    """
    Simulates a 2-week A/B test for an e-commerce product page redesign.

    Control   — original product page  (baseline conversion rate: 10%)
    Treatment — new product page design (target conversion rate: 12%)
    """
    # Control group
    control_converted = np.random.binomial(1, 0.10, n_control)
    control_revenue = np.where(
        control_converted == 1,
        np.random.exponential(scale=50, size=n_control).round(2),
        0
    )
    control_session = np.random.normal(180, 60, n_control).clip(10).round(0).astype(int)

    # Treatment group — new design with ~20% relative lift
    treatment_converted = np.random.binomial(1, 0.12, n_treatment)
    treatment_revenue = np.where(
        treatment_converted == 1,
        np.random.exponential(scale=52, size=n_treatment).round(2),
        0
    )
    treatment_session = np.random.normal(200, 58, n_treatment).clip(10).round(0).astype(int)

    control_df = pd.DataFrame({
        'user_id': range(1, n_control + 1),
        'group': 'control',
        'converted': control_converted,
        'revenue': control_revenue,
        'session_duration_sec': control_session
    })

    treatment_df = pd.DataFrame({
        'user_id': range(n_control + 1, n_control + n_treatment + 1),
        'group': 'treatment',
        'converted': treatment_converted,
        'revenue': treatment_revenue,
        'session_duration_sec': treatment_session
    })

    df = pd.concat([control_df, treatment_df], ignore_index=True)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_ab_test_data()
    df.to_csv("data/ab_test_data.csv", index=False)

    print(f"Dataset created: {len(df):,} rows")
    print(f"\nGroup sizes:")
    print(df['group'].value_counts().to_string())
    print(f"\nConversion rates:")
    print(df.groupby('group')['converted'].mean().apply(lambda x: f"{x:.4f} ({x*100:.2f}%)").to_string())
    print(f"\nAvg revenue per user:")
    print(df.groupby('group')['revenue'].mean().apply(lambda x: f"${x:.2f}").to_string())
