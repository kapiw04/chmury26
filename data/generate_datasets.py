"""!! UWAGA: przykłady do zbiorów datych zostały wygenerowane przez sztuczną inteligencję!!!"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


OUTPUT_DIR = Path("/app/data/generated") if Path("/app").exists() else Path(__file__).resolve().parent / "generated"


def generate_churn_dataset(n_rows: int, rng: np.random.Generator, out_dir: Path) -> Path:
    plans = np.array(["Starter", "Growth", "Business", "Enterprise"])
    plan_probs = np.array([0.36, 0.34, 0.20, 0.10])
    regions = np.array(["EU-Central", "EU-West", "US-East", "US-West", "APAC"])
    contracts = np.array(["Monthly", "Annual", "Two-Year"])
    payment_methods = np.array(["CreditCard", "Invoice", "DirectDebit", "PayPal"])

    plan = rng.choice(plans, size=n_rows, p=plan_probs)
    region = rng.choice(regions, size=n_rows, p=[0.28, 0.22, 0.25, 0.15, 0.10])
    contract = rng.choice(contracts, size=n_rows, p=[0.55, 0.32, 0.13])
    payment = rng.choice(payment_methods, size=n_rows, p=[0.48, 0.24, 0.18, 0.10])

    plan_base_fee = np.select(
        [plan == "Starter", plan == "Growth", plan == "Business", plan == "Enterprise"],
        [29.0, 99.0, 299.0, 899.0],
    )
    tenure_months = np.clip(rng.gamma(shape=2.1, scale=11.0, size=n_rows).round().astype(int), 1, 72)
    active_users = np.clip(
        rng.poisson(
            np.select(
                [plan == "Starter", plan == "Growth", plan == "Business", plan == "Enterprise"],
                [4, 15, 45, 160],
            )
        ),
        1,
        500,
    )
    monthly_spend = np.round(plan_base_fee * (1.0 + 0.015 * active_users) + rng.normal(0, 12.0, size=n_rows), 2)
    monthly_spend = np.clip(monthly_spend, 19.0, 4500.0)

    api_calls_k = np.round(np.clip(rng.lognormal(mean=2.8, sigma=1.1, size=n_rows) * (active_users / 10.0), 0.2, 5000.0), 2)
    avg_latency_ms = np.round(np.clip(rng.lognormal(mean=4.4, sigma=0.45, size=n_rows), 18.0, 1800.0), 1)
    days_since_last_login = np.clip(rng.exponential(scale=8.5, size=n_rows).round().astype(int), 0, 90)
    support_tickets_90d = rng.poisson(lam=1.8 + 0.0018 * avg_latency_ms, size=n_rows)
    sla_breaches_90d = rng.binomial(n=np.clip(support_tickets_90d, 0, 15), p=0.22)
    nps_score = np.clip(
        np.round(7.8 - 0.35 * support_tickets_90d - 0.8 * sla_breaches_90d - 0.025 * days_since_last_login + rng.normal(0, 1.4, size=n_rows)),
        0,
        10,
    )
    onboarding_completed = rng.binomial(1, p=np.where(tenure_months > 3, 0.86, 0.62))

    # Realistic non-linear churn probability (~20% positive class) with threshold & interaction effects
    logit = (
        -2.55
        + np.where(contract == "Monthly", 1.05, np.where(contract == "Annual", -0.35, -1.05))
        + np.where(plan == "Starter", 0.30, np.where(plan == "Enterprise", -0.45, 0.0))
        + 0.032 * days_since_last_login
        + 0.18 * support_tickets_90d
        + 0.50 * sla_breaches_90d
        + 0.0012 * (avg_latency_ms - 120.0)
        - 0.028 * tenure_months
        - 0.20 * (nps_score - 6.0)
        - 0.55 * onboarding_completed
        # Realistic non-linear churn cliffs (captured well by GBT / RF)
        + np.where((contract == "Monthly") & (days_since_last_login > 18), 1.45, 0.0)
        + np.where((support_tickets_90d >= 4) & (nps_score <= 5), 1.35, 0.0)
        + np.where((tenure_months <= 6) & (onboarding_completed == 0), 1.25, 0.0)
        + np.where((avg_latency_ms > 350) & (sla_breaches_90d >= 1), 1.15, 0.0)
        + rng.normal(0, 0.50, size=n_rows)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churned = (rng.random(n_rows) < prob).astype(int)

    df = pd.DataFrame(
        {
            "account_id": [f"ACC-{i:06d}" for i in range(1, n_rows + 1)],
            "plan_tier": plan,
            "region": region,
            "contract_type": contract,
            "payment_method": payment,
            "tenure_months": tenure_months.astype(float),
            "active_users": active_users.astype(float),
            "monthly_spend_usd": monthly_spend,
            "api_calls_k": api_calls_k,
            "avg_latency_ms": avg_latency_ms,
            "days_since_last_login": days_since_last_login.astype(float),
            "support_tickets_90d": support_tickets_90d.astype(float),
            "sla_breaches_90d": sla_breaches_90d.astype(float),
            "nps_score": nps_score.astype(float),
            "onboarding_completed": onboarding_completed.astype(float),
            "churned": churned,
        }
    )

    # Inject realistic missing values (~4% in selected numeric columns) to justify Imputer in Pipeline
    for col, rate in [("nps_score", 0.06), ("avg_latency_ms", 0.04), ("api_calls_k", 0.03)]:
        mask = rng.random(n_rows) < rate
        df.loc[mask, col] = np.nan

    path = out_dir / "cloud_saas_churn.csv"
    df.to_csv(path, index=False)
    print(f"[DataGen] Saved {path} ({len(df):,} rows, churn rate={df['churned'].mean():.2%})")
    return path


def generate_rfm_dataset(n_rows: int, rng: np.random.Generator, out_dir: Path) -> Path:
    # 4 well-structured behavioral e-commerce personas
    weights = [0.22, 0.34, 0.24, 0.20]
    counts = rng.multinomial(n_rows, weights)
    segments = [
        # (name, recency_days, orders_12m, total_spend, avg_session_min, return_rate, discount_share)
        ("VIP Champions",      (6, 4),    (26, 6),  (4800, 950), (14.5, 3.2), (0.04, 0.02), (0.12, 0.06)),
        ("Loyal Regulars",     (22, 9),   (11, 3),  (1450, 350), (9.0, 2.5),  (0.08, 0.03), (0.28, 0.09)),
        ("Bargain Hunters",    (38, 14),  (7, 2.5), (620, 180),  (16.0, 4.0), (0.22, 0.06), (0.72, 0.11)),
        ("At-Risk / Dormant",  (125, 32), (2.2, 1), (240, 110),  (3.2, 1.4),  (0.14, 0.05), (0.35, 0.14)),
    ]

    frames = []
    idx_start = 1
    for count, (persona, rec, freq, mon, sess, ret, disc) in zip(counts, segments):
        chunk = pd.DataFrame(
            {
                "customer_id": [f"CUST-{i:06d}" for i in range(idx_start, idx_start + count)],
                "recency_days": np.clip(rng.normal(rec[0], rec[1], count), 1, 240).round(1),
                "orders_12m": np.clip(rng.normal(freq[0], freq[1], count), 1, 60).round(0),
                "total_spend_usd": np.clip(rng.normal(mon[0], mon[1], count), 25, 12000).round(2),
                "avg_session_min": np.clip(rng.normal(sess[0], sess[1], count), 0.5, 45).round(2),
                "return_rate": np.clip(rng.normal(ret[0], ret[1], count), 0.0, 0.65).round(3),
                "discount_order_share": np.clip(rng.normal(disc[0], disc[1], count), 0.0, 1.0).round(3),
                "true_persona": persona,  # Only for post-hoc demo verification, NEVER fed to K-Means!
            }
        )
        frames.append(chunk)
        idx_start += count

    df = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    # Small fraction of NaNs to demonstrate Imputer in clustering pipeline
    mask = rng.random(len(df)) < 0.025
    df.loc[mask, "avg_session_min"] = np.nan

    path = out_dir / "ecommerce_rfm.csv"
    df.to_csv(path, index=False)
    print(f"[DataGen] Saved {path} ({len(df):,} rows, 4 latent personas)")
    return path


def generate_tickets_dataset(n_rows: int, rng: np.random.Generator, out_dir: Path) -> Path:
    categories = {
        "Billing & Invoices": {
            "subjects": [
                "Duplicate charge on monthly invoice",
                "Need VAT invoice correction for Q3",
                "Credit card payment failed during renewal",
                "Unexpected overage fee on cloud storage bill",
                "Request to switch from monthly to annual billing",
                "Refund inquiry for cancelled enterprise seats",
            ],
            "terms": [
                "invoice", "vat", "billing", "refund", "payment", "credit card", "subscription",
                "renewal", "overage", "receipt", "wire transfer", "accounting", "charge", "pricing",
                "plan upgrade", "cost breakdown", "tax id", "auto-pay", "balance", "statement",
            ],
        },
        "Cloud Infrastructure & Outage": {
            "subjects": [
                "Kubernetes pods crashing with OOMKilled in eu-central",
                "High latency and 504 gateway timeout on production cluster",
                "Spark executor lost heartbeat during nightly ETL job",
                "Auto-scaling group failed to provision worker nodes",
                "Load balancer health check failing intermittently",
                "Persistent volume mount error after node restart",
            ],
            "terms": [
                "kubernetes", "cluster", "latency", "timeout", "504", "oomkilled", "pod", "node",
                "autoscaling", "load balancer", "cpu spike", "memory leak", "spark executor",
                "container", "docker", "downtime", "availability zone", "deployment", "helm", "outage",
            ],
        },
        "Identity & Security": {
            "subjects": [
                "SSO SAML login loop with Okta identity provider",
                "API token rotation broke CI/CD pipeline permissions",
                "MFA hardware key reset request for admin account",
                "Suspicious login alert from unrecognized IP address",
                "RBAC role lacks read access to production bucket",
                "TLS certificate expired on custom ingress domain",
            ],
            "terms": [
                "sso", "saml", "oauth", "rbac", "iam", "mfa", "2fa", "token", "jwt", "tls",
                "certificate", "firewall", "audit log", "unauthorized", "403 forbidden", "encryption",
                "kms", "secret", "password reset", "okta", "zero trust", "vulnerability",
            ],
        },
        "Data & Analytics Pipeline": {
            "subjects": [
                "Parquet schema evolution error in Spark streaming job",
                "SQL warehouse query timing out on billion-row join",
                "Kafka consumer lag growing on clickstream topic",
                "Delta table compaction failed with concurrent write conflict",
                "BI dashboard metrics mismatch after dbt model update",
                "ETL pipeline dropped null records in bronze layer",
            ],
            "terms": [
                "parquet", "delta lake", "kafka", "etl", "sql", "dataframe", "schema", "partition",
                "skew", "shuffle", "warehouse", "dbt", "airflow", "streaming", "checkpoint",
                "ingestion", "lineage", "aggregation", "jdbc", "catalog", "metastore",
            ],
        },
        "SDK & API Integration": {
            "subjects": [
                "Python SDK raises serialization error on nested JSON",
                "Webhook delivery retries failing with 422 validation error",
                "GraphQL mutation returns null pointer on batch request",
                "Rate limit 429 hit despite enterprise quota tier",
                "Java client library incompatible with JDK 21 runtime",
                "REST API pagination cursor skips records on page 3",
            ],
            "terms": [
                "sdk", "rest api", "webhook", "json", "graphql", "pagination", "rate limit", "429",
                "http", "endpoint", "payload", "client library", "python", "typescript", "openapi",
                "swagger", "serialization", "422", "curl", "header", "callback",
            ],
        },
    }

    generic_phrases = [
        "Hi support team, we observed this issue since this morning in our staging and production environments.",
        "Could you please investigate urgently and share root cause analysis with our engineering lead?",
        "This started right after our scheduled Friday release window and impacts multiple teams.",
        "We already checked logs and restarted the service twice without resolving the problem.",
        "Please advise on workaround steps and expected ETA for a permanent fix.",
        "Attached diagnostics bundle and correlation IDs from our monitoring dashboard.",
    ]

    generic_subjects = [
        "Urgent production incident reported by customer team",
        "Need engineering assistance with recurring service error",
        "Unexpected failure observed after Friday platform update",
        "Requesting root cause investigation for customer account",
        "Intermittent errors impacting enterprise workflow since morning",
    ]

    shared_cloud_terms = [
        "production", "staging", "timeout", "error", "alert", "metrics",
        "service", "region", "eu-central", "deployment", "api", "account", "logs",
    ]

    # Natural cross-team overlap pairs (mirrors real IT Ops ticket ambiguity)
    overlap_pairs = {
        "Cloud Infrastructure & Outage": "Data & Analytics Pipeline",
        "Data & Analytics Pipeline": "Cloud Infrastructure & Outage",
        "Identity & Security": "SDK & API Integration",
        "SDK & API Integration": "Identity & Security",
        "Billing & Invoices": "Identity & Security",
    }

    cat_names = list(categories.keys())
    cat_probs = [0.18, 0.24, 0.19, 0.21, 0.18]
    chosen_cats = rng.choice(cat_names, size=n_rows, p=cat_probs)

    rows = []
    for idx, cat in enumerate(chosen_cats, start=1):
        spec = categories[cat]
        # Mix specific & generic subjects + realistic cross-team terminology overlap
        if rng.random() < 0.30:
            subject = rng.choice(spec["subjects"])
        else:
            subject = rng.choice(generic_subjects)

        n_terms = int(rng.integers(2, 5))
        selected_terms = list(rng.choice(spec["terms"], size=n_terms, replace=False))
        shared_terms = list(rng.choice(shared_cloud_terms, size=int(rng.integers(2, 4)), replace=False))

        # 24% of tickets naturally cross team boundaries (e.g. Spark job OOMKilled on K8s)
        if rng.random() < 0.24:
            neighbor = overlap_pairs[cat]
            selected_terms.extend(rng.choice(categories[neighbor]["terms"], size=int(rng.integers(1, 3)), replace=False))

        # 4% realistic label noise / terse ambiguous user ticket
        if rng.random() < 0.04:
            other_cat = rng.choice([c for c in cat_names if c != cat])
            selected_terms = list(rng.choice(categories[other_cat]["terms"], size=2, replace=False))

        all_terms = selected_terms + shared_terms
        rng.shuffle(all_terms)
        boilerplate = rng.choice(generic_phrases)
        body = f"{subject}. {boilerplate} Details: {', '.join(all_terms)}."
        priority = rng.choice(["Low", "Medium", "High", "Critical"], p=[0.20, 0.42, 0.28, 0.10])
        rows.append((f"TKT-{idx:06d}", priority, body, cat))

    df = pd.DataFrame(rows, columns=["ticket_id", "priority", "text", "category"])
    path = out_dir / "it_support_tickets.csv"
    df.to_csv(path, index=False)
    print(f"[DataGen] Saved {path} ({len(df):,} rows, {len(cat_names)} classes)")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate datasets for Spark ML presentation demos.")
    parser.add_argument("--scale", type=float, default=1.0, help="Dataset size multiplier (default: 1.0)")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR, help="Output directory for CSV files")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    generate_churn_dataset(int(40_000 * args.scale), rng, args.out_dir)
    generate_rfm_dataset(int(25_000 * args.scale), rng, args.out_dir)
    generate_tickets_dataset(int(18_000 * args.scale), rng, args.out_dir)


if __name__ == "__main__":
    main()
