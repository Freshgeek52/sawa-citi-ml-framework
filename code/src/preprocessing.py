"""
Preprocessing pipeline for Sawa Citi Supermarket transaction data.

Loads the two raw Excel files (BROOD HQ — March 2026; Kisimenti — March–May 2026),
cleans them, and produces three ready-to-model artefacts:
  - rfm.csv          : RFM features per named customer (Track A)
  - baskets.csv      : Basket-level features + purchase-intent label (Track B)
  - interactions.csv : Customer × product interaction counts (Track C)
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
RAW  = ROOT / "code" / "data" / "raw"
PROC = ROOT / "code" / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

BROOD_FILE    = RAW / "BROOD SALES MARCH  2026 H Q.xlsx"
KISIMENTI_FILE = RAW / "KISIMENTI SALES 3 MONTHS.xls"

# Reference date for Recency computation (day after last transaction)
REFERENCE_DATE = pd.Timestamp("2026-06-01")

# Anonymous partner labels to exclude from RFM / recommendation tracks
ANONYMOUS = {"retail", "default partner", "default group", "nan", ""}


# ── Helpers ────────────────────────────────────────────────────────────────

def _parse_date(series: pd.Series) -> pd.Series:
    """Convert DD.MM.YYYY strings to Timestamps."""
    return pd.to_datetime(series, format="%d.%m.%Y", errors="coerce")


def _clean_partner(s) -> str:
    """Normalise partner names."""
    if pd.isna(s):
        return "UNKNOWN"
    return str(s).strip()


def _customer_type(partner: str) -> int:
    """
    0 = anonymous (retail / walk-in)
    1 = named individual
    2 = business / organisation
    """
    lower = partner.lower()
    if lower in ANONYMOUS or lower == "unknown":
        return 0
    # Phone-number pattern
    if re.fullmatch(r"[\d\s\+\-]{7,15}", partner.strip()):
        return 1
    # All-caps + spaces with no numbers → likely a business
    if partner.isupper() or any(w in lower for w in ["ltd", "bank", "hotel",
                                                       "cafe", "logistics",
                                                       "freight", "tech",
                                                       "groceries"]):
        return 2
    return 1


def _extract_category(group_str) -> str:
    """Extract short product category from the full Group string."""
    if pd.isna(group_str):
        return "OTHER"
    g = str(group_str).upper()
    if "BREAD & BAGUETTES" in g or "BREAD VARIETIES" in g or "BREAD & BUNS" in g:
        return "BREAD"
    if "CROISSANTS" in g or "PASTRIES" in g:
        return "PASTRY"
    if "BIRTHDAY CAKES" in g or "CAKES" in g:
        return "CAKE"
    if "SAVORY" in g or "SAMOSA" in g or "BOULETTE" in g:
        return "SAVORY"
    if "COOKIES" in g or "MUFFINS" in g:
        return "COOKIE"
    if "SANDWICH" in g:
        return "SANDWICH"
    if "COFFEE" in g or "TEA" in g or "VISTA" in g or "CAFE" in g:
        return "BEVERAGE"
    if "CHICKEN" in g or "ROASTED" in g:
        return "CHICKEN"
    if "NEW PRODUCTS" in g or "BSP" in g:
        return "SPECIALTY"
    if "SAWACITI" in g:
        return "SAWACITI"
    return "OTHER"


# ── Loader ─────────────────────────────────────────────────────────────────

def load_raw() -> pd.DataFrame:
    """Load and merge both raw Excel files into a single cleaned DataFrame."""

    def _read(path: Path, location_label: str) -> pd.DataFrame:
        sheet = "Microinvest"
        df = pd.read_excel(path, sheet_name=sheet, header=2)

        # Rename duplicate 'Group' columns
        cols = list(df.columns)
        seen = {}
        renamed = []
        for c in cols:
            key = str(c)
            if key in seen:
                seen[key] += 1
                renamed.append(f"{key}_{seen[key]}")
            else:
                seen[key] = 0
                renamed.append(key)
        df.columns = renamed

        # Keep only sale rows with valid item names
        df = df[df["Operation"] == "Sale"].copy()
        df = df.dropna(subset=["Item", "Sale amount"])

        # Force numeric columns
        for col in ["Quantity", "Sale price", "Sale amount"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df[df["Quantity"] > 0].copy()
        df = df[df["Sale amount"] > 0].copy()

        # Standardise column selection
        keep = ["Document No.", "Date", "Code", "Item",
                "Group", "Partner", "Location",
                "Quantity", "Sale price", "Sale amount", "Operation"]
        df = df[[c for c in keep if c in df.columns]].copy()

        df["store"] = location_label
        return df

    brood  = _read(BROOD_FILE,    "HQ")
    kisim  = _read(KISIMENTI_FILE, "KISIMENTI")
    df = pd.concat([brood, kisim], ignore_index=True)

    # Parse date
    df["date"] = _parse_date(df["Date"].astype(str))
    df = df.dropna(subset=["date"])
    df["day_of_week"]   = df["date"].dt.dayofweek       # 0=Monday
    df["is_weekend"]    = (df["day_of_week"] >= 5).astype(int)
    df["week_of_month"] = df["date"].apply(lambda d: (d.day - 1) // 7 + 1)
    df["month"]         = df["date"].dt.month

    # Clean partner
    df["partner"] = df["Partner"].apply(_clean_partner)
    df["customer_type"] = df["partner"].apply(_customer_type)

    # Product category
    df["category"] = df["Group"].apply(_extract_category)

    # Item name cleanup
    df["item"] = df["Item"].astype(str).str.strip().str.upper()

    df = df.rename(columns={
        "Document No.": "transaction_id",
        "Quantity":     "quantity",
        "Sale price":   "unit_price",
        "Sale amount":  "line_total",
    })

    return df


# ── RFM builder (Track A) ───────────────────────────────────────────────────

def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute RFM per named customer.
    Returns raw RFM + scaled features ready for K-Means.
    """
    # Only named customers
    named = df[df["customer_type"] > 0].copy()

    rfm = (
        named.groupby("partner")
        .agg(
            last_purchase=("date", "max"),
            frequency=("date", lambda x: x.dt.date.nunique()),
            monetary=("line_total", "sum"),
            num_transactions=("transaction_id", "nunique"),
            num_products=("item", "nunique"),
            avg_basket=("line_total", "mean"),
        )
        .reset_index()
    )
    rfm["recency"] = (REFERENCE_DATE - rfm["last_purchase"]).dt.days

    # Drop customers with only one line item (may be data entry artefacts)
    rfm = rfm[rfm["num_transactions"] >= 1].copy()

    # Log-transform monetary and frequency to reduce skewness before scaling
    # (standard practice for heavily right-skewed RFM distributions)
    rfm["log_monetary"]  = np.log1p(rfm["monetary"])
    rfm["log_frequency"] = np.log1p(rfm["frequency"])

    features = ["recency", "log_frequency", "log_monetary"]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(rfm[features])
    rfm["recency_scaled"]    = scaled[:, 0]
    rfm["frequency_scaled"]  = scaled[:, 1]
    rfm["monetary_scaled"]   = scaled[:, 2]

    rfm.to_csv(PROC / "rfm.csv", index=False)
    print(f"[preprocessing] RFM saved: {len(rfm)} customers")
    return rfm


# ── Basket builder (Track B) ────────────────────────────────────────────────

def build_baskets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate to basket (transaction) level and engineer features.
    Target: high_value_basket = 1 if basket total >= 75th percentile.
    """
    cat_dummies = pd.get_dummies(df[["transaction_id", "category"]],
                                  columns=["category"], prefix="cat")
    cat_agg = cat_dummies.groupby("transaction_id").max().reset_index()

    baskets = (
        df.groupby("transaction_id")
        .agg(
            date=("date", "first"),
            store=("store", "first"),
            partner=("partner", "first"),
            customer_type=("customer_type", "first"),
            day_of_week=("day_of_week", "first"),
            is_weekend=("is_weekend", "first"),
            week_of_month=("week_of_month", "first"),
            month=("month", "first"),
            num_line_items=("item", "count"),
            total_quantity=("quantity", "sum"),
            avg_unit_price=("unit_price", "mean"),
            max_unit_price=("unit_price", "max"),
            min_unit_price=("unit_price", "min"),
            basket_total=("line_total", "sum"),
            category_diversity=("category", "nunique"),
            unique_products=("item", "nunique"),
        )
        .reset_index()
    )

    baskets = baskets.merge(cat_agg, on="transaction_id", how="left")

    # Binary target
    threshold = baskets["basket_total"].quantile(0.75)
    baskets["high_value"] = (baskets["basket_total"] >= threshold).astype(int)

    # Store as binary
    baskets["store_kisimenti"] = (baskets["store"] == "KISIMENTI").astype(int)

    baskets.to_csv(PROC / "baskets.csv", index=False)
    print(f"[preprocessing] Baskets saved: {len(baskets)} transactions | "
          f"threshold={threshold:.0f} RWF | "
          f"high_value rate={baskets['high_value'].mean():.1%}")
    return baskets


# ── Interaction matrix (Track C) ───────────────────────────────────────────

def build_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Named customer × item interaction matrix (quantity-weighted).
    Saved as long-format CSV for flexible use.
    """
    named = df[df["customer_type"] > 0].copy()

    interactions = (
        named.groupby(["partner", "item"])["quantity"]
        .sum()
        .reset_index()
        .rename(columns={"quantity": "total_qty"})
    )
    # Only keep partners and items that appear at least twice (noise filter)
    partner_counts = interactions.groupby("partner")["item"].count()
    item_counts    = interactions.groupby("item")["partner"].count()

    active_partners = partner_counts[partner_counts >= 2].index
    active_items    = item_counts[item_counts >= 2].index

    interactions = interactions[
        interactions["partner"].isin(active_partners) &
        interactions["item"].isin(active_items)
    ].copy()

    interactions.to_csv(PROC / "interactions.csv", index=False)
    print(f"[preprocessing] Interactions saved: "
          f"{interactions['partner'].nunique()} customers × "
          f"{interactions['item'].nunique()} products | "
          f"{len(interactions)} non-zero entries")
    return interactions


# ── Entry point ────────────────────────────────────────────────────────────

def run():
    print("=" * 60)
    print("PREPROCESSING — Sawa Citi Supermarket")
    print("=" * 60)

    df = load_raw()
    print(f"[preprocessing] Raw transactions: {len(df):,} line items | "
          f"{df['transaction_id'].nunique():,} baskets | "
          f"{df['partner'].nunique():,} partners | "
          f"{df['item'].nunique():,} products")
    print(f"[preprocessing] Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"[preprocessing] Stores: {df['store'].value_counts().to_dict()}")

    # Save full cleaned data
    df.to_csv(PROC / "transactions.csv", index=False)
    print(f"[preprocessing] Full transactions saved.")

    rfm          = build_rfm(df)
    baskets      = build_baskets(df)
    interactions = build_interactions(df)

    print("\n[preprocessing] Done. Files written to:", PROC)
    return df, rfm, baskets, interactions


if __name__ == "__main__":
    run()
