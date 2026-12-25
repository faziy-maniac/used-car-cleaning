import pandas as pd

def log_step(name, before, after):
    print(f"{name:45s} rows before: {before:6d}  after: {after:6d}")

def to_num(s):
    t = s.astype(str).str.replace(",", "")
    return pd.to_numeric(t.str.extract(r"(-?\d+(?:\.\d+)?)")[0], errors="coerce")

def owner_col(df):
    return [c for c in df.columns if c.startswith("owner")][0]

def clean_listings(df):
    df = df.copy()
    n = len(df); df = df.drop_duplicates()
    log_step("1. exact duplicates", n, len(df))

    n = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "listing_id"])
    log_step("2. re-posted listings", n, len(df))

    n = len(df)
    cats = ["make", "body_type", "fuel", "transmission", "city", "seller_type"]
    for c in cats:
        df[c] = df[c].str.strip()
    df["fuel"] = df["fuel"].str.title().replace({"Cng": "CNG"})
    df["transmission"] = df["transmission"].str.lower().map(
        {"m": "Manual", "manual": "Manual", "a": "Automatic", "automatic": "Automatic"})
    df["city"] = df["city"].str.title().replace(
        {"Bangalore": "Bengaluru", "Bombay": "Mumbai", "Madras": "Chennai",
         "Calcutta": "Kolkata", "Gurgaon": "Gurugram", "New Delhi": "Delhi"})
    df["seller_type"] = df["seller_type"].str.title()
    df[cats] = df[cats].fillna("Unknown")
    log_step("3. fix labels", n, len(df))

    n = len(df)
    own = owner_col(df)
    df[own] = df[own].astype(str).str.lower().replace(
        {"first": "1", "second": "2", "third": "3", "fourth": "4"}, regex=True)
    for c in ["year", "km_driven", "engine_cc", "mileage_kmpl", "price_lakh", own]:
        df[c] = to_num(df[c])
    log_step("4. fix types", n, len(df))

    n = len(df)
    # price is the target, so bad or missing prices are dropped, not filled
    df = df[(df["price_lakh"] >= 0.1) & (df["price_lakh"] <= 100)]
    df = df[df["year"].between(1990, 2026)].copy()
    # impossible km: keep the car, blank the km
    df.loc[~df["km_driven"].between(0, 500000), "km_driven"] = float("nan")
    log_step("5. impossible values and outliers", n, len(df))

    n = len(df)
    ev = df["fuel"] == "Electric"
    df.loc[ev, ["engine_cc", "mileage_kmpl"]] = 0  # no engine
    for c in ["km_driven", "engine_cc", "mileage_kmpl", own]:
        df[c] = df[c].fillna(df.groupby("fuel")[c].transform("median"))
        df[c] = df[c].fillna(df[c].median())
    log_step("6. fill missing values", n, len(df))
    return df

def add_features(df):
    df = df.copy()
    df["car_age"] = 2026 - df["year"]
    df["km_per_year"] = df["km_driven"] / df["car_age"].clip(lower=1)
    df["age_group"] = pd.cut(df["car_age"], [-1, 3, 7, 12, 100],
                             labels=["new", "mid", "old", "very_old"])
    df["is_first_owner"] = (df[owner_col(df)] == 1).astype(int)
    return df

def encode_and_scale(df):
    df = pd.get_dummies(df, columns=["make", "body_type", "fuel", "transmission",
                        "city", "seller_type", "age_group"], dtype=int)
    for c in ["km_driven", "engine_cc", "mileage_kmpl", "car_age",
              "km_per_year", owner_col(df)]:
        df[c] = (df[c] - df[c].mean()) / df[c].std()
    return df

if __name__ == "__main__":
    raw = pd.read_csv("used_car_listings.csv")
    clean = encode_and_scale(add_features(clean_listings(raw)))
    clean.to_csv("used_car_listings_clean.csv", index=False)
    print("Missing left:", clean.isna().sum().sum(), "Shape:", clean.shape)