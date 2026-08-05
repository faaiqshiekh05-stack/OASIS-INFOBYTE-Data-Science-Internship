
"""
generate_dataset.py
--------------------
Generates a synthetic 'used car' dataset styled after the well-known
CarDekho used-car listings dataset (name, year, selling_price, km_driven,
fuel, seller_type, transmission, owner).

NOTE ON DATA SOURCE:
This sandbox has no internet access, so the real Kaggle CarDekho CSV
could not be downloaded directly. Instead, this script generates a
synthetic dataset with the SAME COLUMN SCHEMA and realistic statistical
relationships (older cars are cheaper, higher mileage lowers price,
diesel/automatic often costs more, premium brands cost more, etc.).
Messiness (nulls, duplicates, inconsistent text casing) is injected on
purpose so the notebook has real cleaning work to do.

To use the ACTUAL Kaggle dataset instead, download "Vehicle dataset"
from https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho
and save it as data/car_data_raw.csv with the same column names used below
-- the rest of the notebook will work unchanged.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

N = 2000

# Brand -> (list of models, base price in lakhs INR, popularity weight)
brand_catalog = {
    "Maruti":     (["Swift", "Baleno", "Alto", "Dzire", "Wagon R", "Ertiga"], 6.0, 22),
    "Hyundai":    (["i10", "i20", "Creta", "Verna", "Venue", "Santro"], 7.5, 18),
    "Honda":      (["City", "Amaze", "Jazz", "WR-V"], 8.5, 10),
    "Toyota":     (["Innova", "Fortuner", "Etios", "Glanza"], 12.0, 8),
    "Ford":       (["EcoSport", "Figo", "Endeavour"], 8.0, 6),
    "Mahindra":   (["XUV500", "Scorpio", "Bolero", "Thar"], 9.5, 8),
    "Tata":       (["Tiago", "Nexon", "Altroz", "Harrier"], 7.0, 9),
    "Renault":    (["Kwid", "Duster", "Triber"], 5.5, 5),
    "Chevrolet":  (["Beat", "Cruze", "Spark"], 5.0, 3),
    "Volkswagen": (["Polo", "Vento", "Ameo"], 7.5, 4),
    "Skoda":      (["Rapid", "Octavia", "Superb"], 10.0, 3),
    "BMW":        (["3 Series", "5 Series", "X1"], 35.0, 2),
    "Audi":       (["A4", "A6", "Q3"], 38.0, 1),
    "Mercedes-Benz": (["C-Class", "E-Class", "GLA"], 40.0, 1),
}

brands = list(brand_catalog.keys())
weights = np.array([v[2] for v in brand_catalog.values()], dtype=float)
weights = weights / weights.sum()

fuel_types = ["Petrol", "Diesel", "CNG", "LPG"]
fuel_weights = [0.55, 0.35, 0.08, 0.02]
seller_types = ["Individual", "Dealer", "Trustmark Dealer"]
seller_weights = [0.6, 0.32, 0.08]
transmissions = ["Manual", "Automatic"]
owners = ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"]
owner_weights = [0.62, 0.27, 0.08, 0.03]

rows = []
for i in range(N):
    brand = rng.choice(brands, p=weights)
    models, base_price, _ = brand_catalog[brand]
    model = rng.choice(models)
    year = int(rng.integers(2003, 2021))
    age = 2021 - year

    fuel = rng.choice(fuel_types, p=fuel_weights)
    seller_type = rng.choice(seller_types, p=seller_weights)
    transmission = rng.choice(transmissions, p=[0.86, 0.14] if base_price < 15 else [0.55, 0.45])
    owner = rng.choice(owners, p=owner_weights)

    km_driven = int(max(500, rng.normal(15000 + age * 8000, 12000)))

    # ---- price model (roughly mimics real depreciation curves) ----
    price_lakh = base_price
    price_lakh *= (0.86 ** age)                       # depreciation with age
    price_lakh *= (1 - min(km_driven, 250000) / 900000)  # mileage penalty
    if fuel == "Diesel":
        price_lakh *= 1.08
    elif fuel == "CNG":
        price_lakh *= 0.95
    elif fuel == "LPG":
        price_lakh *= 0.9
    if transmission == "Automatic":
        price_lakh *= 1.15
    owner_penalty = {"First Owner": 1.0, "Second Owner": 0.92,
                      "Third Owner": 0.85, "Fourth & Above Owner": 0.75}
    price_lakh *= owner_penalty[owner]
    price_lakh *= rng.normal(1.0, 0.08)  # noise
    price_lakh = max(0.5, price_lakh)

    selling_price = int(price_lakh * 100000)  # convert lakhs -> rupees

    name = f"{brand} {model}"

    rows.append({
        "name": name,
        "year": year,
        "selling_price": selling_price,
        "km_driven": km_driven,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
    })

df = pd.DataFrame(rows)

# ------------------------------------------------------------------
# Inject realistic messiness for the cleaning step of the checklist
# ------------------------------------------------------------------

# 1) Inconsistent categorical casing/spacing ("Petrol" vs "petrol" vs "PETROL ")
def messy_case(val, rng_local):
    r = rng_local.random()
    if r < 0.15:
        return val.lower()
    elif r < 0.25:
        return val.upper()
    elif r < 0.30:
        return f" {val} "
    return val

df["fuel"] = [messy_case(v, rng) for v in df["fuel"]]
df["transmission"] = [messy_case(v, rng) for v in df["transmission"]]
df["seller_type"] = [messy_case(v, rng) for v in df["seller_type"]]

# 2) Duplicate rows (~3%)
dup_idx = rng.choice(df.index, size=int(N * 0.03), replace=False)
df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

# 3) Null values scattered across a few columns (~2-4% each)
for col, frac in [("km_driven", 0.03), ("fuel", 0.02), ("seller_type", 0.015), ("year", 0.01)]:
    null_idx = rng.choice(df.index, size=int(len(df) * frac), replace=False)
    df.loc[null_idx, col] = np.nan

# 4) Shuffle rows so duplicates aren't neatly at the bottom
df = df.sample(frac=1, random_state=7).reset_index(drop=True)

df.to_csv("data/car_data_raw.csv", index=False)
print(f"Generated data/car_data_raw.csv with {len(df)} rows and {df.shape[1]} columns.")
print(df.head())
