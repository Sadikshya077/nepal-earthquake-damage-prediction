"""Prediction logic for the earthquake damage app (no Streamlit code here, so it can be tested on its own)."""
import pandas as pd

GRADES = {1: "Low damage", 2: "Medium damage", 3: "Almost destroyed"}
# Short names used in the notebook's saved summaries
NB_LABELS = {1: "Low", 2: "Medium", 3: "Destruction"}

MATERIALS = {
    "mud_mortar_stone": "Stone with mud mortar",
    "adobe_mud": "Adobe / mud",
    "stone_flag": "Stone flag",
    "mud_mortar_brick": "Brick with mud mortar",
    "cement_mortar_stone": "Stone with cement mortar",
    "cement_mortar_brick": "Brick with cement mortar",
    "timber": "Timber",
    "bamboo": "Bamboo",
    "rc_non_engineered": "Reinforced concrete (non-engineered)",
    "rc_engineered": "Reinforced concrete (engineered)",
    "other": "Other",
}
SECONDARY_USES = {
    "agriculture": "Agriculture", "hotel": "Hotel", "rental": "Rental", "institution": "Institution",
    "school": "School", "industry": "Industry", "health_post": "Health post",
    "gov_office": "Government office", "use_police": "Police", "other": "Other",
}
CATEGORY_NAMES = {
    "foundation_type": "Foundation type", "roof_type": "Roof type",
    "ground_floor_type": "Ground floor type", "other_floor_type": "Upper floor type",
    "land_surface_condition": "Land surface", "position": "Position (attached/detached)",
    "plan_configuration": "Plan shape", "legal_ownership_status": "Ownership status",
}


def add_features(X: pd.DataFrame, assets: dict) -> pd.DataFrame:
    """Same feature engineering as Section 4 of the notebook."""
    X = X.copy()
    X["age_unknown"] = (X["age"] == 995).astype(int)
    X["age"] = X["age"].replace(995, assets["age_fill"])
    X["n_materials"] = X[[c for c in X.columns if c.startswith("has_superstructure_")]].sum(axis=1)
    X["area_per_floor"] = X["area_percentage"] / X["count_floors_pre_eq"].clip(lower=1)
    X["height_per_floor"] = X["height_percentage"] / X["count_floors_pre_eq"].clip(lower=1)
    for g, counts in assets["geo_counts"].items():
        X[g + "_count"] = X[g].map(counts).fillna(0)
    return X[assets["feature_columns"]]


def building_row(inp: dict, assets: dict) -> pd.DataFrame:
    """Turn the form inputs into one row with the original survey columns."""
    row = {c: 0 for c in assets["raw_columns"]}
    row.update({
        "geo_level_1_id": inp["geo1"], "geo_level_2_id": inp["geo2"], "geo_level_3_id": inp["geo3"],
        "count_floors_pre_eq": inp["floors"],
        "age": 995 if inp["age_unknown"] else inp["age"],
        "area_percentage": inp["area"], "height_percentage": inp["height"],
        "count_families": inp["families"],
    })
    for c in CATEGORY_NAMES:
        row[c] = inp[c]
    for m in inp["materials"]:
        row[f"has_superstructure_{m}"] = 1
    for u in inp["uses"]:
        row[f"has_secondary_use_{u}"] = 1
    row["has_secondary_use"] = int(len(inp["uses"]) > 0)
    return pd.DataFrame([row])[assets["raw_columns"]]


def predict_proba(model, assets: dict, raw: pd.DataFrame) -> pd.DataFrame:
    """Probabilities for each damage grade, one row per building."""
    p = model.predict_proba(add_features(raw, assets))
    return pd.DataFrame(p, columns=[GRADES[c] for c in model.classes_], index=raw.index)


def what_if_materials(model, assets: dict, raw: pd.DataFrame) -> pd.DataFrame:
    """Rebuild simulator: chance of near-destruction if this building, in the same place and with the same
    size, were rebuilt new with stronger construction (walls + the foundation/roof/floors typical for it)."""
    options = {"Your building (as entered)": None,
               "Rebuilt new: brick with cement mortar": "cement_mortar_brick",
               "Rebuilt new: engineered reinforced concrete": "rc_engineered"}
    rows = []
    for label, material in options.items():
        r = raw.copy()
        if material:
            for c in [c for c in r.columns if c.startswith("has_superstructure_")]:
                r[c] = 0
            r[f"has_superstructure_{material}"] = 1
            for col, val in assets["material_typical"][material].items():
                r[col] = val
            r["age"] = 0
        rows.append({"Scenario": label, "Chance of being almost destroyed":
                     predict_proba(model, assets, r)[GRADES[3]].iloc[0]})
    return pd.DataFrame(rows)


def risk_facts(inp: dict, assets: dict) -> list[str]:
    """Plain-language facts from the survey about this kind of building (not the model's reasoning)."""
    avg = assets["class_share"][3]
    facts = []
    region = next(r for r in assets["region_damage"] if r["geo_level_1_id"] == inp["geo1"])
    facts.append(f"In region {inp['geo1']}, **{region[NB_LABELS[3]]:.0%}** of surveyed buildings were almost "
                 f"destroyed (average across all regions: {avg:.0%}).")
    rates = {m["material"]: m["severe_rate"] for m in assets["material_rates"]}
    for m in inp["materials"]:
        if m in rates:
            facts.append(f"Walls of **{MATERIALS[m].lower()}**: {rates[m]:.0%} of such buildings were almost destroyed.")
    f_rate = assets["cat_severe"]["foundation_type"].get(inp["foundation_type"])
    if f_rate is not None:
        facts.append(f"Foundation type **{inp['foundation_type']}**: {f_rate:.0%} of such buildings were almost destroyed.")
    return facts


def check_batch(df: pd.DataFrame, assets: dict) -> list[str]:
    """Columns missing from an uploaded CSV."""
    return [c for c in assets["raw_columns"] if c not in df.columns]
