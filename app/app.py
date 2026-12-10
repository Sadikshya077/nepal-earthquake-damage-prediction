"""
Nepal Earthquake Damage Predictor: Streamlit web app
Run:  streamlit run app.py
Needs earthquake_damage_model.joblib and app_assets.joblib (made by the notebook) in the same folder.
"""
from pathlib import Path
import altair as alt
import joblib
import pandas as pd
import streamlit as st

from core import (GRADES, NB_LABELS, MATERIALS, SECONDARY_USES, CATEGORY_NAMES,
                  building_row, predict_proba, what_if_materials, risk_facts, check_batch)

HERE = Path(__file__).parent
GRADE_COLORS = {GRADES[1]: "#4C9F70", GRADES[2]: "#F2A541", GRADES[3]: "#C8553D"}

st.set_page_config(page_title="Nepal Earthquake Damage Predictor", page_icon="🏠", layout="wide")


def hbar(df, label, value, color, fmt=".0%", title=None):
    """Horizontal bar chart that keeps the row order of df, with value labels."""
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X(f"{value}:Q", title=title or value, axis=alt.Axis(format=fmt)),
        tooltip=[alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q", format=fmt)])
    chart = base.mark_bar(color=color, cornerRadiusEnd=3) + base.mark_text(align="left", dx=4).encode(
        text=alt.Text(f"{value}:Q", format=fmt))
    st.altair_chart(chart.properties(width="container", height=30 * len(df) + 30))


@st.cache_resource
def load():
    model = joblib.load(HERE / "earthquake_damage_model.joblib")
    assets = joblib.load(HERE / "app_assets.joblib")
    return model, assets


try:
    model, assets = load()
except FileNotFoundError:
    st.error("Model files not found. Run the notebook first, then put `earthquake_damage_model.joblib` "
             "and `app_assets.joblib` in the same folder as `app.py`.")
    st.stop()

regions = {r["geo_level_1_id"]: r for r in assets["region_damage"]}
region_ids = sorted(regions)
worst_region = max(region_ids, key=lambda g: regions[g][NB_LABELS[3]])
safest_region = max(region_ids, key=lambda g: regions[g][NB_LABELS[1]])


def first_children(g1):
    """The most populated area and sub-area of a region (typical places, used for the examples)."""
    c2, c3 = assets["geo_counts"]["geo_level_2_id"], assets["geo_counts"]["geo_level_3_id"]
    g2 = max(assets["geo_tree_1_2"][g1], key=lambda g: c2.get(g, 0))
    return g2, max(assets["geo_tree_2_3"][g2], key=lambda g: c3.get(g, 0))


# ---------- example buildings ----------
def preset(g1, **kw):
    g2, g3 = first_children(g1)
    base = dict(geo1=g1, geo2=g2, geo3=g3, floors=2, age=20, age_unknown=False, area=7, height=5,
                families=1, materials=["mud_mortar_stone"], uses=[], **assets["cat_default"])
    base.update(kw)
    return base


PRESETS = {
    "Typical village house (stone and mud)": preset(worst_region, floors=2, age=40,
                                                    materials=["mud_mortar_stone", "timber"]),
    "Modern concrete house (engineered RC)": preset(safest_region, floors=2, age=5, area=9, height=6,
                                                    materials=["rc_engineered"],
                                                    foundation_type="i", ground_floor_type="v",
                                                    roof_type="x", other_floor_type="s"),
    "Old adobe house": preset(worst_region, floors=1, age=80, materials=["adobe_mud"]),
}
PRESETS = {k: {f: v for f, v in p.items() if not (f in assets["cat_options"] and v not in assets["cat_options"][f])}
           for k, p in PRESETS.items()}


def apply_preset():
    name = st.session_state["preset"]
    if name in PRESETS:
        st.session_state.update(PRESETS[name])


if "geo1" not in st.session_state:
    st.session_state.update(PRESETS["Typical village house (stone and mud)"])
    st.session_state["preset"] = "Typical village house (stone and mud)"

# ---------- header ----------
st.title("🏠 Nepal Earthquake Damage Predictor")
st.caption("Predicts how badly a building would be damaged in an earthquake like the 2015 Gorkha earthquake, "
           f"using a model trained on {assets['n_buildings']:,} surveyed buildings.")

tab_predict, tab_batch, tab_insights, tab_model, tab_about = st.tabs(
    ["🔮 Predict a building", "📄 Predict many (CSV)", "📊 What the data shows", "🧠 How good is the model", "ℹ️ About"])

# ---------- 1. single prediction ----------
with tab_predict:
    st.selectbox("Start from an example building, then change anything:", list(PRESETS),
                 key="preset", on_change=apply_preset)

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.subheader("📍 Location")
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Region (geo level 1)", region_ids, key="geo1",
                     format_func=lambda g: f"{g}  ({regions[g][NB_LABELS[3]]:.0%} destroyed)")
        g2_opts = assets["geo_tree_1_2"][st.session_state["geo1"]]
        if st.session_state.get("geo2") not in g2_opts:
            st.session_state["geo2"] = g2_opts[0]
        c2.selectbox("Area (geo level 2)", g2_opts, key="geo2")
        g3_opts = assets["geo_tree_2_3"][st.session_state["geo2"]]
        if st.session_state.get("geo3") not in g3_opts:
            st.session_state["geo3"] = g3_opts[0]
        c3.selectbox("Sub-area (geo level 3)", g3_opts, key="geo3")
        st.caption("Real place names are hidden in the dataset; regions are numbered. "
                   "The % shows how many buildings in that region were almost destroyed in 2015.")

        st.subheader("🏗️ Building")
        c1, c2 = st.columns(2)
        c1.slider("Number of floors", 1, 9, key="floors")
        c2.slider("Families living in it", 0, 9, key="families")
        c1.slider("Age (years)", 0, 200, key="age", disabled=st.session_state["age_unknown"])
        c2.checkbox("Age unknown / very old", key="age_unknown")
        c1.slider("Footprint size (relative, 1–100)", 1, 100, key="area")
        c2.slider("Height (relative, 1–32)", 1, 32, key="height")

        st.subheader("🧱 Wall materials")
        st.multiselect("What are the walls made of? (choose all that apply)", list(MATERIALS),
                       format_func=MATERIALS.get, key="materials")

        with st.expander("Structure details (foundation, roof, floors…)"):
            st.caption("The survey hides these types behind letters. The % next to each letter shows how many "
                       "buildings of that type were almost destroyed.")
            cols = st.columns(2)
            for i, c in enumerate(CATEGORY_NAMES):
                rates = assets["cat_severe"][c]
                cols[i % 2].selectbox(CATEGORY_NAMES[c], assets["cat_options"][c], key=c,
                                      format_func=lambda v, r=rates: f"{v}  ({r.get(v, 0):.0%} destroyed)")
        with st.expander("Other uses of the building"):
            st.multiselect("Also used as…", list(SECONDARY_USES), format_func=SECONDARY_USES.get, key="uses")

    inp = {k: st.session_state[k] for k in
           ["geo1", "geo2", "geo3", "floors", "age", "age_unknown", "area", "height", "families",
            "materials", "uses", *CATEGORY_NAMES]}

    with right:
        st.subheader("Prediction")
        if not inp["materials"]:
            st.info("Choose at least one wall material to get a prediction.")
        else:
            raw = building_row(inp, assets)
            proba = predict_proba(model, assets, raw).iloc[0]
            grade = proba.idxmax()
            box = {GRADES[1]: st.success, GRADES[2]: st.warning, GRADES[3]: st.error}[grade]
            box(f"### {grade}\nThe model is **{proba.max():.0%}** confident.")

            chart = pd.DataFrame({"Damage grade": proba.index, "Probability": proba.values})
            hbar(chart, "Damage grade", "Probability", "#3A6EA5")

            st.markdown("**What the survey says about buildings like this**")
            for f in risk_facts(inp, assets):
                st.markdown(f"- {f}")

            st.markdown("**🔧 Rebuild simulator: same place and size, built new with stronger construction**")
            wi = what_if_materials(model, assets, raw)
            hbar(wi, "Scenario", "Chance of being almost destroyed", "#C8553D")
            drop = wi.iloc[0, 1] - wi.iloc[2, 1]
            if drop > 0.05:
                st.caption(f"Rebuilding with engineered reinforced concrete would cut the chance of near-destruction "
                           f"by about **{drop * 100:.0f} percentage points** for this building.")
            st.caption("⚠️ A learning project, not an engineering assessment. "
                       "Always consult a qualified structural engineer.")

# ---------- 2. batch prediction ----------
with tab_batch:
    st.subheader("Predict many buildings at once")
    st.write("Upload a CSV with the same columns as the survey file `train_values.csv` "
             "(for example DrivenData's `test_values.csv`). You'll get a damage prediction for every row.")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        missing = check_batch(data, assets)
        if missing:
            st.error(f"Missing columns: {', '.join(missing[:10])}{' …' if len(missing) > 10 else ''}")
        else:
            with st.spinner(f"Predicting {len(data):,} buildings…"):
                probs = predict_proba(model, assets, data[assets["raw_columns"]])
            out = pd.DataFrame({"building_id": data["building_id"]} if "building_id" in data else {})
            out["predicted_damage"] = probs.idxmax(axis=1).values
            out = pd.concat([out, probs.round(3).reset_index(drop=True)], axis=1)
            counts = out["predicted_damage"].value_counts().reindex(GRADES.values(), fill_value=0)
            c = st.columns(3)
            for col, (g, n) in zip(c, counts.items()):
                col.metric(g, f"{n:,}", f"{n / len(out):.0%} of buildings", delta_color="off")
            st.dataframe(out.head(200))
            st.download_button("⬇️ Download all predictions", out.to_csv(index=False), "predictions.csv", "text/csv")

# ---------- 3. data insights ----------
with tab_insights:
    st.subheader("What the 2015 survey shows")
    share = pd.DataFrame({"Damage grade": [GRADES[k] for k in sorted(assets["class_share"])],
                          "Share of buildings": [assets["class_share"][k] for k in sorted(assets["class_share"])]})
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**How many buildings got each damage grade**")
        hbar(share, "Damage grade", "Share of buildings", "#3A6EA5")
    with c2:
        st.markdown("**Almost destroyed, by wall material**")
        mat = pd.DataFrame(assets["material_rates"]).sort_values("severe_rate", ascending=False)
        mat["Wall material"] = mat["material"].map(MATERIALS)
        mat = mat.rename(columns={"severe_rate": "Share almost destroyed"})
        hbar(mat, "Wall material", "Share almost destroyed", "#C8553D")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Older buildings were damaged more**")
        age = pd.DataFrame(assets["age_damage"]).rename(columns={"age": "Age (years)"})
        age = age.rename(columns={NB_LABELS[k]: GRADES[k] for k in GRADES})
        long = age.melt("Age (years)", var_name="Damage", value_name="Share")
        long["order"] = long["Damage"].map({g: i for i, g in enumerate(GRADES.values())})
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X("Age (years):N", sort=None),
            y=alt.Y("Share:Q", stack="normalize", axis=alt.Axis(format=".0%"), title="Share of buildings"),
            color=alt.Color("Damage:N", scale=alt.Scale(domain=list(GRADE_COLORS), range=list(GRADE_COLORS.values())),
                            sort=list(GRADES.values())),
            order=alt.Order("order:Q"),
            tooltip=["Age (years)", "Damage", alt.Tooltip("Share:Q", format=".0%")],
        ).properties(width="container", height=320))
    with c2:
        st.markdown("**Location matters most: share almost destroyed, by region**")
        reg = pd.DataFrame(assets["region_damage"]).sort_values(NB_LABELS[3], ascending=False)
        reg["Region"] = reg["geo_level_1_id"].astype(str)
        st.altair_chart(alt.Chart(reg).mark_bar(color="#C8553D").encode(
            x=alt.X("Region:N", sort=None),
            y=alt.Y(f"{NB_LABELS[3]}:Q", axis=alt.Axis(format=".0%"), title="Share almost destroyed"),
            tooltip=["Region", alt.Tooltip(f"{NB_LABELS[3]}:Q", format=".0%", title="Almost destroyed"),
                     alt.Tooltip("buildings:Q", format=",")],
        ).properties(width="container", height=320))

# ---------- 4. model performance ----------
with tab_model:
    rep = assets["report"]
    st.subheader(f"Final model: {assets['model_name']}")
    c = st.columns(3)
    c[0].metric("Accuracy / micro-F1", f"{rep['accuracy']:.1%}")
    c[1].metric("Macro-F1", f"{rep['macro avg']['f1-score']:.3f}")
    c[2].metric("Tested on", f"{int(rep['macro avg']['support']):,} unseen buildings")

    st.markdown("**All models we compared**")
    res = pd.DataFrame(assets["results"]).set_index("model")
    st.dataframe(res.style.format({"f1_micro": "{:.4f}", "f1_macro": "{:.4f}", "accuracy": "{:.4f}",
                                   "train_seconds": "{:.0f}"}).highlight_max(subset=["f1_micro", "f1_macro"],
                                                                             color="#d4edda"))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Confusion matrix** (rows = true grade, columns = predicted)")
        names = list(GRADES.values())
        cm = pd.DataFrame(assets["confusion"], index=names, columns=names)
        st.dataframe(cm.style.background_gradient(cmap="Blues", axis=None).format("{:,}"))
        per = pd.DataFrame({g: rep[str(k)] for k, g in GRADES.items()}).T[["precision", "recall", "f1-score"]]
        st.dataframe(per.style.format("{:.3f}"))
    with c2:
        st.markdown("**Which features matter most** (drop in score when the feature is scrambled)")
        imp = pd.DataFrame(assets["importance"])
        hbar(imp.sort_values("importance", ascending=False), "feature", "importance", "#3A6EA5", fmt=".3f",
             title="Drop in micro-F1")

# ---------- 5. about ----------
with tab_about:
    st.markdown("""
### About this project
Built as the machine learning project for the **Broadway Infosys Certificate in Data Science**.

**The question:** given facts about a building (location, age, size, materials, structure), how badly was it
damaged in the 2015 Gorkha earthquake (magnitude 7.8)?

**The data:** about 260,000 buildings surveyed after the earthquake, from the DrivenData competition
*Richter's Predictor: Modeling Earthquake Damage*.

**How it works:**
1. The building details are converted into numbers (location IDs → average damage in that area, letters → yes/no columns).
2. A gradient-boosting model (hundreds of small decision trees, each fixing the previous ones' mistakes) predicts
   the probability of each damage grade.
3. The grade with the highest probability is shown.

**Limitations:** place names and structure types are anonymised in the data; predictions describe the 2015 event
and are not a substitute for an engineer's inspection.

**Data citation:** DrivenData. (2019). *Richter's Predictor: Modeling Earthquake Damage.*
Retrieved from https://www.drivendata.org/competitions/57/nepal-earthquake.
""")
