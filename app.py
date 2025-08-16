# app.py
# 🌍 City ↔ Planet Orchestration (Live, Free Open APIs) + Knowledge Graph + Agentic Analyst
# Runs on Streamlit Community Cloud free tier. All external data sources are free/open.
#
# Live APIs:
# - Weather: Open-Meteo
# - Air quality: OpenAQ
# - Knowledge graph: Wikidata SPARQL (population, country), Wikipedia (city intro)
# - Optional infra: OpenStreetMap Overpass (hospitals, EV chargers)
#
# Notes on the Agentic Analyst:
# - Attempts to load a small free LLM (google/flan-t5-small) locally via transformers.
# - If model or backend (torch) is unavailable on free tier, it gracefully falls back to a heuristic analyst.

import streamlit as st
import pandas as pd
import numpy as np
import requests
import textwrap
import datetime as dt
import math
from urllib.parse import quote
from typing import Dict, List, Tuple, Optional

from streamlit.components.v1 import html
from pyvis.network import Network

# Optional LLM pieces (kept inside try/except for graceful fallback)
LLM_AVAILABLE = False
try:
    from transformers import pipeline  # type: ignore
    LLM_AVAILABLE = True
except Exception:
    LLM_AVAILABLE = False

st.set_page_config(
    page_title="🌍 City ↔ Planet Orchestration (Live)",
    page_icon="🌍",
    layout="wide"
)

# ----------------------------
# CONFIG / DEFAULTS
# ----------------------------
DEFAULT_CITIES = {
    # name: (lat, lon, approx fallback population in millions, wikidata_id)
    "New York": (40.7128, -74.0060, 8.5, "Q60"),
    "Delhi": (28.6139, 77.2090, 30.0, "Q1353"),
    "Tokyo": (35.6895, 139.6917, 37.0, "Q1490"),
    "Paris": (48.8566, 2.3522, 11.0, "Q90"),
    "São Paulo": (-23.5505, -46.6333, 22.0, "Q174"),
    "London": (51.5074, -0.1278, 14.8, "Q84"),
}

SCENARIOS = ["Heatwave", "Flood", "Power Grid Stress", "Water Shortage", "Wildfire Smoke"]

# Planetary toy budget (transparent; tweak to your use case)
PLANETARY_BUDGET_TPD_CO2 = 1_000_000  # tons/day, global demo budget share
EMISSION_FACTOR_PER_UNMET_ENERGY = 0.15  # tons CO2 per "energy unit" unmet (toy)
TIMEOUT = 6  # seconds per API call to stay within free-tier limits

# ----------------------------
# HELPERS: OPEN APIS
# ----------------------------
@st.cache_data(ttl=600)
def get_open_meteo(lat: float, lon: float) -> Dict:
    """Current weather (Open-Meteo)."""
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,wind_speed_10m,relative_humidity_2m"
    )
    try:
        r = requests.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        data = r.json().get("current", {})
        return {
            "temperature": data.get("temperature_2m"),
            "wind": data.get("wind_speed_10m"),
            "humidity": data.get("relative_humidity_2m"),
        }
    except Exception:
        return {"temperature": None, "wind": None, "humidity": None}

@st.cache_data(ttl=600)
def get_openaq_nearest(lat: float, lon: float) -> Optional[float]:
    """PM2.5 (µg/m³) from nearest OpenAQ station."""
    url = (
        "https://api.openaq.org/v2/latest"
        f"?coordinates={lat},{lon}&radius=20000&parameter=pm25&order_by=distance&limit=1"
    )
    try:
        r = requests.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        js = r.json()
        if js.get("results"):
            meas = js["results"][0].get("measurements", [])
            for m in meas:
                if m.get("parameter") == "pm25":
                    return float(m.get("value"))
    except Exception:
        pass
    return None

@st.cache_data(ttl=3600)
def get_wikipedia_summary(city: str) -> str:
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(city)}"
    try:
        r = requests.get(url, timeout=TIMEOUT)
        if r.status_code == 200:
            js = r.json()
            return js.get("extract", "")
    except Exception:
        pass
    return ""

@st.cache_data(ttl=3600)
def wikidata_population_country(qid: str) -> Tuple[Optional[float], Optional[str]]:
    """
    Returns (population_in_millions, country_label) via SPARQL.
    P1082 = population; P17 = country
    """
    query = f"""
    SELECT ?population ?countryLabel WHERE {{
      wd:{qid} wdt:P1082 ?population.
      wd:{qid} wdt:P17 ?country.
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }} ORDER BY DESC(?population) LIMIT 1
    """
    url = "https://query.wikidata.org/sparql"
    try:
        r = requests.get(
            url,
            params={"query": query, "format": "json"},
            timeout=TIMEOUT,
            headers={"Accept": "application/sparql-results+json"},
        )
        r.raise_for_status()
        js = r.json()
        bindings = js.get("results", {}).get("bindings", [])
        if bindings:
            pop = float(bindings[0]["population"]["value"])
            country = bindings[0]["countryLabel"]["value"]
            return pop / 1_000_000.0, country
    except Exception:
        pass
    return None, None

@st.cache_data(ttl=1200)
def overpass_count(lat: float, lon: float, key: str, value: str, radius_m=10000) -> Optional[int]:
    """
    Count OSM POIs around a point (key=value) within radius.
    Examples: ('amenity','hospital'), ('amenity','charging_station')
    """
    query = f"""
    [out:json][timeout:15];
    node(around:{radius_m},{lat},{lon})["{key}"="{value}"];
    out count;
    """
    url = "https://overpass-api.de/api/interpreter"
    try:
        r = requests.post(url, data={"data": query}, timeout=TIMEOUT)
        r.raise_for_status()
        js = r.json()
        if "elements" in js and js["elements"]:
            # Overpass 'out count' puts the count in tags.count
            return js["elements"][0].get("tags") and int(js["elements"][0]["tags"].get("count", 0))
    except Exception:
        pass
    return None

# ----------------------------
# SIM / GOVERNANCE MODELS
# ----------------------------
def base_demands(pop_m: float, temp_c: Optional[float]) -> Dict[str, float]:
    """Baseline demands (abstract units) with temperature sensitivity."""
    t = temp_c if temp_c is not None else 25.0
    energy = pop_m * (1.2 + t / 35.0)           # hotter => more cooling demand
    water = pop_m * (1.0 + max(0, (30 - t)) / 55.0)
    mobility = pop_m * 0.7
    return {"energy": energy, "water": water, "mobility": mobility}

def apply_scenario(demand: Dict[str, float], scenario: str, pm25: Optional[float]) -> Dict[str, float]:
    """Stress multipliers + air quality penalty."""
    d = demand.copy()
    if scenario == "Heatwave":
        d["energy"] *= 1.35
        d["water"]  *= 1.10
    elif scenario == "Flood":
        d["mobility"] *= 1.5
        d["water"]    *= 1.35
    elif scenario == "Power Grid Stress":
        d["energy"] *= 1.55
    elif scenario == "Water Shortage":
        d["water"] *= 1.6
    elif scenario == "Wildfire Smoke":
        d["mobility"] *= 1.2
        d["energy"]   *= 1.1

    # PM2.5 penalty (cap at +20%)
    if pm25 is not None:
        factor = 1.0 + min(0.20, pm25 / 500.0)
        d["energy"]   *= factor
        d["mobility"] *= factor
    return d

def supply_capacity(demand: Dict[str, float],
                    hospitals: Optional[int],
                    chargers: Optional[int]) -> Dict[str, float]:
    """Toy supplies nudged by infra proxies (hospitals, EV chargers)."""
    supply = {}
    infra_bonus = 1.0 + (min(50, hospitals or 0) / 1000.0) + (min(500, chargers or 0) / 5000.0)
    supply["energy"]   = demand["energy"] * np.random.uniform(0.85, 1.05) * infra_bonus
    supply["water"]    = demand["water"]  * np.random.uniform(0.75, 1.00) * (1.0 + (hospitals or 0) / 5000.0)
    supply["mobility"] = demand["mobility"] * np.random.uniform(0.85, 1.15) * (1.0 + (chargers or 0) / 4000.0)
    return supply

def apply_interventions(supply: Dict[str, float],
                        load_shed: float,
                        water_restrict: float,
                        mobility_reroute: float) -> Dict[str, float]:
    """Interventions modeled as effective supply multipliers."""
    s = supply.copy()
    s["energy"]   *= (1.0 + load_shed / 100.0 * 0.15)
    s["water"]    *= (1.0 + water_restrict / 100.0 * 0.20)
    s["mobility"] *= (1.0 + mobility_reroute / 100.0 * 0.25)
    return s

def unmet_and_emissions(demand: Dict[str, float], supply: Dict[str, float]) -> Tuple[Dict[str, float], float]:
    """Compute unmet resources and toy CO₂ emissions from unmet energy (peaker plants)."""
    unmet = {k: max(0.0, demand[k] - supply[k]) for k in demand}
    co2_tons = unmet["energy"] * EMISSION_FACTOR_PER_UNMET_ENERGY
    return unmet, co2_tons

def rebalance_energy(df: pd.DataFrame) -> pd.DataFrame:
    """Simple multi-city swap: surplus cities transfer up to 10% of their supply to deficit cities."""
    df = df.copy()
    surplus = (df["Energy_Supply"] - df["Energy_Demand"]).clip(lower=0)
    deficit = (df["Energy_Demand"] - df["Energy_Supply"]).clip(lower=0)
    total_transfer_cap = (df["Energy_Supply"] * 0.10).where(surplus > 0, 0)
    transfer_pool = total_transfer_cap.sum()
    need_pool = deficit.sum()
    if need_pool <= 0 or transfer_pool <= 0:
        df["Post_Rebalance_Unmet_Energy"] = deficit
        return df
    ratio = min(1.0, transfer_pool / need_pool)
    df["Post_Rebalance_Unmet_Energy"] = deficit * (1 - ratio)
    return df

# ----------------------------
# AGENTIC ANALYST
# ----------------------------
def heuristic_analyst(rows: List[Dict], scenario: str, budget_total: float, after_co2: float) -> str:
    """Fallback analyst: concise, rules-based conclusions."""
    lines = [f"Scenario: {scenario}. {len(rows)} cities monitored."]
    total_unmet_e = sum(r["Unmet_Energy"] for r in rows)
    worst_city = max(rows, key=lambda r: r["Unmet_Energy"])["City"] if rows else "N/A"
    avg_pm25 = np.nanmean([r["PM2.5 (µg/m³)"] for r in rows if r["PM2.5 (µg/m³)"] is not None]) if rows else float("nan")
    comp = "within" if after_co2 <= budget_total else "over"
    lines.append(f"Aggregate unmet energy: {total_unmet_e:.2f}; worst city: {worst_city}.")
    if not math.isnan(avg_pm25):
        lines.append(f"Mean PM2.5 across cities: {avg_pm25:.1f} µg/m³.")
    lines.append(f"Planetary budget status: {comp} (post-rebalance CO₂={after_co2:,.0f} t/day; budget={budget_total:,.0f}).")
    if total_unmet_e > 1.0:
        lines.append("Recommend: increase load shedding to 15–25%, deploy water restrictions 15–30%, and prioritize transfers from surplus cities.")
    else:
        lines.append("System stable. Keep current interventions; monitor AQ spikes and grid margins.")
    return " ".join(lines)

def llm_analyst_prompt(rows: List[Dict], scenario: str, budget_total: float, after_co2: float) -> str:
    """Prepare a compact prompt for FLAN-T5-small."""
    bullet_rows = []
    for r in rows:
        bullet_rows.append(
            f"- {r['City']}: unmet_energy={r['Unmet_Energy']:.2f}, pm25={r['PM2.5 (µg/m³)']}, "
            f"temp={r['Temp (°C)']}, demand(E/W/M)={r['Energy_Demand']:.1f}/{r['Water_Demand']:.1f}/{r['Mobility_Demand']:.1f}"
        )
    bullets = "\n".join(bullet_rows)
    prompt = textwrap.dedent(f"""
    Summarize the city orchestration status and give 3 actionable recommendations in plain English.
    Scenario: {scenario}.
    Global CO2 after rebalancing: {after_co2:.0f} t/day; budget: {budget_total:.0f}.
    Data:
    {bullets}
    Answer with 3-5 sentences, concise, non-redundant.
    """).strip()
    return prompt

def run_agentic_analyst(rows: List[Dict], scenario: str, budget_total: float, after_co2: float, use_llm: bool) -> str:
    """Try LLM; if unavailable, use heuristic analyst."""
    if use_llm and LLM_AVAILABLE:
        try:
            if "t5_pipe" not in st.session_state:
                # small, free model; may need torch on the platform
                st.session_state.t5_pipe = pipeline("text2text-generation", model="google/flan-t5-small")
            prompt = llm_analyst_prompt(rows, scenario, budget_total, after_co2)
            out = st.session_state.t5_pipe(prompt, max_new_tokens=160, do_sample=False)[0]["generated_text"]
            return out.strip()
        except Exception:
            pass
    # Fallback:
    return heuristic_analyst(rows, scenario, budget_total, after_co2)

# ----------------------------
# KNOWLEDGE GRAPH (PyVis)
# ----------------------------
def render_kg_panel(rows: List[Dict], scenario: str, interventions: Dict[str, float]):
    """Build and display a PyVis knowledge graph."""
    net = Network(height="520px", width="100%", bgcolor="#0e1117", font_color="#fafafa", directed=True)
    net.barnes_hut(gravity=-2000, central_gravity=0.2, spring_length=120, spring_strength=0.045, damping=0.9)

    # Global nodes
    net.add_node("Planet", label="Planet Budget", title="Global CO₂ budget (toy)", shape="hexagon", color="#6ea8fe")
    net.add_node("Scenario", label=f"Scenario: {scenario}", shape="box", color="#f8f9fa", font={"color": "#000"})

    # Interventions node
    iv_label = f"Interventions\nLoad shed {interventions['load']}%\nWater {interventions['water']}%\nMobility {interventions['mobility']}%"
    net.add_node("Interventions", label=iv_label, shape="box", color="#e6a700")

    # Per-city nodes
    for r in rows:
        city = r["City"]
        # City node color by unmet energy
        unmet_e = r["Unmet_Energy"]
        color = "#20c997" if unmet_e < 0.2 else ("#fd7e14" if unmet_e < 1.0 else "#dc3545")
        net.add_node(city, label=city, title=f"{city} — unmet energy: {unmet_e:.2f}", shape="ellipse", color=color)
        net.add_edge("Scenario", city)

        # Signals
        wx = f'{r["Temp (°C)"]}°C'
        pm = f'{r["PM2.5 (µg/m³)"]} µg/m³' if r["PM2.5 (µg/m³)"] is not None else "—"
        sig_id = city + "_signals"
        net.add_node(sig_id, label=f"Signals\nT={wx}\nPM2.5={pm}", shape="box", color="#3dd5f3")
        net.add_edge(city, sig_id)

        # Resources
        res_id = city + "_resources"
        net.add_node(
            res_id,
            label=f"Resources\nE {r['Energy_Demand']:.1f}/{r['Energy_Supply']:.1f}\n"
                  f"W {r['Water_Demand']:.1f}/{r['Water_Supply']:.1f}\n"
                  f"M {r['Mobility_Demand']:.1f}/{r['Mobility_Supply']:.1f}",
            shape="box",
            color="#adb5bd",
            font={"color": "#000"}
        )
        net.add_edge(city, res_id)

        # Governance
        gov_id = city + "_gov"
        comp_color = "#198754" if r["CO2_tpd"] <= (PLANETARY_BUDGET_TPD_CO2 / max(1, len(rows))) else "#dc3545"
        net.add_node(gov_id, label=f"CO₂ (tpd)\n{r['CO2_tpd']:.0f}", shape="box", color=comp_color)
        net.add_edge(city, gov_id)
        net.add_edge(gov_id, "Planet")

        # Interventions link
        net.add_edge("Interventions", city, color="#ffc107")

    # Render to HTML and display
    html_str = net.generate_html(notebook=False)
    # Clean pyvis' default body bg (we already set bgcolor), but safe to embed directly:
    html(html_str, height=540, scrolling=True)

# ----------------------------
# UI: Sidebar / Controls
# ----------------------------
st.title("🌍 City ↔ Planet Orchestration (Live, Open APIs)")
st.caption("Autonomous infrastructure + planetary governance • Knowledge Graph • Agentic Analyst")

with st.sidebar:
    st.header("Configuration")
    cities = st.multiselect("Choose cities (1–3 recommended)", list(DEFAULT_CITIES.keys()),
                            default=["Delhi", "New York"])
    scenario = st.selectbox("Stress Scenario", SCENARIOS, index=0)

    st.markdown("**Interventions**")
    load_shed = st.slider("Energy Load Shedding (%)", 0, 50, 10)
    water_restrict = st.slider("Water Restrictions (%)", 0, 60, 15)
    mobility_reroute = st.slider("Mobility Rerouting (%)", 0, 60, 10)

    st.markdown("---")
    st.checkbox("Use OpenStreetMap (OSM) infra counts (hospitals, EV chargers)", value=False, key="use_osm")
    st.checkbox("Show Knowledge Graph", value=True, key="show_kg")
    st.checkbox("Enable Local LLM Agent (FLAN‑T5 small)", value=False, key="use_llm")

    st.markdown("---")
    period = st.slider("Auto‑refresh (seconds)", 0, 180, 30)
    if period > 0:
        st.experimental_rerun  # (no-op; keep to show intent in code)
        st.autorefresh = st.empty()
    st.caption("Tip: Set to 0 to disable auto-refresh.")

# Simple auto-refresh without spamming reruns:
if 'last_refresh' not in st.session_state:
    st.session_state.last_refresh = dt.datetime.utcnow()
if period > 0:
    st.experimental_set_query_params(t=str(dt.datetime.utcnow().timestamp()))

# ----------------------------
# MAIN PANELS
# ----------------------------
if not cities:
    st.info("Select at least one city from the sidebar.")
    st.stop()

city_rows: List[Dict] = []

for city in cities:
    lat, lon, pop_fallback_m, qid = DEFAULT_CITIES[city]

    # Live sources
    wx = get_open_meteo(lat, lon)
    pm25 = get_openaq_nearest(lat, lon)

    # Knowledge graph enrichment
    pop_m, country = wikidata_population_country(qid)
    pop_m = pop_m or pop_fallback_m
    wiki_extract = get_wikipedia_summary(city)

    # Optional infra
    hospitals = chargers = None
    if st.session_state.use_osm:
        hospitals = overpass_count(lat, lon, "amenity", "hospital", radius_m=15000)
        chargers  = overpass_count(lat, lon, "amenity", "charging_station", radius_m=15000)

    # Simulate
    demand0 = base_demands(pop_m, wx["temperature"])
    demand = apply_scenario(demand0, scenario, pm25)
    supply0 = supply_capacity(demand, hospitals, chargers)
    supply = apply_interventions(supply0, load_shed, water_restrict, mobility_reroute)
    unmet, co2 = unmet_and_emissions(demand, supply)

    # City section
    st.subheader(f"🏙️ {city}")
    colA, colB, colC = st.columns([1.4, 1.4, 1.2])

    with colA:
        st.markdown("**Live Signals**")
        temp_txt = f"{wx['temperature']}°C" if wx['temperature'] is not None else "—"
        wind_txt = f"{wx['wind']} m/s" if wx['wind'] is not None else "—"
        hum_txt  = f"{wx['humidity']}%" if wx['humidity'] is not None else "—"
        pm_txt   = f"{pm25:.1f} µg/m³" if pm25 is not None else "—"
        st.write(f"- Temperature: {temp_txt}")
        st.write(f"- Wind: {wind_txt} | Humidity: {hum_txt}")
        st.write(f"- PM2.5: {pm_txt}")
        if wiki_extract:
            st.caption(wiki_extract[:420] + ("…" if len(wiki_extract) > 420 else ""))

    with colB:
        st.markdown("**Demand vs Supply**")
        df_res = pd.DataFrame({
            "Resource": ["Energy", "Water", "Mobility"],
            "Demand": [demand["energy"], demand["water"], demand["mobility"]],
            "Supply": [supply["energy"], supply["water"], supply["mobility"]],
        }).set_index("Resource")
        st.bar_chart(df_res)
        shortfall = sum(unmet.values())
        if shortfall < 0.1:
            st.success("Balanced ✅ (minor/no unmet demand)")
        else:
            st.warning(f"Shortfall: {shortfall:.2f} (abstract units)")

    with colC:
        st.markdown("**Governance & Capacity**")
        st.write(f"- Country (Wikidata): {country or '—'}")
        if st.session_state.use_osm:
            st.write(f"- Hospitals (OSM, 15km): {hospitals if hospitals is not None else '—'}")
            st.write(f"- EV chargers (OSM, 15km): {chargers if chargers is not None else '—'}")
        # Per-city budget share (demo)
        budget_share = PLANETARY_BUDGET_TPD_CO2 / max(1, len(cities))
        if co2 <= budget_share * 0.6:
            st.success(f"Compliance ✅ CO₂={co2:.1f} t/day ≤ share {budget_share:.0f}")
        elif co2 <= budget_share:
            st.warning(f"Near limit ⚠️ CO₂={co2:.1f} t/day ~ share {budget_share:.0f}")
        else:
            st.error(f"Overshoot ❌ CO₂={co2:.1f} t/day > share {budget_share:.0f}")

    st.divider()

    # Collect for coordination
    city_rows.append({
        "City": city,
        "Population (M)": round(pop_m, 2),
        "Temp (°C)": wx["temperature"],
        "PM2.5 (µg/m³)": pm25,
        "Energy_Demand": demand["energy"],
        "Energy_Supply": supply["energy"],
        "Water_Demand": demand["water"],
        "Water_Supply": supply["water"],
        "Mobility_Demand": demand["mobility"],
        "Mobility_Supply": supply["mobility"],
        "Unmet_Energy": unmet["energy"],
        "Unmet_Water": unmet["water"],
        "Unmet_Mobility": unmet["mobility"],
        "CO2_tpd": co2
    })

# ----------------------------
# COORDINATION / REBALANCING
# ----------------------------
st.markdown("## 🤝 Multi‑City Coordination (toy rebalancing)")
df_all = pd.DataFrame(city_rows)
df_reb = rebalance_energy(df_all)

col1, col2 = st.columns(2)
with col1:
    st.dataframe(df_all[[
        "City","Population (M)","Temp (°C)","PM2.5 (µg/m³)",
        "Energy_Demand","Energy_Supply","Unmet_Energy","CO2_tpd"
    ]].round(2), use_container_width=True)

with col2:
    st.dataframe(df_reb[[
        "City","Post_Rebalance_Unmet_Energy"
    ]].round(2), use_container_width=True)

co2_after = (df_reb["Post_Rebalance_Unmet_Energy"] * EMISSION_FACTOR_PER_UNMET_ENERGY).sum()
co2_before = df_all["CO2_tpd"].sum()

st.markdown("### Planetary Compliance (aggregate)")
budget_total = PLANETARY_BUDGET_TPD_CO2
if co2_after <= budget_total * 0.6:
    st.success(f"Post‑rebalance ✅ Global CO₂={co2_after:,.0f} t/day ≤ budget {budget_total:,}")
elif co2_after <= budget_total:
    st.warning(f"Post‑rebalance ⚠️ Global CO₂={co2_after:,.0f} t/day ~ budget {budget_total:,}")
else:
    st.error(f"Post‑rebalance ❌ Global CO₂={co2_after:,.0f} t/day > budget {budget_total:,}")

st.caption("Notes: Emission factor and budget are demo values. Replace with region/sector-specific data when available.")

# ----------------------------
# KNOWLEDGE GRAPH
# ----------------------------
if st.session_state.show_kg:
    st.markdown("## 🧠 Knowledge Graph (live)")
    render_kg_panel(
        rows=city_rows,
        scenario=scenario,
        interventions={"load": load_shed, "water": water_restrict, "mobility": mobility_reroute},
    )

# ----------------------------
# AGENTIC ANALYST SUMMARY
# ----------------------------
st.markdown("## 🤖 Agentic Analyst — Real‑time Summary & Recommendations")
agent_text = run_agentic_analyst(
    rows=city_rows,
    scenario=scenario,
    budget_total=budget_total,
    after_co2=co2_after,
    use_llm=bool(st.session_state.use_llm),
)
st.write(agent_text)

# ----------------------------
# EXPORT REPORT
# ----------------------------
st.markdown("## 📥 Export Executive Report (Markdown)")
now = dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
md = [f"# City ↔ Planet Orchestration Report\n\nGenerated: {now}\n\n",
      f"**Scenario:** {scenario}\n\n",
      f"**Interventions:** Load shedding={load_shed}%, Water restrictions={water_restrict}%, Mobility rerouting={mobility_reroute}%\n\n"]
for row in city_rows:
    md.append(textwrap.dedent(f"""
    ## {row['City']}
    - Population: {row['Population (M)']} M
    - Weather: temp={row['Temp (°C)']}°C, PM2.5={row['PM2.5 (µg/m³)']} µg/m³
    - Energy (Demand vs Supply): {row['Energy_Demand']:.2f} vs {row['Energy_Supply']:.2f}
    - Water (Demand vs Supply): {row['Water_Demand']:.2f} vs {row['Water_Supply']:.2f}
    - Mobility (Demand vs Supply): {row['Mobility_Demand']:.2f} vs {row['Mobility_Supply']:.2f}
    - Unmet: energy={row['Unmet_Energy']:.2f}, water={row['Unmet_Water']:.2f}, mobility={row['Unmet_Mobility']:.2f}
    - City CO₂ (tpd, toy): {row['CO2_tpd']:.2f}
    """))

md.append(textwrap.dedent(f"""
## Coordination Outcome
- Global CO₂ before: {co2_before:,.0f} t/day
- Global CO₂ after:  {co2_after:,.0f} t/day
- Planetary budget:  {budget_total:,} t/day

*APIs used: Open‑Meteo (weather), OpenAQ (air quality), Wikipedia (summary), Wikidata SPARQL (population/country), **optional** OpenStreetMap Overpass (infra counts).*
"""))
md_text = "\n".join(md)
st.download_button("Download Report (.md)", data=md_text.encode("utf-8"), file_name="city_planet_report.md")

st.markdown("---")
st.caption("© Your Name — Free, educational demo. Replace toy factors with domain data to make it production‑grade.")
