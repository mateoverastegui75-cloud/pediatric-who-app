
"""
WHO Pediatric Nutrition Z-Score Calculator (under 2 years)

Single-file Streamlit app.

What it does
- Calculates WHO-style z-scores for:
  - Weight-for-age (WFA)
  - Length-for-age (LFA)
  - Weight-for-length (WFL)
  - Head circumference-for-age (HCA)
- Designed for children < 24 months.
- Uses official WHO Child Growth Standards tables exported to CSV/XLSX.
- Requires sex because WHO standards are sex-specific.

Required table format
Place these files in ./data/ (CSV or XLSX):
  - wfa_boys.csv   / wfa_girls.csv
  - lfa_boys.csv   / lfa_girls.csv
  - wfl_boys.csv   / wfl_girls.csv
  - hca_boys.csv   / hca_girls.csv

Each file must contain at least these columns:
  - x   -> the reference axis
          * age-based indicators: exact age in DAYS
          * weight-for-length: length in CM
  - L   -> LMS parameter
  - M   -> LMS parameter
  - S   -> LMS parameter

If your WHO export uses different names, rename them or edit the mapping below.

Clinical interpretation used in the app
- WFA / LFA / HCA:
  - z < -3  => severe deficit
  - -3 <= z < -2 => below expected
  - -2 <= z <= +2 => within expected range
  - z > +2 => above expected
- WFL:
  - z < -3  => severe wasting
  - -3 <= z < -2 => wasting
  - -2 <= z <= +2 => normal
  - z > +2 => overweight / excess weight for length
  - z > +3 => obesity range

Head circumference
- z < -2 -> microcephaly
- z > +2 -> macrocephaly
- otherwise -> within expected range

Notes
- WHO derives age-based indicators using exact age in days.
- For children under 2 years, use length (recumbent), not standing height.
- This script is a clinical support tool, not a diagnosis by itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st


DATA_DIR = Path("data")


# -----------------------------
# Utilities
# -----------------------------
def age_months_to_days(age_months: float) -> int:
    """Convert months to days using WHO convention (30.4375 days/month)."""
    return int(round(age_months * 30.4375))


def lms_zscore(x: float, L: float, M: float, S: float) -> float:
    """Compute z-score from LMS parameters."""
    if any(pd.isna(v) for v in [x, L, M, S]):
        return np.nan
    if x <= 0 or M <= 0 or S <= 0:
        return np.nan
    if abs(L) < 1e-12:
        return np.log(x / M) / S
    return (((x / M) ** L) - 1.0) / (L * S)


def z_to_percentile(z: float) -> float:
    """Convert z-score to percentile."""
    if pd.isna(z):
        return np.nan
    # Standard normal CDF via erf
    return 50.0 * (1.0 + np.math.erf(z / np.sqrt(2.0)))


def classify_wfa_lfa_hca(z: float) -> str:
    if pd.isna(z):
        return "No calculable"
    if z < -3:
        return "Muy por debajo de lo esperado"
    if z < -2:
        return "Por debajo de lo esperado"
    if z <= 2:
        return "Dentro de lo esperado"
    return "Por encima de lo esperado"


def classify_wfl(z: float) -> str:
    if pd.isna(z):
        return "No calculable"
    if z < -3:
        return "Desnutrición aguda severa"
    if z < -2:
        return "Desnutrición aguda"
    if z <= 2:
        return "Adecuado"
    if z <= 3:
        return "Sobrepeso"
    return "Obesidad"


def classify_head_circumference(z: float) -> str:
    if pd.isna(z):
        return "No calculable"
    if z < -2:
        return "Microcefalia"
    if z > 2:
        return "Macrocefalia"
    return "Dentro de lo esperado"


# -----------------------------
# WHO table loading
# -----------------------------
def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"No existe la tabla: {path}")
    if path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    # Flexible column mapping
    rename_map = {}
    for col in df.columns:
        if col in {"age", "ages", "days", "day", "length", "height", "cm", "x"}:
            rename_map[col] = "x"
        elif col in {"l"}:
            rename_map[col] = "L"
        elif col in {"m"}:
            rename_map[col] = "M"
        elif col in {"s"}:
            rename_map[col] = "S"
    df = df.rename(columns=rename_map)
    required = {"x", "L", "M", "S"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"La tabla {path.name} no tiene las columnas requeridas: {sorted(missing)}")
    df = df[["x", "L", "M", "S"]].copy()
    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["L"] = pd.to_numeric(df["L"], errors="coerce")
    df["M"] = pd.to_numeric(df["M"], errors="coerce")
    df["S"] = pd.to_numeric(df["S"], errors="coerce")
    df = df.dropna(subset=["x", "L", "M", "S"]).sort_values("x")
    return df


def load_indicator_table(indicator: str, sex: str) -> pd.DataFrame:
    sex = sex.lower()
    if sex not in {"male", "female"}:
        raise ValueError("sex debe ser 'male' o 'female'")
    suffix = "boys" if sex == "male" else "girls"
    filename = f"{indicator}_{suffix}.csv"
    path = DATA_DIR / filename
    if path.exists():
        return _read_table(path)
    # fallback to xlsx if present
    xlsx = DATA_DIR / filename.replace(".csv", ".xlsx")
    if xlsx.exists():
        return _read_table(xlsx)
    raise FileNotFoundError(
        f"No encontré {filename} ni {filename.replace('.csv', '.xlsx')} en la carpeta data/"
    )


def interpolate_lms(df: pd.DataFrame, x_value: float) -> Tuple[float, float, float]:
    """
    Linear interpolation across the x-axis.
    For WHO data, x is typically age in days or length in cm.
    """
    if df.empty:
        return np.nan, np.nan, np.nan

    xs = df["x"].to_numpy()
    if x_value < xs.min() or x_value > xs.max():
        # Outside range -> return NaN so app can flag it
        return np.nan, np.nan, np.nan

    L = np.interp(x_value, xs, df["L"].to_numpy())
    M = np.interp(x_value, xs, df["M"].to_numpy())
    S = np.interp(x_value, xs, df["S"].to_numpy())
    return float(L), float(M), float(S)


def calc_indicator(indicator: str, sex: str, x_value: float, observed: float) -> Dict[str, float | str]:
    df = load_indicator_table(indicator, sex)
    L, M, S = interpolate_lms(df, x_value)
    z = lms_zscore(observed, L, M, S)
    pct = z_to_percentile(z)
    return {
        "indicator": indicator,
        "x": x_value,
        "L": L,
        "M": M,
        "S": S,
        "z": z,
        "percentile": pct,
    }


# -----------------------------
# Streamlit app
# -----------------------------
st.set_page_config(page_title="WHO Pediatría <2 años", layout="centered")
st.title("Calculadora WHO pediátrica < 2 años")

st.write(
    "Ingresa los datos del niño/a y el sistema calculará los z-scores basados en las tablas de la OMS."
)

with st.form("calc_form"):
    sex = st.selectbox("Sexo", ["male", "female"], format_func=lambda x: "Masculino" if x == "male" else "Femenino")
    age_months = st.number_input("Edad (meses)", min_value=0.0, max_value=23.99, value=12.0, step=0.1)
    weight = st.number_input("Peso (kg)", min_value=0.0, max_value=50.0, value=8.0, step=0.1)
    length_cm = st.number_input("Talla / longitud (cm)", min_value=30.0, max_value=110.0, value=72.0, step=0.1)
    head_cm = st.number_input("Perímetro cefálico (cm)", min_value=20.0, max_value=70.0, value=44.0, step=0.1)
    submitted = st.form_submit_button("Calcular")

if submitted:
    errors = []
    if age_months >= 24:
        errors.append("Este programa está pensado para menores de 2 años (<24 meses).")
    if weight <= 0 or length_cm <= 0 or head_cm <= 0:
        errors.append("Peso, talla y perímetro cefálico deben ser mayores que cero.")
    if errors:
        for e in errors:
            st.error(e)
        st.stop()

    age_days = age_months_to_days(age_months)

    # WHO age-based indicators use exact age in days.
    try:
        wfa = calc_indicator("wfa", sex, age_days, weight)
        lfa = calc_indicator("lfa", sex, age_days, length_cm)
        hca = calc_indicator("hca", sex, age_days, head_cm)
        # WFL uses length in cm on the x-axis
        wfl = calc_indicator("wfl", sex, length_cm, weight)
    except Exception as exc:
        st.exception(exc)
        st.stop()

    st.success("Cálculo completado")

    st.subheader("Resultados")
    results = [
        ("Peso/edad", wfa["z"], wfa["percentile"], classify_wfa_lfa_hca(wfa["z"])),
        ("Talla/edad", lfa["z"], lfa["percentile"], classify_wfa_lfa_hca(lfa["z"])),
        ("Peso/talla", wfl["z"], wfl["percentile"], classify_wfl(wfl["z"])),
        ("Perímetro cefálico/edad", hca["z"], hca["percentile"], classify_head_circumference(hca["z"])),
    ]

    for name, z, pct, cls in results:
        z_txt = "NA" if pd.isna(z) else f"{z:.2f}"
        p_txt = "NA" if pd.isna(pct) else f"{pct:.1f}"
        st.write(f"**{name}**: z = {z_txt} | percentil ≈ {p_txt} | {cls}")

    st.subheader("Interpretación del perímetro cefálico")
    hc_z = hca["z"]
    if not pd.isna(hc_z):
        if hc_z < -2:
            st.warning("Compatible con microcefalia por punto de corte z < -2.")
        elif hc_z > 2:
            st.warning("Compatible con macrocefalia por punto de corte z > +2.")
        else:
            st.info("Perímetro cefálico dentro del rango esperado.")

    st.subheader("Datos técnicos")
    st.write(f"Edad exacta usada para las tablas de edad: **{age_days} días**")
    st.write(
        "La OMS deriva la edad en días para los indicadores basados en edad; "
        "en menores de 2 años se usa longitud recostada."
    )

    with st.expander("Ver parámetros LMS usados"):
        st.json({
            "WFA": {"L": None if pd.isna(wfa["L"]) else round(wfa["L"], 4),
                    "M": None if pd.isna(wfa["M"]) else round(wfa["M"], 4),
                    "S": None if pd.isna(wfa["S"]) else round(wfa["S"], 4)},
            "LFA": {"L": None if pd.isna(lfa["L"]) else round(lfa["L"], 4),
                    "M": None if pd.isna(lfa["M"]) else round(lfa["M"], 4),
                    "S": None if pd.isna(lfa["S"]) else round(lfa["S"], 4)},
            "WFL": {"L": None if pd.isna(wfl["L"]) else round(wfl["L"], 4),
                    "M": None if pd.isna(wfl["M"]) else round(wfl["M"], 4),
                    "S": None if pd.isna(wfl["S"]) else round(wfl["S"], 4)},
            "HCA": {"L": None if pd.isna(hca["L"]) else round(hca["L"], 4),
                    "M": None if pd.isna(hca["M"]) else round(hca["M"], 4),
                    "S": None if pd.isna(hca["S"]) else round(hca["S"], 4)},
        })

st.caption(
    "Fuente conceptual: WHO Child Growth Standards y WHO Anthro. "
    "Las tablas deben exportarse desde los archivos oficiales de la OMS."
)
