# ============================================================
# 📊 DASHBOARD HTML INTERACTIVO - Train/Test + Mejora de escala
# ============================================================

import pandas as pd
import mysql.connector
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np
import os
import pickle
from jinja2 import Template

# ============================================================
# 🔧 CONFIGURACIÓN
# ============================================================
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'happiness_streaming'
}

output_dir = "graficos"
os.makedirs(output_dir, exist_ok=True)

# ============================================================
# 📥 CARGAR DATOS DESDE MYSQL
# ============================================================
conn = mysql.connector.connect(**DB_CONFIG)
df = pd.read_sql("SELECT * FROM predictions", conn)
conn.close()

print(f"✅ Datos cargados: {len(df)} registros")

# ============================================================
# ✅ NORMALIZACIÓN DE NOMBRES DE PAÍSES PARA MAPAS (Plotly)
# ============================================================
name_fix = {
    "Hong Kong S.A.R., China": "Hong Kong",
    "Taiwan Province of China": "Taiwan",
    "United States": "United States of America",
    "Trinidad & Tobago": "Trinidad and Tobago",
    "Gambia": "The Gambia",
    "North Macedonia": "North Macedonia",
}

df["country"] = df["country"].replace(name_fix)


# ============================================================
# 📈 MÉTRICAS GLOBALES
# ============================================================
r2 = r2_score(df["actual_score"], df["predicted_score"])
mae = mean_absolute_error(df["actual_score"], df["predicted_score"])
rmse = np.sqrt(mean_squared_error(df["actual_score"], df["predicted_score"]))

print(f"R²: {r2:.3f} | MAE: {mae:.3f} | RMSE: {rmse:.3f}")

sns.set(style="whitegrid", palette="muted", font_scale=1.0)

# ============================================================
# 🖼️ FUNCIONES PARA GRÁFICOS
# ============================================================

def plot_scatter(data, label):
    plt.figure(figsize=(6,6))
    plt.scatter(data["actual_score"], data["predicted_score"], alpha=0.6, color="#2E86DE")
    plt.plot([data["actual_score"].min(), data["actual_score"].max()],
             [data["actual_score"].min(), data["actual_score"].max()],
             color='red', linestyle='--')
    plt.title(f"Predicted vs Real ({label})", fontsize=12)
    plt.xlabel("Real Score")
    plt.ylabel("Predicted Score")
    plt.grid(True, linestyle="--", alpha=0.5)
    path = f"{output_dir}/scatter_{label}.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path

def plot_error_year(data, label):
    error_by_year = data.groupby("year")["error_abs"].mean().reset_index()
    plt.figure(figsize=(6,4))
    sns.barplot(x="year", y="error_abs", data=error_by_year, color="#27AE60")
    plt.title(f"Mean Error by Year ({label})", fontsize=12)
    plt.xlabel("Year")
    plt.ylabel("Mean MAE")
    path = f"{output_dir}/error_year_{label}.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path

def plot_line_scores(data, label):
    score_year = (
        data.groupby("year")[["predicted_score", "actual_score"]]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(9,5))
    plt.plot(score_year["year"], score_year["actual_score"], marker='o',
             label="Real Score", color="#2ECC71")
    plt.plot(score_year["year"], score_year["predicted_score"], marker='o',
             label="Score Predicho", color="#E67E22")
    plt.title(f"Real vs Predicted Scores by Years ({label})", fontsize=12)
    plt.xlabel("Year")
    plt.ylabel("Mean Score")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    # 🔹 Escala fija del eje Y (más legible)
    plt.ylim(4, 7)

    # 🔹 Línea de referencia del promedio global real
    global_mean = df["actual_score"].mean()
    plt.axhline(global_mean, color='gray', linestyle='--', alpha=0.7)
    plt.text(score_year["year"].min(), global_mean + 0.05, 
             f"Global mean: {global_mean:.2f}", color='gray')

    path = f"{output_dir}/line_scores_{label}.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path

# =================================
# TOP COUNTRIES
# =================================

def plot_top_countries(data, label, top_n=10):
    # Calcular promedio por país
    grouped = (
        data.groupby("country")[["predicted_score", "actual_score"]]
        .mean()
        .reset_index()
    )

    # Ordenar por score real
    grouped = grouped.sort_values(by="actual_score", ascending=False).head(top_n)

    # Crear gráfico
    plt.figure(figsize=(8,6))
    plt.barh(grouped["country"], grouped["actual_score"], color="#2ECC71", alpha=0.7, label="Real")
    plt.barh(grouped["country"], grouped["predicted_score"], color="#E67E22", alpha=0.7, label="Predicted")

    plt.gca().invert_yaxis()
    plt.title(f"Top {top_n} Countries With Highest Score ({label})")
    plt.xlabel("Mean Score")
    plt.legend()

    path = f"{output_dir}/top_countries_{label}.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path

# ========================
# TOP ERROR COUNTRIES
# ========================


def plot_top_error_countries(data, label, top_n=10):
    # Calcular error absoluto promedio por país
    grouped = (
        data.groupby("country")["error_abs"]
        .mean()
        .reset_index()
        .sort_values(by="error_abs", ascending=False)
        .head(top_n)
    )

    # Crear gráfico
    plt.figure(figsize=(8,6))
    plt.barh(grouped["country"], grouped["error_abs"], color="#C0392B", alpha=0.8)
    plt.gca().invert_yaxis()
    plt.title(f"Top {top_n} Countries with more absolute error (Predicted vs Actual) ({label})")
    plt.xlabel("Mean Absolute Error")
    plt.ylabel("Country")
    plt.grid(True, linestyle="--", alpha=0.4)

    path = f"{output_dir}/top_error_{label}.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path



# ============================================================
# 🧩 GENERAR GRÁFICOS PARA TRAIN / TEST / TODOS
# ============================================================

sets = ["Train", "Test", "All"]
paths = {"scatter": {}, "error_year": {}, "line_scores": {}, "top_countries": {}, "top_error": {} 
}

for set_type in sets:
    subset = df if set_type == "All" else df[df["set_type"].str.lower() == set_type.lower()]

    if subset.empty:
        blank_path = f"{output_dir}/blank_{set_type}.png"
        plt.figure(figsize=(6,4))
        plt.text(0.5, 0.5, f"No data ({set_type})", ha='center', va='center', fontsize=12)
        plt.axis('off')
        plt.savefig(blank_path, bbox_inches="tight")
        plt.close()
        paths["scatter"][set_type] = blank_path
        paths["error_year"][set_type] = blank_path
        paths["line_scores"][set_type] = blank_path
        paths["top_countries"][set_type] = blank_path
        paths["top_error"][set_type] = plot_top_error_countries(subset, set_type)
        continue

    paths["scatter"][set_type] = plot_scatter(subset, set_type)
    paths["error_year"][set_type] = plot_error_year(subset, set_type)
    paths["line_scores"][set_type] = plot_line_scores(subset, set_type)
    paths["top_countries"][set_type] = plot_top_countries(subset, set_type)
    paths["top_error"][set_type] = plot_top_error_countries(subset, set_type)

# ============================================================
# 🟥 COEFICIENTES DEL MODELO
# ============================================================

with open("happiness_model.pkl", "rb") as f:
    model = pickle.load(f)

variables = list(getattr(model, "feature_names_in_", [])) or []
if not variables:
    try:
        with open("scaler.pkl", "rb") as sf:
            scaler = pickle.load(sf)
        variables = list(getattr(scaler, "feature_names_in_", []))
    except:
        variables = []

coef_values = np.array(getattr(model, "coef_", []))
if len(variables) != coef_values.size:
    variables = variables[:coef_values.size] + [f"var_{i}" for i in range(len(variables), coef_values.size)]

coef_df = pd.DataFrame({"Variable": variables, "Coeficiente": coef_values}).sort_values(by="Coeficiente", ascending=False)

plt.figure(figsize=(8,6))
sns.barplot(y="Variable", x="Coeficiente", data=coef_df, color="#5DADE2")
plt.title("Multiple Lineal Regression Model Coefficients", fontsize=12)
plt.xlabel("Value")
plt.ylabel("")
plt.grid(True, linestyle="--", alpha=0.5)
coef_path = f"{output_dir}/coeficientes_modelo.png"
plt.savefig(coef_path, bbox_inches="tight")
plt.close()


# ============================================================
# 🌍 MAPA MUNDIAL (solo Predicted)
# ============================================================

import plotly.express as px

# Asegurar que exista directorio
os.makedirs(output_dir, exist_ok=True)

# Promedio por país del score predicho
world_map_df = df.groupby("country")["predicted_score"].mean().reset_index()

# Crear mapa
fig = px.choropleth(
    world_map_df,
    locations="country",
    locationmode="country names",
    color="predicted_score",
    color_continuous_scale="Viridis",
    title="Predicted Happines Score by Country (Mean)",
)

# Ajustes estéticos
fig.update_layout(
    margin=dict(l=0, r=0, t=30, b=0),
    coloraxis_colorbar=dict(title="Predicted Score")
)

# Guardar como PNG
map_path = f"{output_dir}/world_map_predicted.html"
fig.write_html(map_path)


print(f"✅ Mapa mundial generado: {map_path}")

# ============================================================
# 🌍 MAPA MUNDIAL (Score REAL)
# ============================================================

world_map_real_df = df.groupby("country")["actual_score"].mean().reset_index()

fig_real = px.choropleth(
    world_map_real_df,
    locations="country",
    locationmode="country names",
    color="actual_score",
    color_continuous_scale="Viridis",
    title="Actual Happiness Score by Country (Mean)",
)

fig_real.update_layout(
    margin=dict(l=0, r=0, t=30, b=0),
    coloraxis_colorbar=dict(title="Actual Score")
)

map_real_path = f"{output_dir}/world_map_real.html"
fig_real.write_html(map_real_path)

print(f"✅ Mapa mundial REAL generado: {map_real_path}")




# ============================================================
# 🧠 HTML CON FILTRO INTERACTIVO
# ============================================================

html_template = Template("""
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <title>Dashboard de Rendimiento del Modelo</title>
    <style>
        body {
            font-family: 'Segoe UI', sans-serif;
            background-color: #f5f6fa;
            margin: 0;
            padding: 30px;
        }
        h1 {
            color: #2c3e50;
            text-align: center;
        }
        .metricas {
            display: flex;
            justify-content: center;
            gap: 40px;
            background-color: white;
            border-radius: 12px;
            padding: 15px 20px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
            width: fit-content;
            margin: 0 auto 30px auto;
        }
        .metric h2 { margin: 0; font-size: 16px; color: #7f8c8d; }
        .metric p { margin: 5px 0 0; font-size: 22px; color: #2c3e50; font-weight: bold; }
        .grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            grid-gap: 25px;
            justify-items: center;
        }
        img { width: 90%; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.15); }
        select { display: block; margin: 0 auto 20px auto; padding: 8px 15px; border-radius: 8px; font-size: 16px; }
        .map {
            width: 90%;
            height: 500px;
            border: none;
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.15);
        }
        .card {
            background: white;
            padding: 15px;
            border-radius: 12px;
            box-shadow: 0 4px 10px rgba(0,0,0,0.1);
            width: 95%;
            display: flex;
            justify-content: center;
            align-items: center;
        }

        .card img {
            width: 100%;
            border-radius: 10px;
        }
                 
    </style>
</head>
<body>
    <h1> Dashboard de Rendimiento del Modelo</h1>

    <div class="metricas">
        <div class="metric"><h2>R²</h2><p>{{ r2 }}</p></div>
        <div class="metric"><h2>MAE</h2><p>{{ mae }}</p></div>
        <div class="metric"><h2>RMSE</h2><p>{{ rmse }}</p></div>
    </div>

    <select id="filtro">
        <option value="All">All</option>
        <option value="Train">Train</option>
        <option value="Test">Test</option>
    </select>

    <div class="grid">
        <!-- Gráficos filtrables -->
        <div class="card"><img id="scatter" src="{{ scatter_all }}" alt="Predicho vs Real"></div>
        <!-- Gráfico fijo -->
        <div class="card"><img src="{{ coeficientes }}" alt="Coeficientes del Modelo"></div>
        <div class="card"><img id="error_year" src="{{ error_year_all }}" alt="Error por Año"></div>
        <div class="card"><img id="line_scores" src="{{ line_scores_all }}" alt="Score por Año"></div>
        <div class="card"><img id="top_countries" src="{{ top_countries_all }}" alt="Top Países Felices"></div>
        <div class="card"><img id="top_error" src="{{ top_error_all }}" alt="Países con mayor error"></div>


    </div>

    <h2 style="text-align:center; margin-top:40px;">🌍 Global Maps</h2>

    <div class="card" style="width: 100%; height: 550px;">
        <iframe src="{{ world_map }}" style="width:100%; height:100%; border: none; border-radius: 10px;"></iframe>
    </div>

    <div class="card" style="width: 100%; height: 550px; margin-top: 20px;">
        <iframe src="{{ world_map_real }}" style="width:100%; height:100%; border: none; border-radius: 10px;"></iframe>
    </div>


    <script>
        const filtro = document.getElementById('filtro');
        filtro.addEventListener('change', function() {
            const set = this.value;
            document.getElementById('scatter').src = `graficos/scatter_${set}.png`;
            document.getElementById('error_year').src = `graficos/error_year_${set}.png`;
            document.getElementById('line_scores').src = `graficos/line_scores_${set}.png`;
            document.getElementById('top_countries').src = `graficos/top_countries_${set}.png`;
            document.getElementById('top_error').src = `graficos/top_error_${set}.png`;
        });
    </script>
</body>
</html>
""")

html_output = html_template.render(
    r2=f"{r2:.3f}", mae=f"{mae:.3f}", rmse=f"{rmse:.3f}",
    scatter_all=paths["scatter"]["All"],
    coeficientes=coef_path,
    error_year_all=paths["error_year"]["All"],
    line_scores_all=paths["line_scores"]["All"],
    top_countries_all=paths["top_countries"]["All"],
    top_error_all=paths["top_error"]["All"],
    world_map=map_path,
    world_map_real=map_real_path

)

with open("dashboard_modelo.html", "w", encoding="utf-8") as f:
    f.write(html_output)

print("✅ Dashboard HTML interactivo generado: dashboard_modelo.html")
