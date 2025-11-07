# ============================================================
# 🧹 KAFKA CONSUMER_ETL - Extract & Transform
# Lee los 5 CSV, limpia, unifica y publica dataset final en Kafka
# ============================================================

import os
import re
import json
import pandas as pd
from kafka import KafkaProducer
import time

# ============================================================
# 🔧 CONFIGURACIÓN
# ============================================================

ruta = r"C:\Users\migue\OneDrive\Escritorio\Workshop 3 ETL\data-workshop-3"
topic_name = 'happiness_stream'

producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

# ============================================================
# 📥 1. EXTRACT - Cargar los CSV
# ============================================================

archivos_csv = [f for f in os.listdir(ruta) if f.endswith(".csv")]
datasets = {}

print("📂 Archivos detectados:")
for file in archivos_csv:
    print(" -", file)
    year = ''.join(filter(str.isdigit, file)) or file.replace('.csv', '')
    df = pd.read_csv(os.path.join(ruta, file))
    datasets[year] = df
print(f"\n✅ Total archivos cargados: {len(datasets)}")

# ============================================================
# 🧹 2. TRANSFORM - Normalizar columnas y limpiar
# ============================================================

rename_dicts = {
    '2015': {
        'Country': 'Country', 'Region': 'Region',
        'Happiness Rank': 'Rank', 'Happiness Score': 'Score',
        'Standard Error': 'Standard Error',
        'Economy (GDP per Capita)': 'GDP per capita',
        'Family': 'Social support',
        'Health (Life Expectancy)': 'Healthy life expectancy',
        'Freedom': 'Freedom',
        'Trust (Government Corruption)': 'Perceptions of corruption',
        'Generosity': 'Generosity',
        'Dystopia Residual': 'Dystopia Residual'
    },
    '2016': {
        'Country': 'Country', 'Region': 'Region',
        'Happiness Rank': 'Rank', 'Happiness Score': 'Score',
        'Lower Confidence Interval': 'Lower Confidence Interval',
        'Upper Confidence Interval': 'Upper Confidence Interval',
        'Economy (GDP per Capita)': 'GDP per capita',
        'Family': 'Social support',
        'Health (Life Expectancy)': 'Healthy life expectancy',
        'Freedom': 'Freedom',
        'Trust (Government Corruption)': 'Perceptions of corruption',
        'Generosity': 'Generosity',
        'Dystopia Residual': 'Dystopia Residual'
    },
    '2017': {
        'Country': 'Country', 'Happiness.Rank': 'Rank', 'Happiness.Score': 'Score',
        'Whisker.high': 'Whisker.high', 'Whisker.low': 'Whisker.low',
        'Economy..GDP.per.Capita.': 'GDP per capita',
        'Family': 'Social support', 'Health..Life.Expectancy.': 'Healthy life expectancy',
        'Freedom': 'Freedom', 'Trust..Government.Corruption.': 'Perceptions of corruption',
        'Generosity': 'Generosity', 'Dystopia.Residual': 'Dystopia Residual'
    },
    '2018': {
        'Overall rank': 'Rank', 'Country or region': 'Country', 'Score': 'Score',
        'GDP per capita': 'GDP per capita', 'Social support': 'Social support',
        'Healthy life expectancy': 'Healthy life expectancy',
        'Freedom to make life choices': 'Freedom',
        'Generosity': 'Generosity', 'Perceptions of corruption': 'Perceptions of corruption'
    },
    '2019': {
        'Overall rank': 'Rank', 'Country or region': 'Country', 'Score': 'Score',
        'GDP per capita': 'GDP per capita', 'Social support': 'Social support',
        'Healthy life expectancy': 'Healthy life expectancy',
        'Freedom to make life choices': 'Freedom',
        'Generosity': 'Generosity', 'Perceptions of corruption': 'Perceptions of corruption'
    }
}

drop_if_present = [
    'Standard Error', 'Lower Confidence Interval', 'Upper Confidence Interval',
    'Whisker.high', 'Whisker.low', 'Dystopia Residual',
    'Happiness Rank', 'Overall rank', 'Happiness.Rank'
]

datasets_full = []

for archivo in archivos_csv:
    path = os.path.join(ruta, archivo)
    year = os.path.splitext(archivo)[0]
    m = re.search(r'(19|20)\d{2}', archivo)
    year = m.group(0) if m else year

    df = pd.read_csv(path)
    df = df.rename(columns=rename_dicts.get(year, {}))
    df['Year'] = int(year)

    if 'Country' not in df.columns:
        possible_country_cols = [c for c in df.columns if 'country' in c.lower()]
        if possible_country_cols:
            df = df.rename(columns={possible_country_cols[0]: 'Country'})
        else:
            raise ValueError(f"No encontré columna 'Country' en {archivo}")

    if 'Score' not in df.columns:
        possible_score_cols = [c for c in df.columns if c.lower() in ('score','happiness score','happiness.score')]
        if possible_score_cols:
            df = df.rename(columns={possible_score_cols[0]: 'Score'})
        else:
            raise ValueError(f"No encontré columna 'Score' en {archivo}")

    if 'Region' not in df.columns:
        df['Region'] = pd.NA

    cols_present_to_drop = [c for c in drop_if_present if c in df.columns]
    if cols_present_to_drop:
        df = df.drop(columns=cols_present_to_drop)

    datasets_full.append(df)

df_full = pd.concat(datasets_full, ignore_index=True, sort=False)
print(f"\n➡️ Data unificada (df_full): {df_full.shape}")


# ============================================================
# 🌍 IMPUTACIÓN DE LA COLUMNA 'Region' USANDO EL AÑO 2015
# ============================================================

# Suponemos que df_full es el DataFrame final unificado de los pasos anteriores
# (con columnas: Country, Region, Year, Score, GDP per capita, etc.)

# ------------------------------------------------------------
# 1️⃣ Extraer el mapeo base de regiones del año 2015
# ------------------------------------------------------------
region_map = (
    df_full[df_full['Year'] == 2015][['Country', 'Region']]
    .dropna()
    .drop_duplicates(subset='Country')
    .set_index('Country')['Region']
    .to_dict()
)


# ------------------------------------------------------------
# 2️⃣ Rellenar valores faltantes en Region usando el mapeo
# ------------------------------------------------------------
df_full['Region'] = df_full.apply(
    lambda row: region_map.get(row['Country'], row['Region']),
    axis=1
)

# ============================================================
# 🌍 IMPUTACIÓN FINAL DE REGION PARA PAÍSES FALTANTES
# ============================================================

manual_regions = {
    'Belize': 'Latin America and Caribbean',
    'Gambia': 'Sub-Saharan Africa',
    'Hong Kong S.A.R., China': 'Eastern Asia',
    'Namibia': 'Sub-Saharan Africa',
    'North Macedonia': 'Central and Eastern Europe',
    'Northern Cyprus': 'Middle East and Northern Africa',
    'Somalia': 'Sub-Saharan Africa',
    'South Sudan': 'Sub-Saharan Africa',
    'Taiwan Province of China': 'Eastern Asia',
    'Trinidad & Tobago': 'Latin America and Caribbean'
}

# Aplicar el mapeo manual
df_full['Region'] = df_full.apply(
    lambda row: manual_regions.get(row['Country'], row['Region']),
    axis=1
)

# ============================================================
# 🧮 IMPUTACIÓN SIMPLE POR PROMEDIO DEL MISMO PAÍS
# ============================================================

col = 'Perceptions of corruption'
pais_faltante = 'United Arab Emirates'


# 2️⃣ Calcular promedio del país en otros años (sin contar el NaN)
mean_country = (
    df_full.loc[(df_full['Country'] == pais_faltante) & (~df_full[col].isna()), col]
    .mean()
)

# 3️⃣ Imputar el valor faltante con ese promedio
df_full.loc[(df_full['Country'] == pais_faltante) & (df_full[col].isna()), col] = mean_country


# ============================================================
# 🤖 MACHINE LEARNING PREPARATION - Escalado y división
# ============================================================

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

print("\n⚙️ Iniciando preparación del dataset para el modelo...")

# 1️⃣ Copiar el DataFrame limpio
df_model = df_full.copy()

# Guardar columnas descriptivas
meta_cols = ['Country', 'Region', 'Year']

# 2️⃣ Eliminar columnas no predictivas del modelado pero mantener meta info
cols_to_drop = ['Rank']
df_model = df_model.drop(columns=[c for c in cols_to_drop if c in df_model.columns], errors='ignore')

# 3️⃣ One-Hot Encoding de la columna categórica 'Region' (solo para features)
df_model_encoded = pd.get_dummies(df_model, columns=['Region'], drop_first=True)

# 4️⃣ Separar features (X) y variable objetivo (y)
X = df_model_encoded.drop(columns=['Score', 'Country', 'Year'])
y = df_model_encoded['Score']

# 5️⃣ División en train y test (70/30)
X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
    X, y, df_model[meta_cols],
    test_size=0.3,
    random_state=42,
    shuffle=True
)

print(f"✅ División completada:")
print(f"   X_train: {X_train.shape} | X_test: {X_test.shape}")

# 6️⃣ Escalado de las variables numéricas
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7️⃣ Reconstrucción de los DataFrames escalados
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X.columns)

# 🔹 Reagregar columnas descriptivas
X_train_scaled_df[meta_cols] = meta_train.reset_index(drop=True)
X_test_scaled_df[meta_cols] = meta_test.reset_index(drop=True)

# Añadir columnas auxiliares
X_train_scaled_df['Score'] = y_train.values
X_test_scaled_df['Score'] = y_test.values
X_train_scaled_df['Set'] = 'Train'
X_test_scaled_df['Set'] = 'Test'

# 🆕 Añadir columna vacía para las predicciones del consumer
X_train_scaled_df['Prediction'] = np.nan
X_test_scaled_df['Prediction'] = np.nan

# 8️⃣ Unir los dos conjuntos
df_ready = pd.concat([X_train_scaled_df, X_test_scaled_df], ignore_index=True)

# Mostrar estructura final
print("\n✅ Dataset final listo para envío por Kafka:")
print(df_ready.head(3))
print(f"Shape final: {df_ready.shape}")

# ============================================================
# 🚀 4. LOAD TEMPORAL - Enviar dataset listo a Kafka
# ============================================================

topic_name = 'happiness_stream'

print(f"\n📡 Enviando registros a Kafka topic → {topic_name}")

for i, row in df_ready.iterrows():
    record = row.to_dict()
    producer.send(topic_name, value=record)
    print(f"📤 Enviado registro {i+1}/{len(df_ready)} → {record.get('Country', 'N/A')} ({record.get('Set')})")
    time.sleep(0.1)

producer.flush()
producer.close()

print("\n✅ Todos los registros fueron enviados exitosamente al topic Kafka.")
