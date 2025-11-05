# ============================================================
# 📥 KAFKA CONSUMER - MODO TEST
# Hace one-hot encoding de Region, escala, predice y guarda
# ============================================================

from kafka import KafkaConsumer
import json
import pickle
import pandas as pd
import mysql.connector
from sklearn.preprocessing import OneHotEncoder

# ------------------------------------------
# 🔹 1. Configuración MySQL
# ------------------------------------------
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'happiness_streaming'
}

# ------------------------------------------
# 🔹 2. Cargar modelo y scaler
# ------------------------------------------
with open('happiness_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

print("✅ Modelo y scaler cargados correctamente.")

# ------------------------------------------
# 🔹 3. Cargar categorías de región (mismo orden que en entrenamiento)
# ------------------------------------------
# ⚠️ IMPORTANTE: debe coincidir con las regiones presentes en el modelo entrenado
REGION_CATEGORIES = [
    'Western Europe', 'North America',
    'Middle East and Northern Africa', 'Latin America and Caribbean',
    'Southeastern Asia', 'Central and Eastern Europe', 'Eastern Asia',
    'Sub-Saharan Africa', 'Southern Asia'
]

encoder = OneHotEncoder(categories=[REGION_CATEGORIES], handle_unknown='ignore', sparse_output=False)

# Crear DataFrame ficticio para ajustar encoder
encoder.fit(pd.DataFrame(REGION_CATEGORIES, columns=['Region']))

# ------------------------------------------
# 🔹 4. Conexión a MySQL
# ------------------------------------------
conn = mysql.connector.connect(**DB_CONFIG)
cursor = conn.cursor()

# ------------------------------------------
# 🔹 5. Configurar Kafka Consumer
# ------------------------------------------
consumer = KafkaConsumer(
    'happiness_stream',
    bootstrap_servers=['localhost:9092'],
    group_id='happiness_consumer_group',   # 👈 nombre fijo
    value_deserializer=lambda x: json.loads(x.decode('utf-8')),
    auto_offset_reset='earliest',
    enable_auto_commit=True
)

print("📡 Esperando mensajes de Kafka...\n")

# ------------------------------------------
# 🔹 6. Procesar mensajes (modo test)
# ------------------------------------------
for message in consumer:
    record = message.value
    print(f"📥 Recibido: {record.get('Country', 'N/A')}")

    # Crear DataFrame con un solo registro
    df_record = pd.DataFrame([record])

    # ================================
    # 🔸 One-hot encoding de Region
    # ================================
    region_encoded = encoder.transform(df_record[['Region']])
    region_encoded_df = pd.DataFrame(
        region_encoded,
        columns=[f"Region_{cat}" for cat in REGION_CATEGORIES]
    )

    # ================================
    # 🔸 Combinar features
    # ================================
    numeric_features = [
        'GDP per capita', 'Social support', 'Healthy life expectancy',
        'Freedom', 'Perceptions of corruption', 'Generosity', 'Year'
    ]


    df_model_input = pd.concat([df_record[numeric_features], region_encoded_df], axis=1)

    # Reordenar columnas al orden del scaler
    df_model_input = df_model_input.reindex(columns=scaler.feature_names_in_, fill_value=0)

    # Escalar
    X_scaled = scaler.transform(df_model_input)

    # ================================
    # 🔸 Predicción
    # ================================
    y_pred = float(model.predict(X_scaled)[0])
    y_actual = float(df_record['Score'].values[0])

    # ================================
    # 🔸 Guardar en MySQL
    # ================================
    cursor.execute('''
        INSERT INTO predictions
        (country, region, year, gdp_per_capita, social_support, healthy_life_expectancy,
        freedom, generosity, perceptions_of_corruption, predicted_score, actual_score)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
    ''', (
        df_record['Country'].values[0],
        df_record['Region'].values[0],
        int(df_record['Year'].values[0]),
        float(df_record['GDP per capita'].values[0]),
        float(df_record['Social support'].values[0]),
        float(df_record['Healthy life expectancy'].values[0]),
        float(df_record['Freedom'].values[0]),
        float(df_record['Generosity'].values[0]),
        float(df_record['Perceptions of corruption'].values[0]),
        y_pred,
        y_actual
    ))

    conn.commit()
    print(f"✅ Guardado: {record['Country']} → Predicho={y_pred:.3f} | Real={y_actual:.3f}\n")
