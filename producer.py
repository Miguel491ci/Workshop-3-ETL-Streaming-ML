# ============================================================
# 📤 KAFKA PRODUCER - MODO TEST
# Envia registros del dataset limpio (df_full)
# ============================================================

from kafka import KafkaProducer
import json
import pandas as pd
import time

# ------------------------------------------
# 🔹 1. Cargar dataset de prueba
# ------------------------------------------
# Este CSV debe contener las columnas limpias originales:
# Country, Region, GDP per capita, Social support, Healthy life expectancy,
# Freedom, Generosity, Perceptions of corruption, Score

df = pd.read_csv('happiness_features.csv')
print(f"✅ Dataset cargado con {len(df)} registros de prueba.")

# ------------------------------------------
# 🔹 2. Configurar Kafka Producer
# ------------------------------------------
producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

topic_name = 'happiness_stream'

# ------------------------------------------
# 🔹 3. Enviar los registros uno a uno
# ------------------------------------------
for i, row in df.iterrows():
    record = row.to_dict()
    producer.send(topic_name, value=record)
    print(f"📤 Enviado registro {i+1}/{len(df)} → {record.get('Country', 'N/A')}")
    time.sleep(0.3)  # pequeña pausa para simular streaming

producer.flush()
producer.close()

print("\n✅ Todos los registros fueron enviados exitosamente al topic.")
