import numpy as np
import pandas as pd

np.random.seed(42)

N = 30000

data = pd.DataFrame({
    "cliente_id": range(1, N + 1),

    # Perfil del cliente
    "segmento_cliente": np.random.choice(
        ["Retail", "PYME", "Preferente"], N, p=[0.6, 0.3, 0.1]
    ),
    "tipo_producto": np.random.choice(
        ["Prestamo", "Tarjeta", "Hipotecario"], N, p=[0.5, 0.4, 0.1]
    ),

    # Deuda
    "dias_atraso": np.random.randint(1, 180, N),
    "monto_deuda": np.round(np.random.uniform(200, 20000, N), 2),
    "cuota_mensual": np.round(np.random.uniform(100, 2000, N), 2),
    "tasa_interes": np.round(np.random.uniform(0.01, 0.35, N), 3),

    # Historial
    "pagos_previos": np.random.randint(0, 20, N),
    "incumplimientos": np.random.randint(0, 10, N),

    # Gestión de cobranza
    "llamadas_realizadas": np.random.randint(0, 15, N),
    "promesas_pago": np.random.randint(0, 5, N),
    "visitas_campo": np.random.randint(0, 3, N),

    # Canales
    "canal_contacto": np.random.choice(
        ["Call", "WhatsApp", "Email", "Mixto"], N
    ),

    # Comportamiento reciente
    "dias_ultimo_contacto": np.random.randint(0, 60, N),
    "respondio_contacto": np.random.choice([0, 1], N, p=[0.4, 0.6]),

    # Variables adicionales
    "antiguedad_cliente_meses": np.random.randint(6, 120, N),
    "riesgo_crediticio": np.random.randint(1, 6, N),  # 1 bajo - 5 alto
    "score_interno": np.random.randint(300, 900, N)
})

# -----------------------------
# REGLAS PARA PRIORIDAD
# -----------------------------

conditions = []

for _, row in data.iterrows():
    score = 0

    score += row["dias_atraso"] * 0.4
    score += row["monto_deuda"] * 0.0002
    score += row["incumplimientos"] * 10
    score -= row["pagos_previos"] * 3
    score -= row["promesas_pago"] * 5

    if score > 80:
        conditions.append("Alta")
    elif score > 40:
        conditions.append("Media")
    else:
        conditions.append("Baja")

data["prioridad_cobranza"] = conditions

# Guardar dataset
data.to_csv("cobranza_sintetica.csv", index=False)

print("✅ Dataset generado: cobranza_sintetica.csv")
print(data["prioridad_cobranza"].value_counts())
