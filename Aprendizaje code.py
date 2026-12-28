# Celda 1: Importación de librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración visual
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)

# Celda 2: Carga del dataset
# Nota: Este archivo suele requerir encoding='latin1' o 'ISO-8859-1'
df = pd.read_csv('DataCoSupplyChainDataset.csv', encoding='ISO-8859-1')

print(f"Dimensiones del dataset: {df.shape[0]} filas y {df.shape[1]} columnas")
print("\nPrimeras 3 filas:")
display(df.head(3))

# Celda 3: Diagnóstico de nulos y tipos de datos
print("\nValores nulos por columna (solo columnas con nulos):")
nulos = df.isnull().sum()
print(nulos[nulos > 0].sort_values(ascending=False))

# Celda 4: Análisis de la variable objetivo (Late_delivery_risk)
print("\nDistribución de la variable objetivo (Late_delivery_risk):")
print(df['Late_delivery_risk'].value_counts(normalize=True) * 100)

plt.figure(figsize=(6, 4))
sns.countplot(x='Late_delivery_risk', data=df, palette='viridis')
plt.title('Distribución de Entregas: A tiempo (0) vs. Retrasadas (1)')
plt.xlabel('Riesgo de Entrega Tardía')
plt.ylabel('Cantidad de Órdenes')
plt.show()