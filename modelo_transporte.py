# Entregable: Código Fuente - Modelo de Aprendizaje Supervisado
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Dataset simplificado basado en el proyecto de transporte masivo
data = {
    'Estacion_Llena': [1, 1, 0, 0], # 1: Sí, 0: No
    'Hora_Pico':      [1, 0, 1, 0], 
    'Enviar_Bus':     [1, 1, 0, 0]  # Target (Clasificación)
}
df = pd.DataFrame(data)

# Definición de variables
X = df[['Estacion_Llena', 'Hora_Pico']]
y = df['Enviar_Bus']

# Modelo basado en Árboles de Decisión (Cap. 17 Palma Méndez)
modelo = DecisionTreeClassifier(criterion='entropy')
modelo.fit(X, y)

# Generación del gráfico para el reporte
plt.figure(figsize=(8,5))
plot_tree(modelo, feature_names=['Estación Llena', 'Hora Pico'], 
          class_names=['No Enviar', 'Enviar'], filled=True)
plt.title("Árbol de Decisión - Gestión de Refuerzos en Transporte")
plt.show()