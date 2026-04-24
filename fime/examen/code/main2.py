"""
Copyright 2026 [Tu Nombre/Tu Institución]

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

==============================================================================
Author: [Tu Nombre Completo]
Date: 23/04/2026
Description: 
Pipeline de calibración de sensor LiDAR construido "desde cero".
1. Segmentación de nube de puntos por intensidad (CSV).
2. Algoritmo K-Means propio para hallar los 3 centroides de los targets.
3. Algoritmo de optimización por Descenso de Gradiente propio, utilizando 
   derivadas numéricas para calcular los ángulos Pitch, Roll, Yaw.
==============================================================================
"""

import pandas as pd
import numpy as np

# ==========================================
# DATOS DE REFERENCIA
# ==========================================
# Máscara ideal M = {c_ref_i}
MASCARA_IDEAL = np.array([
    [ 0.495,  0.511, 2.000],   # Target 1
    [-0.503,  0.500, 2.000],   # Target 2
    [-0.006, -0.499, 2.000],   # Target 3
])

# ==========================================
# ETAPA 1: LECTURA Y SEGMENTACIÓN
# ==========================================
def segmentacion_umbral(ruta_archivo, umbral_minimo):
    """Filtra la nube de puntos descartando el fondo por baja intensidad."""
    datos = pd.read_csv(ruta_archivo)
    # Conservamos solo puntos que superan el umbral establecido empíricamente
    datos_targets = datos[datos['I'] > umbral_minimo]
    return datos_targets[['x', 'y', 'z']].values

# ==========================================
# ETAPA 2: K-MEANS "DESDE CERO"
# ==========================================
def mi_kmeans_manual(puntos, k=3, max_iteraciones=100, tolerancia=1e-4):
    """Implementación manual del algoritmo K-Means."""
    np.random.seed(42) # Para reproducibilidad
    # 1. Inicialización: elegimos k puntos al azar como primeros centroides
    indices_iniciales = np.random.choice(puntos.shape[0], k, replace=False)
    centroides = puntos[indices_iniciales]
    
    for _ in range(max_iteraciones):
        # 2. Calcular distancias euclidianas de cada punto a todos los centroides
        # Expandimos dimensiones para que numpy haga el cálculo matricial rápido
        distancias = np.linalg.norm(puntos[:, np.newaxis] - centroides, axis=2)
        
        # 3. Asignación: cada punto se va al clúster del centroide más cercano
        etiquetas = np.argmin(distancias, axis=1)
        
        # 4. Actualización: nuevos centroides son el promedio de sus puntos asignados
        nuevos_centroides = np.array([
            puntos[etiquetas == i].mean(axis=0) if np.any(etiquetas == i) else centroides[i]
            for i in range(k)
        ])
        
        # 5. Condición de paro: si los centroides ya no se mueven, terminamos
        desplazamiento = np.linalg.norm(nuevos_centroides - centroides, axis=1)
        if np.all(desplazamiento < tolerancia):
            break
            
        centroides = nuevos_centroides
        
    return centroides

def ordenar_centroides(observados, referencia):
    """
    K-means devuelve los clústeres en orden aleatorio.
    Esta función asocia cada centroide medido con el ideal más cercano 
    para no comparar el Disco 1 con el Disco 3 en la función de costo.
    """
    centroides_ordenados = np.zeros_like(observados)
    usados = []
    for i, c_ref in enumerate(referencia):
        distancias = np.linalg.norm(observados - c_ref, axis=1)
        # Evitar reasignar el mismo centroide dos veces
        for idx_usado in usados:
            distancias[idx_usado] = np.inf
        idx_mas_cercano = np.argmin(distancias)
        centroides_ordenados[i] = observados[idx_mas_cercano]
        usados.append(idx_mas_cercano)
    return centroides_ordenados

# ==========================================
# ETAPA 3: OPTIMIZACIÓN (DESCENSO DE GRADIENTE DESDE CERO)
# ==========================================
def calcular_rotacion(roll, pitch, yaw):
    """Matriz R = Rz * Ry * Rx"""
    Rx = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
    Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

def calcular_costo_J(angulos, observados, ideales):
    """Suma de los errores al cuadrado: J = Sum( || R*c_obs - c_ref ||^2 )"""
    R = calcular_rotacion(angulos[0], angulos[1], angulos[2])
    costo_total = 0.0
    for i in range(3):
        punto_rotado = R @ observados[i]
        costo_total += np.sum((punto_rotado - ideales[i])**2)
    return costo_total

def optimizador_descenso_gradiente(observados, ideales, tasa_aprendizaje=0.1, iteraciones=1000, h=1e-5):
    """
    Implementación del algoritmo de optimización utilizando 
    diferencias finitas para aproximar el gradiente.
    """
    # Inicializamos parámetros (Roll, Pitch, Yaw)
    angulos = np.array([0.0, 0.0, 0.0])
    
    for _ in range(iteraciones):
        gradiente = np.zeros(3)
        
        # Calculamos la derivada parcial para cada ángulo (numéricamente)
        for i in range(3):
            # Derivada central: ( f(x+h) - f(x-h) ) / 2h
            angulos_mas = angulos.copy()
            angulos_mas[i] += h
            costo_mas = calcular_costo_J(angulos_mas, observados, ideales)
            
            angulos_menos = angulos.copy()
            angulos_menos[i] -= h
            costo_menos = calcular_costo_J(angulos_menos, observados, ideales)
            
            gradiente[i] = (costo_mas - costo_menos) / (2 * h)
            
        # Paso en dirección contraria al gradiente
        nuevos_angulos = angulos - (tasa_aprendizaje * gradiente)
        
        # Paro temprano si ya no hay cambio significativo
        if np.linalg.norm(nuevos_angulos - angulos) < 1e-7:
            angulos = nuevos_angulos
            break
            
        angulos = nuevos_angulos
        
    return angulos

# ==========================================
# EJECUCIÓN DEL FLUJO DE TRABAJO
# ==========================================
if __name__ == "__main__":
    
    # 1. SEGMENTACIÓN
    # Asegúrate de tener el archivo correcto en tu entorno
    # pts_cartulina = segmentacion_umbral('mi_nube_lidar.csv', umbral_minimo=150)
    
    # --- SIMULACIÓN PARA DEMOSTRACIÓN (Borrar si usas el CSV real) ---
    pts_cartulina = np.random.rand(100, 3) + MASCARA_IDEAL[0] # Dummy data
    # -----------------------------------------------------------------
    
    # 2. CLUSTERIZACIÓN (K-MEANS)
    centroides_desordenados = mi_kmeans_manual(pts_cartulina, k=3)
    
    # IMPORTANTE: Alinear los índices de K-Means con la máscara real
    centroides_listos = ordenar_centroides(centroides_desordenados, MASCARA_IDEAL)
    print("Centroides alineados obtenidos:\n", centroides_listos)
    
    # 3. OPTIMIZACIÓN (CALIBRACIÓN)
    angulos_optimos = optimizador_descenso_gradiente(centroides_listos, MASCARA_IDEAL)
    
    print("\n=== Ángulos de Calibración Optimizados ===")
    print(f"Pitch (Y): {angulos_optimos[1]:.6f} rad")
    print(f"Roll  (X): {angulos_optimos[0]:.6f} rad")
    print(f"Yaw   (Z): {angulos_optimos[2]:.6f} rad")