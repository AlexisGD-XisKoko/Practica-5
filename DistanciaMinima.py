import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from scipy.spatial.distance import cdist

# --- Definición del Clasificador de Distancia Mínima ---

class MinimumDistanceClassifier(BaseEstimator, ClassifierMixin):
    """
    Clasificador de Distancia Mínima (Euclidiana).
    """
    def __init__(self):
        self.prototypes_ = None
        self.classes_ = None
        self.prototype_matrix_ = None

    def fit(self, X, y):
        """
        Calcula los prototipos (centroides) para cada clase.
        
        X: features
        y: labels
        """
        # Asegurarse de que sean arrays de numpy
        X = np.asarray(X)
        y = np.asarray(y)
        
        # Obtener las clases únicas
        self.classes_ = np.unique(y)
        
        # Calcular el prototipo (media) para cada clase
        self.prototypes_ = {}
        prototype_list = []
        for c in self.classes_:
            X_c = X[y == c]
            prototype_c = np.mean(X_c, axis=0)
            self.prototypes_[c] = prototype_c
            prototype_list.append(prototype_c)
        
        # Almacenar prototipos en una matriz 
        self.prototype_matrix_ = np.array(prototype_list)
        
        return self

    def predict(self, X):
        """
        Predice la clase para las muestras en X.
        
        X: muestras a clasificar
        """
        # Asegurarse de que sea un array de numpy
        X = np.asarray(X)
        
        # Verificar que el clasificador ha sido entrenado
        if self.prototypes_ is None:
            raise RuntimeError("El clasificador no ha sido entrenado. Llama a 'fit' primero.")
            
        # Calcular la distancia de cada muestra en X a cada prototipo
        distances = cdist(X, self.prototype_matrix_)
        
        closest_class_indices = np.argmin(distances, axis=1)
        
        y_pred = self.classes_[closest_class_indices]
        
        return y_pred

# --- 1. Carga y Preparación de Datos ---

# Cargar el dataset
file_path = 'heart.csv'
df = pd.read_csv(file_path)

print("--- Información Inicial del Dataset ---")
df.info()
print("\n--- Primeras filas del Dataset ---")
print(df.head())

# Separar características (X) y variable objetivo (y)
X = df.drop('HeartDisease', axis=1)
y = df['HeartDisease']

# Identificar columnas categóricas para convertirlas a variables dummy
categorical_cols = X.select_dtypes(include=['object', 'category']).columns
print(f"\nColumnas categóricas a codificar: {list(categorical_cols)}")

# Aplicar One-Hot Encoding (get_dummies) a las columnas categóricas
X_processed = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

print("\n--- Primeras filas del Dataset Procesado (con dummies) ---")
print(X_processed.head())

# Convertir a arrays de NumPy para sklearn
X_np = X_processed.values
y_np = y.values

# --- 2. Validación Hold-Out (70/30) ---

print("\n\n--- 1. Método de Validación: Hold-Out (70/30) ---")

# Dividir los datos: 70% entrenamiento, 30% prueba
X_train, X_test, y_train, y_test = train_test_split(
    X_np, y_np, test_size=0.3, random_state=42, stratify=y_np
)

# Crear el pipeline: 1. Escalar datos, 2. Clasificar
pipeline_holdout = Pipeline([
    ('scaler', StandardScaler()),
    ('mdc', MinimumDistanceClassifier())
])

# Entrenar el pipeline
pipeline_holdout.fit(X_train, y_train)

# Predecir en el conjunto de prueba
y_pred_holdout = pipeline_holdout.predict(X_test)

# Calcular métricas de desempeño
acc_holdout = accuracy_score(y_test, y_pred_holdout)
cm_holdout = confusion_matrix(y_test, y_pred_holdout)

print(f"Accuracy (Hold-Out): {acc_holdout:.4f}")
print("Matriz de Confusión (Hold-Out):")
print(cm_holdout)

# --- 3. Validación Cruzada (10-Fold) ---

print("\n\n--- 2. Método de Validación: 10-Fold Cross-Validation ---")

# Crear el pipeline
pipeline_cv = Pipeline([
    ('scaler', StandardScaler()),
    ('mdc', MinimumDistanceClassifier())
])

# Configurar la estrategia de validación cruzada estratificada
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# a) Calcular el Accuracy promedio
cv_scores = cross_val_score(pipeline_cv, X_np, y_np, cv=skf, scoring='accuracy')

print(f"Accuracy (10-Fold CV): {np.mean(cv_scores):.4f} +/- {np.std(cv_scores):.4f}")
print("Accuracy en cada Fold:")
print(cv_scores)

# b) Calcular la Matriz de Confusión general
y_pred_cv = cross_val_predict(pipeline_cv, X_np, y_np, cv=skf)

# Calcular la matriz de confusión sobre el total de predicciones
cm_cv = confusion_matrix(y_np, y_pred_cv)

print("\nMatriz de Confusión (10-Fold CV - Agregada):")
print(cm_cv)

print("\n\nProceso completado.")