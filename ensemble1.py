# Importiamo le librerie necessarie
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score

# Carichiamo il dataset Iris
iris = load_iris()
X = iris.data  # Caratteristiche
y = iris.target  # Etichette delle classi

# Suddividiamo il dataset in dati di addestramento e test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Creiamo un classificatore base: un albero decisionale
base_classifier = DecisionTreeClassifier()

# Creiamo il modello di Bagging utilizzando l'albero decisionale come base
bagging_model = BaggingClassifier(base_classifier, n_estimators=50, random_state=42)

# Addestriamo il modello di Bagging
bagging_model.fit(X_train, y_train)

# Facciamo delle previsioni sui dati di test
y_pred = bagging_model.predict(X_test)

# Calcoliamo l'accuratezza delle previsioni
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuratezza del modello di Bagging: {accuracy:.2f}')
