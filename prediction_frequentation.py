
# PROJET FITZONE - DATA MINING

# 1. IMPORTATION DES BIBLIOTHEQUES

import pandas as pd
import numpy as np
import matplotlib.pyplot as pyplot

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("Bibliotheques importees avec succes !")


# 2. CHARGEMENT DES DONNEES

racine = Path(__file__).resolve().parent

abonnes = pd.read_csv(
    racine / "data" / "raw" / "FitZone_abonnes_nettoyes.csv"
)

salles = pd.read_csv(
    racine / "data" / "raw" / "FitZone_salles_nettoyees.csv"
)


# 3. PREPARATION DES DONNEES POUR LA PREDICTION

# Variable à prédire
y = abonnes["visites_par_mois"]

# Variables explicatives
X = abonnes.drop(columns=["visites_par_mois", "abonne_id"])

print("\nDimensions de X :", X.shape)
print("Dimensions de y :", y.shape)


# 4. IDENTIFICATION DES VARIABLES CATEGORIELLES

print("\nVariables catégorielles :")
print(X.select_dtypes(include=["object"]).columns)


# 5. ENCODAGE DES VARIABLES CATEGORIELLES

X = pd.get_dummies(X, dtype=int)

print("Dimensions de X après encodage :", X.shape)


# 6. SEPARATION DES DONNEES ENTRAINEMENT ET TEST

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Données d'entraînement :", X_train.shape)
print("Données de test :", X_test.shape)


# 7. MODELE DE REGRESSION LINEAIRE

modele = LinearRegression()

print("\nModèle de régression linéaire créé avec succès !")

modele.fit(X_train, y_train)

print("Entraînement du modèle terminé !")


# 8. PREDICTIONS AVEC LA REGRESSION LINEAIRE

y_pred = modele.predict(X_test)

print("Premières prédictions :")
print(y_pred[:10])

comparaison = pd.DataFrame({
    "Valeurs réelles": y_test.values,
    "Valeurs prédites": y_pred
})

print("\nComparaison entre les valeurs réelles et prédites :")
print(comparaison.head(10))


# 9. EVALUATION DE LA REGRESSION LINEAIRE

mae = mean_absolute_error(y_test, y_pred)

print("Erreur absolue moyenne (MAE) :", mae)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("Erreur quadratique moyenne (RMSE) :", rmse)

r2 = r2_score(y_test, y_pred)

print("Coefficient de détermination (R²) :", r2)


# 10. GRAPHIQUE REGRESSION LINEAIRE

pyplot.figure(figsize=(8, 5))

pyplot.scatter(y_test, y_pred, label="Prédictions")

minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

pyplot.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Prédiction parfaite"
)

pyplot.xlabel("Valeurs réelles")
pyplot.ylabel("Valeurs prédites")
pyplot.title("Comparaison des valeurs réelles et prédites")
pyplot.legend()

pyplot.show()


# 11. MODELE RANDOM FOREST

modele_rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

print("\nModèle Random Forest créé avec succès !")

modele_rf.fit(X_train, y_train)

print("Entraînement du modèle Random Forest terminé !")


# 12. PREDICTIONS AVEC RANDOM FOREST

y_pred_rf = modele_rf.predict(X_test)

print("Premières prédictions Random Forest :")
print(y_pred_rf[:10])


# 13. EVALUATION DU MODELE RANDOM FOREST

mae_rf = mean_absolute_error(y_test, y_pred_rf)

rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))

r2_rf = r2_score(y_test, y_pred_rf)

print("\nRésultats Random Forest :")
print("MAE :", mae_rf)
print("RMSE :", rmse_rf)
print("R² :", r2_rf)


# 14. COMPARAISON DES DEUX MODELES

comparaison_modeles = pd.DataFrame({
    "Modèle": ["Régression linéaire", "Random Forest"],
    "MAE": [mae, mae_rf],
    "RMSE": [rmse, rmse_rf],
    "R²": [r2, r2_rf]
})

print("\nComparaison des modèles :")
print(comparaison_modeles)


# 15. IMPORTANCE DES VARIABLES AVEC RANDOM FOREST

importances = pd.DataFrame({
    "Variable": X_train.columns,
    "Importance": modele_rf.feature_importances_
})

importances = importances.sort_values(
    by="Importance",
    ascending=False
)

print("\nImportance des 10 variables les plus influentes :")
print(importances.head(10))


# 16. GRAPHIQUE DES 10 VARIABLES LES PLUS IMPORTANTES

top_10 = importances.head(10)

pyplot.figure(figsize=(10, 6))

pyplot.barh(
    top_10["Variable"],
    top_10["Importance"]
)

pyplot.xlabel("Importance")
pyplot.ylabel("Variables")
pyplot.title("Les 10 variables les plus importantes pour prédire les visites")

pyplot.gca().invert_yaxis()
pyplot.tight_layout()

pyplot.show()



print("\nAnalyse de la prediction de frequentation terminee !")