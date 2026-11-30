from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as pyplot

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("Bibliotheques importees avec succes !")

# Définir le chemin racine du projet
racine = Path(__file__).resolve().parents[1]

# 1. Chargement des données

abonnes = pd.read_csv(racine / "data" / "processed" / "FitZone_abonnes_nettoyes.csv")

salles = pd.read_csv(racine / "data" / "processed" / "FitZone_salles_nettoyees.csv")


# Préparation des données pour la prédiction

# Variable à prédire
y = abonnes["visites_par_mois"]

# Variables utilisées pour effectuer la prédiction
X = abonnes.drop(columns=["visites_par_mois", "abonne_id"])

print("Dimensions de X :", X.shape)
print("Dimensions de Y :", y.shape)


# Identifier les variables catégorielles
print("Variables catégorielles :")
print(X.select_dtypes(include=["object", "string"]).columns)



# Transformer les variables catégorielles en nombres
X = pd.get_dummies(X, dtype=int)

print("Dimensions de X après encodage :", X.shape)


# Séparation des données : 80 % entraînement et 20 % test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Données d'entraînement :", X_train.shape)
print("Données de test :", X_test.shape)


print("LinearRegression importé avec succès !")



# Création du modèle de régression linéaire
modele = LinearRegression()

print("Modèle de régression linéaire créé avec succès !")


# Entraînement du modèle
modele.fit(X_train, y_train)

print("Entraînement du modèle terminé !")


# Effectuer les prédictions sur les données de test
y_pred = modele.predict(X_test)

print("Premières prédictions :")
print(y_pred[:10])


# Comparer les prédictions aux valeurs réelles
comparaison = pd.DataFrame({
    "Valeurs réelles": y_test.values,
    "Valeurs prédites": y_pred
})

print("\nComparaison entre les valeurs réelles et prédites :")
print(comparaison.head(10))



# Importer la métrique MAE
# Calculer l'erreur absolue moyenne
mae = mean_absolute_error(y_test, y_pred)

print("Erreur absolue moyenne (MAE) :", mae)


# Calculer le RMSE
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("Erreur quadratique moyenne (RMSE) :", rmse)

# Calculer le coefficient de détermination
r2 = r2_score(y_test, y_pred)

print("Coefficient de détermination (R²) :", r2)


# Comparaison des valeurs réelles et prédites
pyplot.figure(figsize=(8, 5))

pyplot.scatter(y_test, y_pred, label="Prédictions")

# Ajouter la ligne de prédiction parfaite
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
pyplot.tight_layout()
pyplot.savefig(figures / "comparaison_predictions.png", dpi=150)
if pyplot.get_backend().lower() != "agg":
    pyplot.show()


# Création du modèle Random Forest
modele_rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

print("Modèle Random Forest créé avec succès !")

# Entraînement du modèle Random Forest
modele_rf.fit(X_train, y_train)

print("Entraînement du modèle Random Forest terminé !")


# Effectuer les prédictions avec Random Forest
y_pred_rf = modele_rf.predict(X_test)

print("Premières prédictions Random Forest :")
print(y_pred_rf[:10])


# Évaluation du modèle Random Forest

# Calcul du MAE
mae_rf = mean_absolute_error(y_test, y_pred_rf)

# Calcul du RMSE
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))

# Calcul du R²
r2_rf = r2_score(y_test, y_pred_rf)

# Affichage des résultats
print("\nRésultats Random Forest :")
print("MAE :", mae_rf)
print("RMSE :", rmse_rf)
print("R² :", r2_rf)

# Comparaison des deux modèles

comparaison_modeles = pd.DataFrame({
    "Modèle": ["Régression linéaire", "Random Forest"],
    "MAE": [mae, mae_rf],
    "RMSE": [rmse, rmse_rf],
    "R²": [r2, r2_rf]
})

print("\nComparaison des modèles :")
print(comparaison_modeles)


# Identifier l'importance des variables avec la régression linéaire

coefficients = pd.DataFrame({
    "Variable": X_train.columns,
    "Coefficient": modele.coef_
})

# Trier les variables selon la valeur absolue de leurs coefficients
coefficients["Importance"] = coefficients["Coefficient"].abs()

coefficients = coefficients.sort_values(
    by="Importance",
    ascending=False
)

print("\nImportance des 10 variables les plus influentes :")
print(coefficients.head(10))


# Graphique des 10 variables les plus importantes

top_10 = coefficients.head(10)

pyplot.figure(figsize=(10, 6))

pyplot.barh(
    top_10["Variable"],
    top_10["Coefficient"]
)

pyplot.xlabel("Valeur du coefficient")
pyplot.ylabel("Variables")
pyplot.title("Importance des variables dans la régression linéaire")

pyplot.axvline(x=0, linestyle="--")

pyplot.gca().invert_yaxis()
pyplot.tight_layout()
pyplot.savefig(figures / "importance_variables_regression.png", dpi=150)
if pyplot.get_backend().lower() != "agg":
    pyplot.show()