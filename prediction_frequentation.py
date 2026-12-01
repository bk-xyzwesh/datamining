
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.preprocessing import StandardScaler

print("Bibliothèques importées avec succès !")


# 1. CHARGEMENT DES DONNÉES

racine = Path(__file__).resolve().parent

# Rechercher le fichier CSV dans le dossier du projet
if not (racine / "FitZone_abonnes_nettoyes.csv").exists():
    racine = racine.parent

abonnes = pd.read_csv(
    racine / "FitZone_abonnes_nettoyes.csv"
)

print("\nDimensions des abonnés :", abonnes.shape)


# 2. PRÉPARATION DES DONNÉES

# Variable à prédire
y = abonnes["visites_par_mois"]

# Colonnes à exclure
colonnes_exclues = [
    "visites_par_mois",
    "abonne_id",
    "salle",
    "distance_km",
    "groupe_visites",
    "groupe_distance",
    "a_resilie",
    "resiliation_num"
]

# Sélectionner les variables explicatives
X = abonnes.drop(
    columns=colonnes_exclues,
    errors="ignore"
)

print("\nVariables explicatives :")
print(X.columns.tolist())

# Transformer les catégories en nombres
X = pd.get_dummies(X, dtype=int)

print("\nDimensions de X :", X.shape)
print("Dimensions de y :", y.shape)


# 3. SÉPARATION ENTRAÎNEMENT / TEST

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nDonnées d'entraînement :", X_train.shape)
print("Données de test :", X_test.shape)


# 4. MODÈLE 1 : RÉGRESSION LINÉAIRE

modele_lr = LinearRegression()

modele_lr.fit(X_train, y_train)

y_pred_lr = modele_lr.predict(X_test)

# Calcul des performances
mae_lr = mean_absolute_error(y_test, y_pred_lr)

rmse_lr = np.sqrt(
    mean_squared_error(y_test, y_pred_lr)
)

r2_lr = r2_score(y_test, y_pred_lr)

print("\n=== RÉGRESSION LINÉAIRE ===")
print("MAE :", round(mae_lr, 2))
print("RMSE :", round(rmse_lr, 2))
print("R² :", round(r2_lr, 3))


# 5. MODÈLE 2 : RANDOM FOREST

modele_rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

modele_rf.fit(X_train, y_train)

y_pred_rf = modele_rf.predict(X_test)

# Calcul des performances
mae_rf = mean_absolute_error(y_test, y_pred_rf)

rmse_rf = np.sqrt(
    mean_squared_error(y_test, y_pred_rf)
)

r2_rf = r2_score(y_test, y_pred_rf)

print("\n=== RANDOM FOREST ===")
print("MAE :", round(mae_rf, 2))
print("RMSE :", round(rmse_rf, 2))
print("R² :", round(r2_rf, 3))


# 6. COMPARAISON DES MODÈLES

comparaison_modeles = pd.DataFrame({
    "Modèle": ["Régression linéaire", "Random Forest"],
    "MAE": [mae_lr, mae_rf],
    "RMSE": [rmse_lr, rmse_rf],
    "R²": [r2_lr, r2_rf]
})

print("\n=== COMPARAISON DES MODÈLES ===")
print(comparaison_modeles.round(3).to_string(index=False))

# Identifier le meilleur modèle selon la MAE
meilleur_modele = comparaison_modeles.loc[
    comparaison_modeles["MAE"].idxmin(),
    "Modèle"
]

print("\nMeilleur modèle selon la MAE :", meilleur_modele)


# Dossier pour enregistrer les graphiques
figures = racine / "figures"
figures.mkdir(parents=True, exist_ok=True)


# GRAPHIQUE 1 : COMPARAISON DES MODÈLES

modeles = comparaison_modeles["Modèle"]
positions = np.arange(len(modeles))

largeur = 0.35

plt.figure(figsize=(9, 5))

barres_mae = plt.bar(
    positions - largeur / 2,
    comparaison_modeles["MAE"],
    largeur,
    label="MAE",
    color="#3B82F6"
)

barres_rmse = plt.bar(
    positions + largeur / 2,
    comparaison_modeles["RMSE"],
    largeur,
    label="RMSE",
    color="#F59E0B"
)

# Afficher les valeurs sur les barres
plt.bar_label(barres_mae, fmt="%.2f", padding=3)
plt.bar_label(barres_rmse, fmt="%.2f", padding=3)

plt.xticks(positions, modeles)
plt.ylabel("Erreur en nombre de visites")
plt.title("Comparaison : Régression linéaire et Random Forest")

plt.ylim(
    0,
    comparaison_modeles[["MAE", "RMSE"]].to_numpy().max() * 1.25
)

plt.legend()
plt.tight_layout()

plt.savefig(
    figures / "comparaison_modeles.png",
    dpi=150
)

plt.show()


# 7. IMPORTANCE DES VARIABLES

# Standardiser les variables explicatives
standardisation = StandardScaler()

X_train_standardise = standardisation.fit_transform(X_train)

# Entraîner une régression linéaire standardisée
modele_lr_standardise = LinearRegression()

modele_lr_standardise.fit(
    X_train_standardise,
    y_train
)

# Récupérer les coefficients
importance_variables = pd.DataFrame({
    "Variable": X.columns,
    "Coefficient": modele_lr_standardise.coef_
})

# Calculer l'importance des variables
importance_variables["Importance"] = (
    importance_variables["Coefficient"].abs()
)

# Identifier le sens de l'association
importance_variables["Sens"] = np.where(
    importance_variables["Coefficient"] > 0,
    "Positif",
    np.where(
        importance_variables["Coefficient"] < 0,
        "Négatif",
        "Nul"
    )
)

# Trier les variables par importance
importance_variables = importance_variables.sort_values(
    by="Importance",
    ascending=False
)

print("\n=== IMPORTANCE DES VARIABLES : RÉGRESSION LINÉAIRE ===")
print(
    importance_variables[
        ["Variable", "Coefficient", "Importance", "Sens"]
    ].round(3).to_string(index=False)
)


# GRAPHIQUE 2 : IMPORTANCE DES VARIABLES

# Sélectionner les 10 variables les plus importantes
top_variables = importance_variables.head(10)

plt.figure(figsize=(10, 6))

barres = plt.barh(
    top_variables["Variable"],
    top_variables["Importance"],
    color="#3B82F6"
)

# Afficher les valeurs sur les barres
plt.bar_label(barres, fmt="%.3f", padding=3)

plt.xlabel("Importance (valeur absolue du coefficient)")
plt.ylabel("Variables explicatives")
plt.title("Importance des variables dans la prédiction de la fréquentation")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    figures / "importance_variables_regression.png",
    dpi=150
)

plt.show()


# 8. IDENTIFIER LA VARIABLE LA PLUS IMPORTANTE

variable_importante = importance_variables.iloc[0]

print("\n=== VARIABLE LA PLUS IMPORTANTE ===")

print("Variable :", variable_importante["Variable"])

print(
    "Coefficient :",
    round(variable_importante["Coefficient"], 3)
)

print(
    "Importance :",
    round(variable_importante["Importance"], 3)
)

print("Sens :", variable_importante["Sens"])


# 9. ENREGISTREMENT DES RÉSULTATS

comparaison_modeles.to_csv(
    figures / "comparaison_modeles.csv",
    index=False
)

importance_variables.to_csv(
    figures / "importance_variables.csv",
    index=False
)

print("ANALYSE TERMINÉE AVEC SUCCÈS !")

print("\nGraphiques enregistrés dans :", figures)


