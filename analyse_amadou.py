import pandas as pd

# Importer les fichiers
abonnes = pd.read_csv("FitZone_abonnes.csv")
salles = pd.read_csv("FitZone_salles.csv")

# Afficher les dimensions
print("Dimensions du fichier abonnés :", abonnes.shape)
print("Dimensions du fichier salles :", salles.shape)

# Afficher les 5 premières lignes
print("\nLES 5 PREMIERS ABONNÉS")
print(abonnes.head())

print("\nLES 5 PREMIÈRES SALLES")
print(salles.head())

# Vérifier les valeurs manquantes
print("\nVALEURS MANQUANTES ABONNÉS")
print(abonnes.isnull().sum())

print("\nVALEURS MANQUANTES SALLES")
print(salles.isnull().sum())

# Compter les doublons
print("\nDOUBLONS")
print("Doublons abonnés :", abonnes.duplicated().sum())
print("Doublons salles :", salles.duplicated().sum())

# Récupérer les identifiants répétés
doublons_id = abonnes[
    abonnes.duplicated(subset=["abonne_id"], keep=False)
]

print("\nLignes répétées :")
print(doublons_id.sort_values("abonne_id").head(10))

print("\nAVANT NETTOYAGE")

nb_doublons = abonnes.duplicated().sum()
nb_ids_repetes = abonnes["abonne_id"].duplicated().sum()

print("Nombre de lignes :", len(abonnes))
print("Doublons exacts :", nb_doublons)

# Supprimer les doublons exacts
print("\nNETTOYAGE DES DOUBLONS")

lignes_avant = len(abonnes)
ids_valides = abonnes["abonne_id"].notna().all()

if ids_valides and nb_doublons == nb_ids_repetes:
    abonnes = abonnes.drop_duplicates().copy()
    print("Avant nettoyage :", lignes_avant)
    print("Après nettoyage :", len(abonnes))
    print("Lignes supprimées :", lignes_avant - len(abonnes))
else:
    print("ATTENTION : nettoyage non effectué.")
    print("Certains identifiants sont absents ou répétés")
    print("avec des informations différentes.")
    print("Il faut examiner ces lignes avant de continuer.")

# Vérifier les valeurs manquantes après suppression
print("\nVALEURS MANQUANTES APRÈS NETTOYAGE")
print(abonnes.isnull().sum())

# Afficher les créneaux manquants
print("\nCRÉNEAUX MANQUANTS")
print(abonnes[abonnes["creneau_habituel"].isnull()].head(10))

# Afficher les séances manquantes
print("\nCOACHING MANQUANT")
print(abonnes[abonnes["seances_coaching"].isnull()].head(10))

# Remplacer les créneaux manquants par Inconnu
print("\nTRAITEMENT DES CRÉNEAUX MANQUANTS")

print("Avant traitement :",
      abonnes["creneau_habituel"].isnull().sum())

abonnes["creneau_habituel"] = (
    abonnes["creneau_habituel"].fillna("Inconnu")
)

print("Après traitement :",
      abonnes["creneau_habituel"].isnull().sum())

# Remplacer les séances manquantes par la médiane
print("\nTRAITEMENT DU COACHING")

print("Avant traitement :",
      abonnes["seances_coaching"].isnull().sum())

mediane_coaching = abonnes["seances_coaching"].median()
print("Médiane :", mediane_coaching)

abonnes["seances_coaching"] = (
    abonnes["seances_coaching"].fillna(mediane_coaching)
)

print("Après traitement :",
      abonnes["seances_coaching"].isnull().sum())

# Résumé statistique des variables numériques
print("\nVÉRIFICATION DES VALEURS NUMÉRIQUES")
print(abonnes.describe())

# Vérifier les valeurs négatives
print("\nVÉRIFICATION DES VALEURS NÉGATIVES")

print("Prix négatifs :",
      (abonnes["prix_mensuel_eur"] < 0).sum())

print("Distances négatives :",
      (abonnes["distance_domicile_m"] < 0).sum())

print("Visites négatives :",
      (abonnes["visites_par_mois"] < 0).sum())

print("Séances négatives :",
      (abonnes["seances_coaching"] < 0).sum())

print("Anciennetés négatives :",
      (abonnes["anciennete_mois"] < 0).sum())

# Afficher les anciennetés incorrectes
print("\nABONNÉS AVEC UNE ANCIENNETÉ NÉGATIVE")

abonnes_incoherents = abonnes.loc[
    abonnes["anciennete_mois"] < 0,
    ["abonne_id", "anciennete_mois"]
]

print(abonnes_incoherents)

# Corriger les anciennetés négatives
print("\nCORRECTION DES ANCIENNETÉS")

abonnes.loc[
    abonnes["anciennete_mois"] < 0,
    "anciennete_mois"
] = float("nan")

# Calculer la médiane sans les valeurs négatives
mediane_anciennete = abonnes["anciennete_mois"].median()
print("Médiane :", mediane_anciennete)

abonnes["anciennete_mois"] = (
    abonnes["anciennete_mois"].fillna(mediane_anciennete)
)

print("Anciennetés négatives restantes :",
      (abonnes["anciennete_mois"] < 0).sum())

print("Valeurs manquantes restantes :",
      abonnes["anciennete_mois"].isnull().sum())

# Vérifier les données des salles
print("\nVÉRIFICATION DES SALLES")
print(salles.describe())

print("\nINCOHÉRENCES DES SALLES")

print("Surfaces nulles ou négatives :",
      (salles["surface_m2"] <= 0).sum())

print("Nombre de coachs négatif :",
      (salles["nb_coachs"] < 0).sum())

print("Anciennetés d'ouverture négatives :",
      (salles["ouverte_depuis_mois"] < 0).sum())

print("Noms de salles répétés :",
      salles["salle"].duplicated().sum())

# Vérifier que chaque abonné appartient à une salle existante
print("\nVÉRIFICATION ABONNÉS / SALLES")

salles_inconnues = abonnes[
    ~abonnes["salle"].isin(salles["salle"])
]

print("Abonnés avec une salle inconnue :", len(salles_inconnues))


# QUESTION 1 : Analyse des résiliations

# Compter les résiliés et les non-résiliés
print("\nRÉPARTITION DES RÉSILIATIONS")

repartition = abonnes["a_resilie"].value_counts()
print(repartition)

# Calculer les pourcentages
pourcentages = (
    abonnes["a_resilie"].value_counts(normalize=True) * 100
)

print("\nPOURCENTAGE DES RÉSILIATIONS")
print(pourcentages.round(2))


print("\nPRIX ET RÉSILIATIONS")

# Comparer les prix moyens
prix_moyen = abonnes.groupby("a_resilie")["prix_mensuel_eur"].mean()

print("\nPrix moyen selon la résiliation :")
print(prix_moyen)

# Comparer les prix médians
prix_median = abonnes.groupby("a_resilie")["prix_mensuel_eur"].median()

print("\nPrix médian selon la résiliation :")
print(prix_median)


print("\nRÉSILIATIONS PAR FORMULE")

# Transformer oui en 1 et non en 0
abonnes["resiliation_num"] = (
    abonnes["a_resilie"].map({"oui": 1, "non": 0})
)

# Calculer le taux de résiliation par formule
taux_formule = (
    abonnes.groupby("formule")["resiliation_num"]
    .agg(["count", "sum", "mean"])
)

taux_formule["mean"] = taux_formule["mean"] * 100

print(taux_formule.round(2))


# Comparer les résiliations selon les horaires
print("\nRÉSILIATIONS SELON LES CRÉNEAUX")

taux_creneaux = (
    abonnes.groupby("creneau_habituel")["resiliation_num"]
    .agg(["count", "sum", "mean"])
)

taux_creneaux["mean"] = taux_creneaux["mean"] * 100

print(taux_creneaux.round(2))


print("\nFRÉQUENTATION ET RÉSILIATIONS")

# Calculer la moyenne des visites pour chaque groupe
visites_moyennes = (
    abonnes.groupby("a_resilie")["visites_par_mois"].mean()
)

print("\nVisites moyennes selon la résiliation :")
print(visites_moyennes)

# Créer trois groupes de fréquentation
abonnes["groupe_visites"] = pd.cut(
    abonnes["visites_par_mois"],
    bins=[0, 10, 20, float("inf")],
    labels=[
        "0 à 10 visites",
        "11 à 20 visites",
        "Plus de 20 visites"
    ],
    include_lowest=True
)

# Calculer le taux de résiliation de chaque groupe
taux_visites = (
    abonnes.groupby("groupe_visites", observed=True)["resiliation_num"]
    .agg(["count", "sum", "mean"])
)

taux_visites["mean"] = taux_visites["mean"] * 100

print("\nTAUX DE RÉSILIATION SELON LES VISITES")
print(taux_visites.round(2))


print("\nRÉCLAMATIONS ET RÉSILIATIONS")

# Comparer le nombre moyen de réclamations
reclamations_moyennes = (
    abonnes.groupby("a_resilie")["reclamations"].mean()
)

print("\nNombre moyen de réclamations :")
print(reclamations_moyennes)

# Calculer le taux de résiliation selon les réclamations
taux_reclamations = (
    abonnes.groupby("reclamations")["resiliation_num"]
    .agg(["count", "sum", "mean"])
)

taux_reclamations["mean"] = taux_reclamations["mean"] * 100

print("\nTAUX DE RÉSILIATION PAR NOMBRE DE RÉCLAMATIONS")
print(taux_reclamations.round(2))


# QUESTION 2 : Distance et résiliations

print("\nDISTANCE ET RÉSILIATIONS")

# Convertir les mètres en kilomètres
abonnes["distance_km"] = (
    abonnes["distance_domicile_m"] / 1000
)

# Comparer les distances moyennes
distance_moyenne = (
    abonnes.groupby("a_resilie")["distance_km"].mean()
)

print("\nDistance moyenne selon la résiliation :")
print(distance_moyenne.round(2))

# Comparer les distances médianes
distance_mediane = (
    abonnes.groupby("a_resilie")["distance_km"].median()
)

print("\nDistance médiane selon la résiliation :")
print(distance_mediane.round(2))


print("\nTAUX DE RÉSILIATION SELON LA DISTANCE")

# Créer trois groupes de distance
abonnes["groupe_distance"] = pd.cut(
    abonnes["distance_km"],
    bins=[0, 3, 6, float("inf")],
    labels=["0 à 3 km", "3 à 6 km", "Plus de 6 km"],
    include_lowest=True
)

# Calculer le taux de résiliation par distance
taux_distance = (
    abonnes.groupby("groupe_distance", observed=True)["resiliation_num"]
    .agg(["count", "sum", "mean"])
)

taux_distance["mean"] = taux_distance["mean"] * 100

print(taux_distance.round(2))