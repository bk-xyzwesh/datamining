# datamining
FitZone --- Projet de Datamining

1. Présentation du projet
Ce projet de Data Mining a pour objectif d'aider FitZone, un réseau de salles de sport, à mieux comprendre le comportement de ses abonnés et à améliorer leur fidélisation.

L'entreprise possède 14 salles de sport en Île-de-France et dispose de données sur les abonnés, leurs abonnements, leur fréquentation et les caractéristiques des salles. Le projet exploite ces données pour analyser les résiliations, prédire la fréquentation, cibler les abonnés à contacter, segmenter les profils et détecter les comportements atypiques.


2. Problématique
Comment exploiter les données de FitZone pour comprendre les comportements des abonnés, anticiper les risques de résiliation et aider l'entreprise à prendre de meilleures décisions commerciales ?


3. Objectifs
- Comprendre les différences entre les abonnés qui restent et ceux qui résilient.
- Étudier le lien entre la distance domicile--salle et les résiliations.
- Prédire le nombre de visites mensuelles des abonnés.
- Identifier les variables associées à la fréquentation.
- Repérer les abonnés présentant un risque élevé de résiliation afin de mieux cibler les appels.
- Comparer différentes stratégies de ciblage.
- Regrouper les abonnés en profils similaires.
- Comparer la contribution commerciale des segments.
- Détecter les abonnés dont le comportement est atypique.

4. Données utilisées
Le projet s'appuie sur deux jeux de données :
- Données des abonnés : formule, prix mensuel, ancienneté, distance domicile--salle, créneau habituel, nombre de visites, séances de coaching, réclamations et statut de résiliation.
- Données des salles : ville, surface, ancienneté de la salle, nombre de coachs et présence d'un parking.
Le fichier abonnés contenait initialement 840 lignes. Après identification et suppression de 40 doublons d'identifiant, l'analyse porte sur 800 abonnés uniques.
Préparation des données
Les principales opérations de préparation comprennent :
- le chargement et l'inspection des fichiers ;
- la recherche des valeurs manquantes et des doublons ;
- la suppression des doublons d'identifiant ;
- le traitement des valeurs manquantes ;
- la transformation des variables catégorielles lorsque cela est nécessaire ;
- la préparation des variables adaptées à chaque modèle.


5. Méthodes et questions étudiées
Questions 1 et 2 --- Analyse des résiliations
L'analyse compare les taux de résiliation selon la formule d'abonnement, le créneau habituel et la distance entre le domicile et la salle.

Principaux résultats présentés : 
- Formule Essentiel : environ 36 % de résiliation. 
- Formule Confort : environ 19 %. - Formule Premium : environ 6 %. 
- Distance de 0 à 3 km : environ 20 % de résiliation. 
- Distance de 3 à 6 km : environ 28 %. 
- Distance supérieure à 6 km : environ 29 à 30 %.

Ces résultats indiquent des associations entre certaines caractéristiques et la résiliation. Ils ne démontrent pas, à eux seuls,
une relation de cause à effet.

Questions 3 et 4 --- Prédiction de la fréquentation
Le nombre de visites mensuelles est estimé à l'aide de modèles de régression. Les données sont séparées en un ensemble d'entraînement (80 %) et un ensemble de test (20 %).

Deux modèles sont comparés : 
- Régression linéaire ; 
- Random Forest.

Résultats rapportés :

  Modèle                   MAE   RMSE     R²
  Régression linéaire     2,49   3,03   0,62
  Random Forest           2,68   3,41   0,52

La régression linéaire obtient les meilleurs résultats parmi les deux modèles testés. Son MAE signifie que l'erreur absolue moyenne est
d'environ 2,49 visites.

Les corrélations rapportées avec le nombre de visites sont : 
- Séances de coaching : 0,714 ; 
- Prix mensuel : 0,596 ; 
- Ancienneté : 0,575 ; 
- Distance : 0,038.

Une corrélation décrit une association statistique et ne prouve pas une
causalité.

Questions 5 et 6 --- Ciblage des appels de fidélisation
Le modèle de risque est utilisé pour classer les abonnés en fonction de leur risque estimé de résiliation, afin de prioriser les appels.

Résultats rapportés pour 400 abonnés en fin d'engagement :
- 80 appels : 35 résiliations réelles captées, une précision de 43,8 % et un lift de 1,84.
- 160 appels : 58 départs captés, soit 61,1 % des départs. Le lift indiqué pour cette stratégie est de 1,21.
Contacter davantage d'abonnés permet de détecter plus de départs, mais le rendement des appels supplémentaires est plus faible.

Questions 7 et 8 --- Segmentation et analyse commerciale
La méthode K-Means est utilisée pour regrouper les abonnés ayant des caractéristiques proches. Les variables étudiées comprennent notamment l'ancienneté, le prix, la distance, les visites, le coaching, les réclamations, la formule et le créneau habituel.

Le projet retient trois groupes pour faciliter la lecture commerciale. Toutefois, le score silhouette indique que deux groupes séparent mieux les données. Le choix de trois groupes doit donc être compris comme un choix d'interprétation métier.

Les résultats présentés indiquent que : - le groupe Premium génère le revenu total le plus élevé et présente le taux de résiliation le plus faible ; - le groupe Essentiel est le plus nombreux et présente le taux de résiliation le plus élevé.

Les coûts de fonctionnement et de fidélisation par segment ne sont pas disponibles. Il n'est donc pas possible de déterminer quel groupe coûte le plus ni de calculer précisément la rentabilité de chaque segment.

Question 9 --- Détection des anomalies
La méthode Isolation Forest est utilisée pour repérer les abonnés dont le profil se distingue du comportement général.

Le modèle utilise notamment l'ancienneté, le prix, la distance, lesvisites, les séances de coaching, les réclamations et la formule. Le
paramètre contamination est fixé à 0,05.

Résultats obtenus sur 800 abonnés : 
- 760 profils classés comme normaux (95 %) ;
- 40 profils classés comme atypiques (5 %).

Comparaison des moyennes :

  Indicateur              Profils atypiques   Profils normaux
  Ancienneté moyenne             57,30 mois        26,48 mois
Prix mensuel moyen                59,14 €           36,00 €
Distance moyenne               4 021,42 m        3 000,95 m
Visites par mois                    22,12             15,65
Séances de coaching                  3,25              0,66
Réclamations                         0,95              0,41

Impact sur les revenus mensuels théoriques : - Profils atypiques : 2
365,60 €, soit 7,96 % du total. - Profils normaux : 27 361,30 €, soit
92,04 % du total. - Total théorique : 29 726,90 €.

Le taux de résiliation rapporté est de 7,5 % chez les profils atypiques
et de 24,7 % chez les profils normaux.

Un profil atypique n'est pas nécessairement un mauvais client, une
fraude ou une perte financière. Le revenu calculé est théorique : il ne
déduit pas les coûts.

6. Répartition du travail
  Membre                              Responsabilités
  Amadou Dramane Sidibe               Préparation et analyse des données
questions 1 et 2

  Salif Marico                        Prédiction de la fréquentation
questions 3 et 4

  Youssouf Madani Traore              Prédiction des résiliations et ciblage des appels 
questions 5 et 6

  Balla Konaté                        Segmentation des abonnés 
questions 7 et 8

GONGAULT Shekina Franc Yoane          Détection des anomalies 
question 9


7. Recommandations
À partir des résultats, plusieurs pistes d'action sont proposées à FitZone :
1. Renforcer l'accueil et le suivi des abonnés Essentiel, dont le taux de résiliation est le plus élevé.
2. Préserver la qualité de service pour les abonnés Premium.
3. Encourager la fréquentation grâce au coaching, aux rappels et à des programmes de motivation.
4. Prioriser les appels vers les abonnés les plus à risque lorsque le budget est limité.
5. Contrôler les profils atypiques avant toute décision commerciale.
6. Suivre régulièrement les résultats des modèles et vérifier leur performance sur de nouvelles données.
8. Limites du projet
- Les résultats descriptifs montrent des associations et non des preuves de causalité.
- Certains taux lus sur les graphiques sont approximatifs.
- Le choix de trois segments répond à un besoin métier, même si le score silhouette favorise deux groupes.
- Les coûts par segment ne sont pas disponibles : la rentabilité réelle ne peut pas être calculée.
- Le revenu associé aux profils atypiques est théorique et ne tient pas compte des dépenses.
- La détection d'anomalies dépend des paramètres choisis et nécessite une vérification humaine.
9. Technologies et bibliothèques
Les scripts fournis pour le projet utilisent notamment :
- Python : langage de programmation ;
- Pandas et NumPy : manipulation et préparation des données ;
- Matplotlib et Seaborn : visualisation ;
- Scikit-learn : préparation des variables et modèles de Machine Learning.


10. Exécution du projet
Les commandes ci-dessous donnent un exemple d'installation des bibliothèques utilisées dans les scripts :
python -m pip install pandas numpy matplotlib seaborn scikit-learn
Pour exécuter un script, placez-vous dans le dossier du projet et lancez le fichier Python correspondant, par exemple :
python yoane.py
Adaptez le nom du script et les chemins des fichiers CSV à l'organisation réelle de votre dépôt. Les fichiers de données
nécessaires doivent être présents à l'emplacement attendu par chaque script.

11. Conclusion
Ce projet montre comment le Data Mining peut aider FitZone à mieux connaître ses abonnés, à analyser les résiliations, à estimer la fréquentation, à mieux cibler les actions de fidélisation, à construire des segments de clientèle et à repérer des comportements inhabituels.

Les résultats doivent être utilisés comme une aide à la décision et complétés par un suivi régulier des abonnés, des coûts et des performances des modèles.
Projet réalisé dans le cadre du cours de Data Mining --- Équipe FitZone.




















    