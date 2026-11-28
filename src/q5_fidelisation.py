
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, roc_auc_score


# Chargement des données
dossier_projet = Path(__file__).resolve().parents[1]
dossier_resultats = dossier_projet / "resultats"
dossier_resultats.mkdir(parents=True, exist_ok=True)

fichier = dossier_projet / "data" / "processed" / "abonnes_propres.csv"

if fichier.exists():
    abonnes = pd.read_csv(fichier)
else:
    fichier = dossier_projet / "data" / "raw" / "Citycycle_abonnes.csv"
    abonnes = pd.read_csv(fichier)
    abonnes["renouvele"] = abonnes["a_renouvele"].map({"oui": 1, "non": 0})

abonnes["depart"] = 1 - abonnes["renouvele"]


# Q5 analyse du non-renouvellement des abonnés annuels

annuels = abonnes[abonnes["formule"] == "annuel"].copy()
annuels = annuels.reset_index(drop=True)

print("Nombre d'abonnés annuels :", len(annuels))
print("Taux de non-renouvellement :", round(annuels["depart"].mean() * 100, 2), "%")


# 1. Analyse selon l'ancienneté
print("\nNON-RENOUVELLEMENT SELON L'ANCIENNETE")

annuels["tranche_anciennete"] = pd.cut(
    annuels["anciennete_mois"],
    bins=[0, 6, 12, 24, 36, 48, np.inf],
    include_lowest=True
)

par_anciennete = annuels.groupby(
    "tranche_anciennete", observed=False
)["depart"].agg(["count", "mean"])

print((par_anciennete * 100).round(2))

plt.figure(figsize=(8, 5))

plt.bar(
    par_anciennete.index.astype(str),
    par_anciennete["mean"] * 100
)

plt.axhline(
    annuels["depart"].mean() * 100,
    color="red",
    linestyle="--",
    label="Moyenne des départs"
)

plt.title("Non-renouvellement selon l'ancienneté")
plt.xlabel("Ancienneté (mois)")
plt.ylabel("Taux de départ (%)")
plt.xticks(rotation=25)
plt.legend()
plt.tight_layout()
plt.savefig(dossier_resultats / "q5_anciennete.png", dpi=150)
plt.close()


# 2. Analyse selon les trajets et les incidents
print("\nNON-RENOUVELLEMENT SELON LES TRAJETS")

annuels["quartile_trajets"] = pd.qcut(
    annuels["trajets_par_mois"],
    4,
    duplicates="drop"
)

par_usage = annuels.groupby(
    "quartile_trajets", observed=False
)["depart"].mean()

print((par_usage * 100).round(2))

print("\nNON-RENOUVELLEMENT SELON LES INCIDENTS")

annuels["incidents_groupe"] = annuels["incidents_signales"].clip(upper=2)

par_incidents = annuels.groupby("incidents_groupe")["depart"].agg(
    ["count", "mean"]
)

print(par_incidents.round(2))


fig, ax = plt.subplots(1, 2, figsize=(11, 5))

ax[0].bar(
    par_usage.index.astype(str),
    par_usage.values * 100
)
ax[0].set_title("Selon les trajets par mois")
ax[0].set_xlabel("Nombre de trajets")
ax[0].set_ylabel("Taux de départ (%)")
ax[0].tick_params(axis="x", rotation=25)

ax[1].bar(
    par_incidents.index.astype(str),
    par_incidents["mean"] * 100
)
ax[1].set_title("Selon les incidents signalés")
ax[1].set_xlabel("Nombre d'incidents")
ax[1].set_ylabel("Taux de départ (%)")

plt.tight_layout()
plt.savefig(dossier_resultats / "q5_signes_depart.png", dpi=150)
plt.close()


# 3. Regroupement des abonnés

variables = [
    "anciennete_mois",
    "trajets_par_mois",
    "distance_moy_km",
    "incidents_signales"
]

donnees = annuels[variables].replace([np.inf, -np.inf], np.nan)
donnees = donnees.fillna(donnees.median())

scaler = StandardScaler()
X = scaler.fit_transform(donnees)

print("\nComparaison du nombre de groupes :")

for k in range(2, 8):
    modele = KMeans(n_clusters=k, n_init=20, random_state=0)
    groupes = modele.fit_predict(X)

    score = silhouette_score(X, groupes)

    print(
        "k =", k,
        "| inertie =", round(modele.inertia_),
        "| silhouette =", round(score, 2)
    )

# On garde 4 groupes pour comparer les profils
modele = KMeans(n_clusters=4, n_init=20, random_state=0)
annuels["groupe"] = modele.fit_predict(X)

profils = annuels.groupby("groupe").agg(
    abonnes=("depart", "count"),
    non_renouvellement=("depart", "mean"),
    anciennete=("anciennete_mois", "mean"),
    trajets=("trajets_par_mois", "mean"),
    distance=("distance_moy_km", "mean"),
    incidents=("incidents_signales", "mean")
).round(2)

print("\nProfils des groupes :")
print(profils)

plt.figure(figsize=(8, 5))

plt.bar(
    profils.index.astype(str),
    profils["non_renouvellement"] * 100
)

plt.axhline(
    annuels["depart"].mean() * 100,
    color="red",
    linestyle="--",
    label="Moyenne des départs"
)

plt.title("Non-renouvellement selon les profils d'abonnés")
plt.xlabel("Groupe")
plt.ylabel("Taux de départ (%)")
plt.legend()
plt.tight_layout()
plt.savefig(dossier_resultats / "q5_groupes_kmeans.png", dpi=150)
plt.close()


# 4. Classement des abonnés

y = annuels["depart"].values

liste_k = [5, 10, 15, 20, 30, 40, 60, 80]
liste_auc = []

for k in liste_k:
    modele = KNeighborsClassifier(n_neighbors=k + 1)
    modele.fit(X, y)

    distances, voisins = modele.kneighbors(X)

    # On retire l'abonné lui-même des voisins
    risque = y[voisins[:, 1:]].mean(axis=1)

    auc = roc_auc_score(y, risque)
    liste_auc.append(auc)

    print("k =", k, "| AUC =", round(auc, 2))

meilleur_k = liste_k[np.argmax(liste_auc)]

print("\nMeilleur nombre de voisins :", meilleur_k)
print("Meilleure AUC :", round(max(liste_auc), 2))

plt.figure(figsize=(7, 5))

plt.plot(liste_k, liste_auc, marker="o")
plt.axhline(0.5, color="grey", linestyle="--", label="Hasard")

plt.xlabel("Nombre de voisins")
plt.ylabel("AUC")
plt.title("Choix du nombre de voisins avec KNN")
plt.legend()
plt.tight_layout()
plt.savefig(dossier_resultats / "q5_knn_choix_k.png", dpi=150)
plt.close()


# 5. Comparaison d'un groupe à risque avec les autres abonnés

risque = (
    (annuels["trajets_par_mois"] <= 4) |
    (annuels["incidents_signales"] >= 2)
)

taux_risque = annuels.loc[risque, "depart"].mean()
taux_autres = annuels.loc[~risque, "depart"].mean()

print("Nombre d'abonnés à risque :", risque.sum())
print("Taux de départ du groupe à risque :", round(taux_risque * 100, 2), "%")
print("Taux de départ des autres :", round(taux_autres * 100, 2), "%")

plt.figure(figsize=(7, 5))

plt.bar(
    ["Groupe à risque", "Autres abonnés"],
    [taux_risque * 100, taux_autres * 100]
)

plt.title("Comparaison des taux de non-renouvellement")
plt.ylabel("Taux de départ (%)")
plt.tight_layout()
plt.savefig(dossier_resultats / "q5_groupe_risque.png", dpi=150)
plt.close()


print("\nAnalyse Q5 terminée.")
print("Graphiques enregistrés dans :", dossier_resultats)
