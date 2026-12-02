
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


# Chargement des données
dossier_projet = Path(__file__).resolve().parents[1]
dossier_resultats = dossier_projet / "resultats"
dossier_resultats.mkdir(exist_ok=True)

fichier = dossier_projet / "data" / "processed" / "abonnes_propres.csv"

if fichier.exists():
    abonnes = pd.read_csv(fichier)
else:
    abonnes = pd.read_csv(dossier_projet / "data" / "raw" / "Citycycle_abonnes.csv")
    abonnes["renouvele"] = abonnes["a_renouvele"].map({"oui": 1, "non": 0})

abonnes["depart"] = 1 - abonnes["renouvele"]

print("Nombre d'abonnés :", len(abonnes))
print(abonnes["formule"].value_counts())


# Q6 Combien d'abonnés contacter et à quel coût ?


# Hypothèses utilisées pour la simulation
valeur_abonne = 120
taux_succes = 0.40

tous = abonnes.copy().reset_index(drop=True)
tous["mensuel"] = (tous["formule"] == "mensuel").astype(int)

variables = [
    "anciennete_mois",
    "trajets_par_mois",
    "distance_moy_km",
    "incidents_signales",
    "mensuel"
]

# Préparation des données
donnees = tous[variables].fillna(tous[variables].median())
X = StandardScaler().fit_transform(donnees)
y = tous["depart"].values


#Classement des abonnés

print("\nAUC selon le nombre de voisins :")

liste_k = [k for k in [5, 10, 15, 20, 30, 40, 60, 80] if k < len(tous)]

meilleur_auc = 0
meilleur_k = None

for k in liste_k:
    modele = KNeighborsClassifier(n_neighbors=k + 1)
    modele.fit(X, y)

    distances, voisins = modele.kneighbors(X)

    # On retire l'abonné lui-même
    risque = y[voisins[:, 1:]].mean(axis=1)

    auc = roc_auc_score(y, risque)
    print("k =", k, "AUC =", round(auc, 2))

    if auc > meilleur_auc:
        meilleur_auc = auc
        meilleur_k = k
        meilleur_risque = risque

if meilleur_k is None:
    print("Pas assez de données pour effectuer le KNN")
else:
    print("Meilleur k :", meilleur_k)
    print("Meilleure AUC :", round(meilleur_auc, 2))

    # 2 Nombre d'abonnés à contacter

    ordre = np.argsort(-meilleur_risque)
    partants_tries = y[ordre]

    cumul = np.cumsum(partants_tries)
    total_partants = y.sum()
    nb_contactes = np.arange(1, len(tous) + 1)

    if total_partants == 0:
        print("Aucun départ dans les données.")

    else:
        n_50 = np.argmax(cumul >= total_partants * 0.5) + 1

        print("\nNombre total d'abonnés :", len(tous))
        print("Nombre de départs :", total_partants)
        print("Pour repérer la moitié des départs, il faut contacter :", n_50)
        print("Cela représente", round(100 * n_50 / len(tous)), "% des abonnés.")

        # Graphique : abonnés contactés et départs repérés
        plt.figure(figsize=(7, 5))

        plt.plot(
            100 * nb_contactes / len(tous),
            100 * cumul / total_partants,
            label="Classement KNN"
        )

        plt.plot([0, 100], [0, 100], "--", color="grey", label="Au hasard")
        plt.axhline(50, color="red", linestyle="--")
        plt.axvline(100 * n_50 / len(tous), color="red", linestyle="--")

        plt.xlabel("% d'abonnés contactés")
        plt.ylabel("% des départs repérés")
        plt.title("Nombre d'abonnés à contacter")
        plt.legend()
        plt.tight_layout()
        plt.savefig(dossier_resultats / "q6_courbe_gain.png", dpi=150)
        plt.close()

        # 3 Rentabilité selon le coût d'un contact

        print("\nHypothèses :")
        print("Valeur d'un abonné retenu :", valeur_abonne, "€")
        print("Taux de succès :", taux_succes * 100, "%")

        couts = [2, 5, 10, 15, 20, 30]
        meilleurs = []
        tableau_rentabilite = []

        for cout in couts:
            gain = taux_succes * valeur_abonne * cumul - cout * nb_contactes

            meilleur_nombre = np.argmax(gain) + 1
            meilleurs.append(meilleur_nombre)
            meilleur_gain = gain.max()
            tableau_rentabilite.append({
                "cout_contact_eur": cout,
                "contacts_optimaux": meilleur_nombre,
                "gain_net_simule_eur": meilleur_gain,
                "valeur_abonne_hypothese_eur": valeur_abonne,
                "taux_succes_hypothese": taux_succes,
            })

            print(
                "Coût :", cout, "€ |",
                "Abonnés à contacter :", meilleur_nombre, "|",
                "Gain net :", round(meilleur_gain), "€"
            )

        dossier_tableaux = dossier_resultats / "questions"
        dossier_tableaux.mkdir(exist_ok=True)
        pd.DataFrame(tableau_rentabilite).to_csv(
            dossier_tableaux / "q6_simulation_rentabilite.csv", index=False
        )

        cout_max = (
            taux_succes * valeur_abonne * cumul[n_50 - 1] / n_50
        )

        print("\nCoût maximum par contact pour atteindre l'objectif :",
              round(cout_max, 2), "€")

        # Graphiques de rentabilité
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

        for cout in [5, 15, 30]:
            gain = taux_succes * valeur_abonne * cumul - cout * nb_contactes
            ax[0].plot(100 * nb_contactes / len(tous), gain,
                       label=str(cout) + " € par contact")

        ax[0].axhline(0, color="black", linewidth=0.8)
        ax[0].set_xlabel("% d'abonnés contactés")
        ax[0].set_ylabel("Gain net (€)")
        ax[0].set_title("Gain selon le coût du contact")
        ax[0].legend()

        ax[1].bar([str(c) + " €" for c in couts], meilleurs)
        ax[1].axhline(n_50, color="red", linestyle="--",
                      label="Objectif 50 %")

        ax[1].set_xlabel("Coût d'un contact")
        ax[1].set_ylabel("Nombre d'abonnés à contacter")
        ax[1].set_title("Nombre optimal selon le coût")
        ax[1].legend()

        plt.tight_layout()
        plt.savefig(dossier_resultats / "q6_rentabilite.png", dpi=150)
        plt.close()
# Pour RETENIR la moitié des partants
print("\nPour RETENIR la moitié des partants :")
for succes in [0.5, 0.6, 0.8, 1.0]:
    part_a_joindre = 0.5 / succes
    n_retenir = np.argmax(cumul >= part_a_joindre * total_partants) + 1
    print("succès", succes, "-> joindre", round(100 * part_a_joindre), "% des partants -> solliciter",
          n_retenir, "abonnés (", round(100 * n_retenir / len(tous)), "% )")
print("\nTerminé ! Graphiques enregistrés dans :", dossier_resultats)

