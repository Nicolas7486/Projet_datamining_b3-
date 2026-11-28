
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    recall_score,
    precision_score
)


def main():

    dossier_projet = Path(__file__).resolve().parents[1]
    fichier = dossier_projet / "data" / "processed" / "abonnes_propres.csv"

    abonnes = pd.read_csv(fichier)

    # Variables utilisées pour la prédiction
    X = abonnes[
        [
            "anciennete_mois",
            "trajets_par_mois",
            "distance_moy_km",
            "incidents_signales",
            "formule"
        ]
    ]

    # 1 : renouvellement, 0 : non-renouvellement
    y = abonnes["renouvele"]

    # Transformation de la formule en variable numérique
    X = pd.get_dummies(X, columns=["formule"], drop_first=True, dtype=int)

    print("Nombre d'abonnés :", len(abonnes))
    print("\nVariables utilisées :")
    print(X.columns.tolist())

    print("\nRépartition des renouvellements :")
    print(y.value_counts())

    # Séparation des données pour l'entraînement et le test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Entraînement du modèle
    modele = LogisticRegression(max_iter=1000)
    modele.fit(X_train, y_train)

    predictions = modele.predict(X_test)
    probabilites = modele.predict_proba(X_test)[:, 1]

    print("\nRésultats du modèle :")
    print("Précision globale :", round(accuracy_score(y_test, predictions), 3))
    print("AUC :", round(roc_auc_score(y_test, probabilites), 3))

    print("\nMatrice de confusion :")
    print(confusion_matrix(y_test, predictions))

    print("\nRapport de classification :")
    print(classification_report(y_test, predictions))

    # Comparaison de plusieurs seuils pour détecter les départs
    probabilites_depart = modele.predict_proba(X_test)[:, 0]
    vrais_departs = (y_test == 0).astype(int)

    print("\nComparaison des différents seuils :")

    for seuil in [0.30, 0.35, 0.40, 0.50, 0.60]:
        predictions_depart = (probabilites_depart >= seuil).astype(int)

        rappel = recall_score(vrais_departs, predictions_depart)
        precision = precision_score(
            vrais_departs, predictions_depart, zero_division=0
        )

        print(
            "Seuil :", seuil,
            "| Rappel :", round(rappel, 2),
            "| Précision :", round(precision, 2)
        )

    # Coefficients du modèle
    print("\nCoefficients des variables :")

    for variable, coefficient in zip(X.columns, modele.coef_[0]):
        print(variable, ":", round(coefficient, 3))


if __name__ == "__main__":
    main()
