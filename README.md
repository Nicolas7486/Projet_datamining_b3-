City Cycle – Projet Data Mining B3

1. Présentation du projet

Ce projet consiste à analyser les données du service de vélos en libre-service City Cycle dans le cadre du module Data Mining.

2. Objectifs

Explorer et comprendre les données.
Nettoyer et préparer les jeux de données.
Réaliser des analyses et appliquer des méthodes de Data Mining.
Interpréter les résultats obtenus.

3. Jeux de données

Le projet utilise trois fichiers :

Citycycle_stations.csv
Citycycle_trajets.csv
Citycycle_abonnes.csv

4. Organisation du dépôt

Projet_datamining_b3/

data/
raw/
processed/

notebooks/

src/

README.md

.gitignore

nettoyagedesdonnees.py

5. Méthodologie

Compréhension des données
Nettoyage des données
Analyse exploratoire
Application des méthodes de Data Mining
Évaluation et interprétation des résultats

6. Résultats

Question 1 : stations à problème et heures de pointe

On a d'abord nettoyé les trajets : doublons, distances nulles ou négatives, et durées de 1440 minutes ou plus (une journée entière, ce qui n'est pas réaliste). Il reste donc 692 trajets sur 760 

au niveau de stations, les gares sortent clairement du lot : 11,48 interventions par mois en moyenne, contre environ 4 dans les autres quartiers (résidentiel 3,85, bureaux 3,90, université 4,21). 14 stations ont donc au moins 10 interventions par mois, et ce sont toutes des gares. Les 20 % de stations les plus touchées (28 stations) concentrent 41 % des interventions.

Pour les heures de pointe, on observe deux pics : le premier c'est un le matin vers 8 h (61 départs) et un en fin d'après-midi avec le maximum à 16 h (73 départs). La nuit par contre , il y a très peu de départs (moins de 10 à 5 h, 22 h et 23 h). Ça ressemble à des trajets domicile-travail.

En conclusion, la maintenance devrait se concentrer sur les gares, et éviter les heures de pointe (7 h à 9 h et 15 h à 18 h) pour ne pas gêner les usagers.

### Question 3 : Combien de trajets partiront de chaque station demain à 8 h ?

Nous avons pris « demain » comme un jour cible à choisir. Pour illustrer la prévision, nous avons retenu un mardi et un samedi. Le fichier des trajets indique le jour de la semaine et l’heure de départ. Comme il ne précise ni les dates ni le nombre de semaines couvertes, nos estimations restent à l’échelle de l’échantillon.

#### Préparation des données et choix du modèle

Dans les données nettoyées, nous avons compté **61 départs à 8 h**, répartis sur **54 des 140 stations**. Nous avons vérifié que les identifiants des trajets étaient uniques et que chaque départ de 8 h correspondait à une station du réseau. Pour compter un départ, nous utilisons son jour, son heure et sa station de départ. Une distance ou une durée manquante ne change donc pas le comptage.

Avec aussi peu de départs, une estimation par station et par jour s’appuierait souvent sur zéro ou un seul trajet. Nous avons donc commencé par estimer le total du réseau avec une **régression linéaire**, puis nous avons réparti ce total entre les stations.

La régression prend une seule variable, `weekend`, qui vaut 0 du lundi au vendredi et 1 le samedi et le dimanche. L’ajustement donne `départs estimés = 10 − 4,5 × weekend`. Avec cette seule variable binaire, la régression revient à calculer la moyenne de chaque groupe. Elle donne **10 départs en semaine** et **5,5 le week-end**, soit un volume estimé 45 % plus bas le week-end dans l’échantillon. Un kNN sur sept totaux et une seule variable binaire dépendrait du choix de `k`, avec plusieurs jours à la même distance. K-means et DBSCAN auraient servi à trouver des groupes. Ici, nous cherchions à estimer un nombre de départs.

Pour passer du réseau aux stations, nous multiplions le total estimé par la part de chaque station dans les 61 départs observés à 8 h. Par exemple, ST212 compte deux départs sur 61. Nous lui attribuons donc `10 × 2 / 61`, soit **0,33 départ** le mardi, et `5,5 × 2 / 61`, soit **0,18 départ** le samedi. Nous gardons les valeurs fractionnaires pour conserver le total du réseau. Comme les parts sont calculées tous jours confondus, le modèle conserve le même classement le mardi et le samedi.

#### Résultats du mardi et du samedi

| Jour cible | Départs observés à 8 h | Total estimé à 8 h | Résultats par station |
| --- | ---: | ---: | --- |
| Mardi | 11 | 10 | [CSV du mardi](resultats_q3_mardi.csv) |
| Samedi | 4 | 5,5 | [CSV du samedi](resultats_q3_samedi.csv) |

La somme des 140 lignes de chaque CSV retrouve bien le total estimé. Le modèle sous-estime le mardi d’un départ et surestime le samedi de 1,5 départ. Le mardi et le samedi entrent tous deux dans le calcul des moyennes de leur groupe. Ces écarts montrent l’effet du regroupement sur ces deux exemples.

Sept stations, dont ST212, ST236 et ST239, arrivent en tête à égalité avec deux départs observés chacune à 8 h, tous jours confondus. Les 47 stations avec un seul départ observé obtiennent environ 0,16 départ le mardi et 0,09 le samedi. Les 86 autres ont une estimation nulle parce qu’aucun départ à 8 h n’y figure dans l’échantillon. Nous utiliserions donc le classement pour choisir les sept premières stations à contrôler avant 8 h. Pour fixer un nombre de vélos ou de camionnettes, il faudrait aussi tenir compte du stock de vélos disponible dans chaque station et des arrivées.

#### Vérification du modèle

Pour avoir une idée de l’erreur sur le réseau, nous avons retiré chaque catégorie de jour à tour de rôle, recalculé le modèle sur les six autres et comparé sa prévision au total laissé de côté. Nous avons fait le même calcul avec une moyenne globale comme référence. L’erreur absolue moyenne est de **2,64 départs** pour la régression et de **2,95** pour la moyenne globale. Le gain est faible sur sept catégories. Cette vérification porte sur le total réseau. La Q4 permettra de regarder de plus près les erreurs sur les catégories particulières observables dans les fichiers, comme le samedi et le dimanche.

Pour reproduire les deux CSV depuis la racine du dépôt, avec Python et pandas, utiliser PowerShell.

```powershell
python src/q3_prevision_departs.py mar | Set-Content -Encoding utf8 resultats_q3_mardi.csv
python src/q3_prevision_departs.py sam | Set-Content -Encoding utf8 resultats_q3_samedi.csv
```

L’option `--evaluation` affiche aussi les erreurs sur le total réseau.

### Question 4 : La prévision tient-elle les jours particuliers ?

On a pris le samedi et le dimanche comme cas particuliers, car la colonne `jour` permet de les repérer dans le fichier. Chaque total regroupe les trajets de la catégorie correspondante dans l’échantillon. Sans date, on ne peut pas isoler les jours fériés ou les événements. Pour tester la prévision les matins de pluie, il nous faudrait la météo par créneau, y compris quand aucun vélo ne part. Le fichier donne seulement la météo des trajets effectués.

#### Comment nous avons testé la prévision

Pour tester le samedi, on a mis de côté tous les trajets marqués `sam`. On a recalculé la régression et la part de chaque station à partir des six catégories restantes, puis comparé la prévision aux départs observés à 8 h le samedi. On a répété l’opération pour chaque catégorie. Recalculer aussi les parts par station évite d’utiliser les trajets qu’on essaie de prévoir. Pour voir ce que la distinction semaine/week-end apporte, on a comparé la régression à une prévision simple qui prend la moyenne des six totaux disponibles à chaque essai.

#### Résultats à 8 h

Le [CSV des résultats de la Q4](resultats_q4.csv) contient les sept essais, avec les erreurs sur le réseau et l’erreur moyenne par station.

![Départs observés et prévus à 8 h pour chaque jour, avec le week-end mis en évidence.](departs_q4_observes_prevus.png)

| Jour retiré | Départs observés | Départs estimés | Erreur absolue du modèle | Erreur absolue de la moyenne globale | Stations actives estimées à zéro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lundi | 7 | 10,75 | 3,75 | 2,00 | 7 sur 7 |
| Mardi | 11 | 9,75 | 1,25 | 2,67 | 9 sur 10 |
| Mercredi | 11 | 9,75 | 1,25 | 2,67 | 8 sur 11 |
| Jeudi | 8 | 10,50 | 2,50 | 0,83 | 6 sur 8 |
| Vendredi | 13 | 9,25 | 3,75 | 5,00 | 10 sur 13 |
| Samedi | 4 | 7,00 | 3,00 | 5,50 | 3 sur 4 |
| Dimanche | 7 | 4,00 | 3,00 | 2,00 | 5 sur 7 |

Le samedi, le modèle prévoit 7 départs pour 4 observés, soit **75 % de plus**. Le dimanche, il prévoit 4 départs pour 7 observés, soit **43 % de moins**. À chaque essai, il ne reste qu’une catégorie de week-end pour calculer la prévision. Le modèle reprend donc le total de l’autre catégorie. L’erreur moyenne est de **3 départs le week-end** et de **2,5 du lundi au vendredi**. Sur les sept essais, la régression améliore légèrement la moyenne globale (2,64 départs d’erreur contre 2,95), mais elle perd son avantage le dimanche.

Par station, le résultat est plus fragile. On prévoit zéro départ pour **3 des 4 stations actives le samedi** et **5 des 7 le dimanche**. Elles n’avaient aucun départ à 8 h dans les catégories qui ont servi à calculer leurs parts. Sur les sept essais, on retrouve ce problème dans **48 des 60 couples station–jour** où l’on observe au moins un départ. L’erreur moyenne par station est d’environ 0,12 départ. Même une prévision à zéro partout aurait une erreur d’environ 0,06 sur ce critère, car la plupart des stations n’ont aucun départ observé un jour donné à 8 h. C’est pour cela qu’on regarde aussi combien de stations actives le modèle passe à côté.

#### Conclusion

Sur les deux cas de week-end qu’on a pu tester, la prévision est trop fragile pour organiser le rééquilibrage. Le modèle surestime le samedi de 3 départs et sous-estime le dimanche de 3. Surtout, il prévoit zéro départ dans 8 des 11 cas où une station a eu au moins un départ le samedi ou le dimanche. On garderait donc la prévision comme ordre de grandeur pour le réseau et on vérifierait le stock de vélos avant 8 h pour décider où envoyer les camionnettes.

Ce constat porte sur le samedi et le dimanche. Sans dates ni indication sur les événements, on ne peut pas évaluer la prévision pour les jours fériés, les vacances scolaires ou les jours de grand événement.

Pour exporter les sept essais depuis la racine du dépôt, avec Python et pandas, utiliser PowerShell.

```powershell
python src/q4_evaluation_prevision.py | Set-Content -Encoding utf8 resultats_q4.csv
```

Pour régénérer le graphique à partir du CSV, lancer le script Python avec pandas et Matplotlib installés dans l'envrionnement.

```powershell
python src/q4_graphique.py
```

### Question 5 : Quels facteurs peuvent expliquer le non-renouvellement des abonnements ?

#### Préparation et analyse des données

Pour cette analyse, on a utilisé le fichier `abonnes_propres.csv`, qui contient 500 abonnés. La variable étudiée est `renouvele` : 1 signifie que l'abonné a renouvelé son abonnement et 0 qu'il ne l'a pas renouvelé.

Sur les 500 abonnés, 385 ont renouvelé leur abonnement, soit 77 %, contre 115 non-renouvellements, soit 23 %.

On a étudié le non-renouvellement selon plusieurs critères : l'ancienneté, le nombre de trajets par mois, les incidents signalés, la formule d'abonnement et la distance moyenne parcourue.

Les résultats montrent notamment que le taux de départ est plus élevé chez les abonnés qui utilisent peu le service (32,35 % pour les moins actifs) et chez ceux ayant signalé deux incidents (51,22 %). Les abonnés mensuels présentent également un taux de départ supérieur aux abonnés annuels (26,43 % contre 21,67 %).

#### Modèle de prédiction

On a utilisé une régression logistique pour estimer la probabilité de renouvellement. Les données ont été séparées en deux parties : 80 % pour l'entraînement et 20 % pour le test.

Le modèle obtient une accuracy de 0,80 et une AUC de 0,683. Cependant, avec le seuil par défaut de 0,50, il détecte seulement 3 des 23 abonnés qui n'ont pas renouvelé.

On a donc testé plusieurs seuils pour améliorer la détection des départs. Avec un seuil de 0,40, le rappel atteint 26 % et la précision 60 %. Ce résultat améliore la détection, mais le modèle manque encore beaucoup de départs.

#### Conclusion

L'analyse montre que la faible utilisation du service et les incidents signalés sont associés à un risque de non-renouvellement plus élevé. La formule mensuelle présente également un taux de départ supérieur à la formule annuelle.

La régression logistique permet d'obtenir une première estimation du risque de départ, mais ses performances restent limitées. Elle ne permet pas encore d'identifier efficacement tous les abonnés susceptibles de ne pas renouveler.

Ces résultats peuvent servir de base à une réflexion sur les actions de fidélisation, notamment auprès des abonnés peu actifs ou ayant rencontré des incidents.

### Question 6 : Combien d'abonnés faudrait-il solliciter pour en retenir la moitié, et à partir de quel coût cela ne vaut-il plus le coup ?

#### Simulation de la campagne de fidélisation

À partir des 500 abonnés étudiés, dont 115 n'ont pas renouvelé leur abonnement, on a utilisé une régression logistique avec une validation croisée en 5 parties pour estimer les probabilités de départ.

Les abonnés ont ensuite été classés selon leur risque de non-renouvellement. D'après cette estimation, il faudrait contacter 176 abonnés pour repérer 50 % des départs observés.

#### Simulation de la rentabilité

Pour évaluer la rentabilité de la campagne, on a retenu deux hypothèses :
- Valeur d'un abonné conservé : 120 €.
- Taux de réussite de la campagne : 40 %.

On a testé plusieurs coûts de contact :

| Coût par contact | Nombre optimal de contacts | Gain net simulé |
|---:|---:|---:|
| 2 € | 467 | 4 538 € |
| 5 € | 467 | 3 137 € |
| 10 € | 257 | 1 366 € |
| 15 € | 81 | 561 € |
| 20 € | 22 | 232 € |
| 30 € | 8 | 48 € |

#### Conclusion

La simulation montre que le nombre de contacts nécessaire pour repérer la moitié des départs est estimé à 176.

Dans les scénarios testés, la campagne reste rentable même avec un coût de contact de 30 €, mais le gain net diminue fortement lorsque ce coût augmente.

Ces résultats restent théoriques, car la valeur d'un abonné et le taux de réussite de la campagne sont des hypothèses et non des données réellement observées.
