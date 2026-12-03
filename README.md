# CityCycle : Projet de datamining B3

On étudie l’usage d’un réseau de vélos en libre-service, les déséquilibres entre stations et le renouvellement des abonnements. Les neuf analyses servent à orienter le rééquilibrage, la fidélisation et l’implantation de stations.

## Sommaire

- [Données et exécution](#données-et-exécution)
- [Q1 : Stations et heures de pointe](#question-1--stations-et-heures-de-pointe)
- [Q2 : Facteurs de fréquentation](#question-2--facteurs-de-fréquentation)
- [Q3 : Prévision des départs à 8 h](#question-3--prévision-des-départs-à-8-h)
- [Q4 : Fiabilité de la prévision le week-end](#question-4--fiabilité-de-la-prévision-le-week-end)
- [Q5 : Non-renouvellement des abonnements](#question-5--non-renouvellement-des-abonnements)
- [Q6 : Campagne de fidélisation](#question-6--campagne-de-fidélisation)
- [Q7 : Typologie des stations](#question-7--typologie-des-stations)
- [Q8 : Rééquilibrage par type de station](#question-8--rééquilibrage-par-type-de-station)
- [Q9 : Implantation de stations](#question-9--implantation-de-stations)
- [Synthèse pour la collectivité](#synthèse-pour-la-collectivité)

## Données et exécution

| Dossier | Contenu |
| --- | --- |
| `data/raw/` | Fichiers d’origine à déposer localement pour refaire le nettoyage |
| [`data/processed/`](data/processed/) | Données nettoyées des stations, des trajets et des abonnés |
| [`src/`](src/) | Scripts de nettoyage et d’analyse |
| [`resultats/`](resultats/) | Graphiques, cartes et tableaux CSV |

On peut relancer les analyses à partir des données nettoyées du dépôt. Depuis la racine, installer les dépendances Python et lancer les commandes indiquées sous chaque question.

```powershell
python -m pip install pandas numpy matplotlib scikit-learn
```

Pour refaire le nettoyage, placer `Citycycle_stations.csv`, `Citycycle_trajets.csv` et `Citycycle_abonnes.csv` dans `data/raw/`, puis lancer `python src/nettoyagedesdonnees.py`. Chaque analyse précise les filtres supplémentaires qu’elle utilise.

## Question 1 : Stations et heures de pointe

On a repéré les stations les plus sollicitées par le rééquilibrage à partir de leur nombre d’interventions mensuelles. Pour repérer les heures de pointe sur le réseau, on a compté les départs par heure sur **692 trajets** après retrait des doublons et des trajets sans distance positive ou sans durée exploitable.

On a choisi des statistiques descriptives parce qu’on cherche à classer les stations et les créneaux d’après des valeurs observées. Trier les interventions et compter les départs suffit pour repérer les priorités. Un K-means servirait à construire des profils et une régression servirait à estimer une valeur, deux objectifs traités dans les questions suivantes.

| Type de quartier | Interventions moyennes par mois et par station |
| --- | ---: |
| Gares | 11,48 |
| Universités | 4,21 |
| Bureaux | 3,90 |
| Résidentiel | 3,85 |

Les 14 stations qui comptent au moins 10 interventions par mois sont toutes situées près de gares. Les 28 stations les plus sollicitées, soit 20 % du réseau, concentrent 41 % des interventions. Sur l’ensemble du réseau, on observe deux pics de départs, **61 à 8 h** et **73 à 16 h**.

On surveillerait en priorité les stations de gare et on programmerait les interventions qui peuvent attendre en dehors des pics. Les interventions mensuelles et les départs horaires donnent deux indications utiles pour organiser les contrôles. Pour repérer les ruptures par station et par heure, il faudrait aussi connaître le stock de vélos sur ces créneaux.

[Graphique des départs par heure](resultats/departs_par_heure.png)

```powershell
python src/q1_stations_heures.py
```

## Question 2 : Facteurs de fréquentation

### Ce qu’on a mesuré

On a mesuré l’usage par le **nombre de départs**, toutes heures confondues. Dans les fichiers nettoyés, on a compté **700 départs** et construit une ligne pour chaque combinaison des **140 stations** et des **7 jours de la semaine**, soit 980 lignes. On a gardé les combinaisons sans départ observé avec une valeur de zéro. Une durée ou une distance manquante ne nous empêche pas de compter un départ si son jour et sa station sont renseignés. Les trajets n’étant pas datés, les chiffres correspondent aux volumes cumulés dans l’échantillon pour chaque catégorie de jour.

### Ce qu’on observe dans les données

| Jour | Lun. | Mar. | Mer. | Jeu. | Ven. | Sam. | Dim. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Départs | 119 | 117 | 118 | 99 | 106 | 69 | 72 |

Les trois premiers jours de la semaine dépassent chacun 115 départs, tandis que le samedi et le dimanche restent autour de 70. Pour comparer les quartiers, on a divisé leur total par leur nombre de stations. Sur l’ensemble des jours, on observe **5,39 départs par station** dans les quartiers de bureaux et **5,34** dans les quartiers universitaires, contre **4,56** dans les quartiers résidentiels et **4,38** dans les gares. Cela donne une première idée des écarts sans avantager les quartiers qui ont le plus de stations.

### Quel facteur aide le plus à prévoir les départs ?

On a choisi la **régression linéaire** pour comparer trois modèles sur la même cible, le nombre de départs par couple station–jour. Le premier utilise le jour, le deuxième le type de quartier et le troisième les deux. On compare leurs erreurs à celles d’une prévision simple qui utilise la moyenne des départs des stations d’entraînement. On a gardé les sept lignes d’une station dans le même groupe de validation. Cela permet de tester les modèles sur des stations qui n’ont pas servi à l’ajustement.

Avec les mêmes groupes de validation, cette approche permet de mesurer ce que chaque facteur apporte quand on l’ajoute au modèle. Un kNN de régression serait possible, mais il faudrait choisir un nombre de voisins et une distance entre des jours et des quartiers qui sont des catégories. K-means répondrait à une question de regroupement. La régression linéaire donne ici une comparaison simple des facteurs. Elle sert de modèle de référence pour une cible de comptage.

| Modèle | Erreur absolue moyenne | RMSE |
| --- | ---: | ---: |
| Moyenne de référence | 0,7259 | 0,8706 |
| Jour seul | 0,7058 | **0,8636** |
| Type de quartier seul | 0,7218 | 0,8709 |
| Jour et type de quartier | **0,7017** | 0,8639 |

Le **jour de la semaine** apporte plus d’information que le type de quartier dans les modèles testés. Ajouter le quartier au jour réduit légèrement l’erreur absolue moyenne, mais la RMSE change à peine. Le gain sur la moyenne de référence reste faible. On utiliserait donc surtout le jour pour établir un premier profil de fréquentation, avec le quartier comme indication complémentaire.

### Ce qu’on peut dire sur la météo

Sur les 700 départs, **165 ont eu lieu sous la pluie**, soit environ **24 %**. La météo est renseignée pour les trajets effectués. On ne sait pas combien de créneaux étaient pluvieux, notamment ceux sans départ. Ce chiffre décrit donc les départs observés. Il ne permet pas de mesurer l’effet de la pluie sur l’usage ou de classer la météo avec le jour et le quartier. L’[analyse de la durée des trajets](src/q2_meteo_jour_lieu.py) apporte un complément sur les trajets déjà effectués.

Pour reproduire les tableaux depuis la racine du dépôt il faut lancer la commande suivante.

```powershell
python src/q2_frequentation.py
```

## Question 3 : Prévision des départs à 8 h

Nous avons pris « demain » comme un jour cible à choisir. Pour illustrer la prévision, nous avons retenu un mardi et un samedi. Le fichier des trajets indique le jour de la semaine et l’heure de départ. Comme il ne précise ni les dates ni le nombre de semaines couvertes, nos estimations restent à l’échelle de l’échantillon.

### Préparation des données et choix du modèle

Dans les données nettoyées, nous avons compté **61 départs à 8 h**, répartis sur **54 des 140 stations**. Nous avons vérifié que les identifiants des trajets étaient uniques et que chaque départ de 8 h correspondait à une station du réseau. Pour compter un départ, nous utilisons son jour, son heure et sa station de départ. Une distance ou une durée manquante ne change donc pas le comptage.

Avec aussi peu de départs, une estimation par station et par jour s’appuierait souvent sur zéro ou un seul trajet. Nous avons donc commencé par estimer le total du réseau avec une **régression linéaire**, puis nous avons réparti ce total entre les stations.

La régression prend une seule variable, `weekend`, qui vaut 0 du lundi au vendredi et 1 le samedi et le dimanche. L’ajustement donne `départs estimés = 10 − 4,5 × weekend`. Avec cette seule variable binaire, la régression revient à calculer la moyenne de chaque groupe. Elle donne **10 départs en semaine** et **5,5 le week-end**, soit un volume estimé 45 % plus bas le week-end dans l’échantillon. Un kNN sur sept totaux et une seule variable binaire dépendrait du choix de `k`, avec plusieurs jours à la même distance. K-means et DBSCAN auraient servi à trouver des groupes. Ici, nous cherchions à estimer un nombre de départs.

Pour passer du réseau aux stations, nous multiplions le total estimé par la part de chaque station dans les 61 départs observés à 8 h. Par exemple, ST212 compte deux départs sur 61. Nous lui attribuons donc `10 × 2 / 61`, soit **0,33 départ** le mardi, et `5,5 × 2 / 61`, soit **0,18 départ** le samedi. Nous gardons les valeurs fractionnaires pour conserver le total du réseau. Comme les parts sont calculées tous jours confondus, le modèle conserve le même classement le mardi et le samedi.

### Résultats du mardi et du samedi

| Jour cible | Départs observés à 8 h | Total estimé à 8 h | Résultats par station |
| --- | ---: | ---: | --- |
| Mardi | 11 | 10 | [CSV du mardi](resultats/resultats_q3_mardi.csv) |
| Samedi | 4 | 5,5 | [CSV du samedi](resultats/resultats_q3_samedi.csv) |

La somme des 140 lignes de chaque CSV retrouve bien le total estimé. Le modèle sous-estime le mardi d’un départ et surestime le samedi de 1,5 départ. Le mardi et le samedi entrent tous deux dans le calcul des moyennes de leur groupe. Ces écarts montrent l’effet du regroupement sur ces deux exemples.

Sept stations, dont ST212, ST236 et ST239, arrivent en tête à égalité avec deux départs observés chacune à 8 h, tous jours confondus. Les 47 stations avec un seul départ observé obtiennent environ 0,16 départ le mardi et 0,09 le samedi. Les 86 autres ont une estimation nulle parce qu’aucun départ à 8 h n’y figure dans l’échantillon. Nous utiliserions donc le classement pour choisir les sept premières stations à contrôler avant 8 h. Pour fixer un nombre de vélos ou de camionnettes, il faudrait aussi tenir compte du stock de vélos disponible dans chaque station et des arrivées.

### Vérification du modèle

Pour avoir une idée de l’erreur sur le réseau, nous avons retiré chaque catégorie de jour à tour de rôle, recalculé le modèle sur les six autres et comparé sa prévision au total laissé de côté. Nous avons fait le même calcul avec une moyenne globale comme référence. L’erreur absolue moyenne est de **2,64 départs** pour la régression et de **2,95** pour la moyenne globale. Le gain est faible sur sept catégories. Cette vérification porte sur le total réseau. La Q4 permettra de regarder de plus près les erreurs sur les catégories particulières observables dans les fichiers, comme le samedi et le dimanche.

Pour reproduire les deux CSV depuis la racine du dépôt, avec Python et pandas, utiliser PowerShell.

```powershell
python src/q3_prevision_departs.py mar | Set-Content -Encoding utf8 resultats/resultats_q3_mardi.csv
python src/q3_prevision_departs.py sam | Set-Content -Encoding utf8 resultats/resultats_q3_samedi.csv
```

L’option `--evaluation` affiche aussi les erreurs sur le total réseau.

## Question 4 : Fiabilité de la prévision le week-end

On a pris le samedi et le dimanche comme cas particuliers, car la colonne `jour` permet de les repérer dans le fichier. Chaque total regroupe les trajets de la catégorie correspondante dans l’échantillon. Sans date, on ne peut pas isoler les jours fériés ou les événements. Pour tester la prévision les matins de pluie, il nous faudrait la météo par créneau, y compris quand aucun vélo ne part. Le fichier donne seulement la météo des trajets effectués.

### Comment nous avons testé la prévision

Pour tester le samedi, on a mis de côté tous les trajets marqués `sam`. On a recalculé la régression et la part de chaque station à partir des six catégories restantes, puis comparé la prévision aux départs observés à 8 h le samedi. On a répété l’opération pour chaque catégorie. Recalculer aussi les parts par station évite d’utiliser les trajets qu’on essaie de prévoir. Pour voir ce que la distinction semaine/week-end apporte, on a comparé la régression à une prévision simple qui prend la moyenne des six totaux disponibles à chaque essai.

On a gardé le modèle de la Q3 puisque la question porte sur sa fiabilité. Un découpage aléatoire des trajets aurait pu laisser des trajets du samedi dans l’entraînement et dans le test. En retirant toute la catégorie, on peut mesurer l’erreur propre au samedi, puis faire le même test pour le dimanche.

### Résultats à 8 h

Le [CSV des résultats de la Q4](resultats/resultats_q4.csv) contient les sept essais, avec les erreurs sur le réseau et l’erreur moyenne par station.

![Départs observés et prévus à 8 h pour chaque jour, avec le week-end mis en évidence.](resultats/departs_q4_observes_prevus.png)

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

### Conclusion

Sur les deux cas de week-end qu’on a pu tester, la prévision est trop fragile pour organiser le rééquilibrage. Le modèle surestime le samedi de 3 départs et sous-estime le dimanche de 3. Surtout, il prévoit zéro départ dans 8 des 11 cas où une station a eu au moins un départ le samedi ou le dimanche. On garderait donc la prévision comme ordre de grandeur pour le réseau et on vérifierait le stock de vélos avant 8 h pour décider où envoyer les camionnettes.

Ce constat porte sur le samedi et le dimanche. Sans dates ni indication sur les événements, on ne peut pas évaluer la prévision pour les jours fériés, les vacances scolaires ou les jours de grand événement.

Pour exporter les sept essais depuis la racine du dépôt, avec Python et pandas, utiliser PowerShell.

```powershell
python src/q4_evaluation_prevision.py | Set-Content -Encoding utf8 resultats/resultats_q4.csv
```

Pour régénérer le graphique à partir du CSV, lancer le script Python avec pandas et Matplotlib installés dans l'envrionnement.

```powershell
python src/q4_graphique.py
```

## Question 5 : Non-renouvellement des abonnements

### Données et méthodes

Nous avons travaillé sur les **360 abonnés annuels** du fichier `abonnes_propres.csv`. Parmi eux, **78 n'ont pas renouvelé**, soit un taux de non-renouvellement de **21,7 %**. Cela correspond bien à environ un abonné sur cinq.

Les 140 abonnés mensuels ont été exclus de cette analyse.

Pour répondre à la question, nous avons utilisé trois méthodes :
- Les statistiques descriptives pour étudier le non-renouvellement selon l'ancienneté, l'utilisation du service et les incidents.
- Le K-means pour regrouper les abonnés selon leurs caractéristiques.
- Le KNN pour étudier si le comportement des abonnés permet d'estimer leur risque de départ.

### Au bout de combien de temps ?

Nous avons comparé le taux de non-renouvellement selon l'ancienneté des abonnés.

| Ancienneté | Nombre d'abonnés | Non-renouvellement |
|---|---:|---:|
| 0 à 6 mois | 29 | 24 % |
| 6 à 12 mois | 71 | 27 % |
| 12 à 24 mois | 136 | 24 % |
| 24 à 36 mois | 68 | 21 % |
| 36 à 48 mois | 39 | 5 % |
| Plus de 48 mois | 17 | 24 % |

![Non-renouvellement selon l'ancienneté](resultats/q5_anciennete.png)

Les résultats ne montrent pas de période précise où les abonnés décident de partir. Le taux reste globalement proche de 21 à 27 %.

La tranche de 36 à 48 mois présente un taux plus faible (5 %), mais elle ne contient que 39 abonnés. Ce résultat doit donc être interprété avec prudence.

**L'ancienneté seule ne permet pas de repérer clairement les abonnés qui risquent de partir.**

### À quels signes peut-on repérer les départs ?

Deux indicateurs ressortent de notre analyse.

**Le nombre de trajets par mois**

| Trajets par mois | Non-renouvellement |
|---|---:|
| 4 ou moins | 29 % |
| 5 à 8 | 23 % |
| 9 à 13 | 18 % |
| Plus de 13 | 14 % |

![Signes de non-renouvellement](resultats/q5_signes_depart.png)

On remarque que les abonnés qui utilisent peu le service renouvellent moins souvent. Le taux de non-renouvellement diminue lorsque le nombre de trajets augmente.

**Le nombre d'incidents signalés**

| Incidents | Non-renouvellement |
|---|---:|
| Aucun | 18 % |
| 1 incident | 22 % |
| 2 incidents ou plus | 48 % |

Les abonnés ayant signalé au moins deux incidents présentent un taux de non-renouvellement beaucoup plus élevé (48 %). Cependant, ce groupe ne contient que 27 personnes.

La distance moyenne parcourue ne semble pas être un indicateur important : elle reste proche de 2,7 km dans les différents groupes.

### Regroupement des abonnés avec K-means

On a choisi K-means pour chercher des profils à partir de l’ancienneté, de l’usage et des incidents, sans utiliser le renouvellement pour former les groupes. Les variables sont standardisées pour que leurs unités ne déterminent pas les distances. On regarde ensuite le taux de non-renouvellement dans chaque groupe. Le kNN utilise le renouvellement observé pour estimer un risque individuel, ce qui répond à la deuxième partie de l’analyse.

Nous avons testé plusieurs nombres de groupes, de 2 à 7. La silhouette reste autour de 0,24, ce qui indique que les groupes sont peu séparés.

Nous avons choisi **4 groupes**, car ce découpage permet de comparer plus facilement les profils.

| Groupe | Abonnés | Non-renouvellement | Ancienneté moyenne | Trajets/mois | Incidents moyens |
|---|---:|---:|---:|---:|---:|
| 1 | 95 | **34 %** | 16 mois | 6,9 | 1,27 |
| 2 | 139 | 23 % | 16 mois | 6,8 | 0 |
| 0 | 65 | 12 % | 44 mois | 7,8 | 0,38 |
| 3 | 61 | **10 %** | 20 mois | 20,4 | 0,30 |

![Profils d'abonnés avec K-means](resultats/q5_groupes_kmeans.png)

Le groupe 1 présente le taux de non-renouvellement le plus élevé (34 %). Il regroupe des abonnés relativement récents qui signalent davantage d'incidents.

À l'inverse, le groupe 3, qui utilise beaucoup le service, présente le taux de départ le plus faible (10 %).

Ces profils confirment l'intérêt d'étudier l'utilisation du service et les incidents.

### Peut-on prédire les départs avec KNN ?

Nous avons utilisé le KNN pour estimer le risque de départ de chaque abonné à partir de son ancienneté, de ses trajets, de la distance moyenne et des incidents.

Le score kNN est la proportion d’abonnés qui n’ont pas renouvelé parmi les voisins les plus proches. On l’a retenu pour voir si des abonnés aux comportements proches ont aussi des résultats de renouvellement proches. Une régression logistique serait une autre méthode adaptée à cette cible binaire. L’AUC ci-dessous évalue le classement kNN sur notre échantillon et ne permet pas de départager ces deux méthodes.

Nous avons testé plusieurs valeurs de k et comparé les résultats avec l'AUC (0,5 correspond au hasard et 1 à une prédiction parfaite).

![Choix du nombre de voisins avec KNN](resultats/q5_knn_choix_k.png)

Le meilleur résultat est obtenu avec **k = 30**, avec une AUC de **0,64**.

Le résultat est meilleur que le hasard, mais la prédiction reste limitée. De plus, cette évaluation est réalisée sur les mêmes données que celles utilisées pour construire le classement. Elle donne donc une indication exploratoire et ne garantit pas les performances sur de nouveaux abonnés.

### Identification d'un groupe à risque

On a classé un abonné dans le groupe à risque s’il effectuait **au plus 4 trajets par mois** ou s’il avait signalé **au moins 2 incidents**. Un seul des deux critères suffit.

Cette règle permet d'identifier **114 abonnés**, soit 32 % des abonnés annuels.

- Dans ce groupe, le taux de non-renouvellement est de **31,58 %**.
- Chez les autres abonnés, il est de **17,07 %**.

![Comparaison du groupe à risque et des autres abonnés](resultats/q5_groupe_risque.png)

Le groupe identifié présente donc un risque de départ plus élevé que les autres.

### Conclusion

L'ancienneté ne permet pas de déterminer précisément quand un abonné risque de partir. En revanche, deux signes ressortent : **une faible utilisation du service et la répétition des incidents**.

Avec cette règle, on identifie un groupe de 114 abonnés dont le taux de non-renouvellement est de 31,58 %, contre 17,07 % pour les autres.

Ces résultats peuvent aider CityCycle à repérer les abonnés les plus à risque et à leur proposer une action de fidélisation avant leur échéance de renouvellement.

Pour reproduire l'analyse :

```powershell
python src/q5_fidelisation.py
```


## Question 6 : Campagne de fidélisation

### Méthode

Pour cette question, nous avons travaillé sur les **500 abonnés**, annuels et mensuels. Parmi eux, **115 n'ont pas renouvelé**.

Nous avons utilisé le KNN pour classer les abonnés selon leur risque de départ. Le meilleur résultat est obtenu avec **k = 30**, avec une AUC de **0,64**.

On a repris le kNN pour tester plusieurs tailles de campagne à partir d’un même classement individuel. Les groupes de K-means de la Q5 donnent des profils moyens. Pour simuler une campagne, on a besoin d’un ordre de priorité parmi les abonnés. Le classement s’appuie sur les départs observés chez leurs voisins. La simulation applique ensuite les hypothèses de coût et de réussite à chaque taille de campagne.

Nous avons ensuite classé les abonnés du plus risqué au moins risqué pour simuler une campagne. Comme dans la Q5, l’AUC est calculée sur l’échantillon qui sert à construire le classement. Les résultats décrivent donc ce scénario sur les abonnés observés.

### Combien d'abonnés faut-il solliciter ?

Le classement permet de repérer la moitié des 115 départs historiques en contactant **194 abonnés sur 500**, soit environ **39 % de la clientèle**.

Sans classement, un contact aléatoire nécessiterait environ 250 personnes pour atteindre le même nombre de départs en moyenne.

![Courbe de gain de la campagne](resultats/q6_courbe_gain.png)

Il faut cependant distinguer deux choses : repérer un abonné qui risque de partir ne signifie pas automatiquement réussir à le retenir. Cela dépend aussi de sa réaction à l'offre proposée.

Nous avons donc étudié plusieurs taux de réussite possibles :

| Taux de réussite de l'offre | Part des départs à repérer | Nombre d'abonnés à contacter |
|---|---:|---:|
| 100 % | 50 % | 194 (39 %) |
| 80 % | 62,5 % | 233 (47 %) |
| 60 % | 83 % | 354 (71 %) |
| 50 % | 100 % | 496 (99 %) |
| Moins de 50 % | Objectif impossible | : |

Avec un taux de réussite de 40 %, notre objectif de retenir la moitié des abonnés qui seraient partis n'est pas atteignable selon cette simulation.

Ces résultats sont théoriques : ils dépendent du taux de réussite supposé de l'offre.

### À partir de quel coût la campagne devient-elle moins intéressante ?

Les données ne fournissent pas d'informations sur les coûts ou les revenus réels de CityCycle. Nous avons donc posé deux hypothèses :

- Un abonné conservé représente une valeur économique de **120 €**.
- Le taux de réussite de l'offre est fixé à **40 %**.

Nous avons calculé le gain net pour différents coûts de contact :

**Gain net = (120 € × 40 % × nombre de départs repérés) − (coût du contact × nombre de contacts)**

Pour chaque coût, nous avons recherché le nombre de contacts qui donne le meilleur gain net.

| Coût par contact | Nombre optimal de contacts | Gain net simulé |
|---:|---:|---:|
| 2 € | 496 | 4 528 € |
| 5 € | 496 | 3 040 € |
| 10 € | 241 | 1 190 € |
| 15 € | 68 | 516 € |
| 20 € | 39 | 276 € |
| 30 € | 1 | 18 € |

![Rentabilité selon le coût d'un contact](resultats/q6_rentabilite.png)

Avec ces hypothèses, le coût maximal par contact pour atteindre l'objectif de repérer la moitié des départs est d'environ **14,35 €**.

Au-delà de ce montant, il devient plus intéressant de réduire le nombre de contacts et de cibler uniquement les abonnés présentant le risque de départ le plus élevé.

À 30 € par contact, le modèle ne recommande plus de contacter qu'un seul abonné.

Ce seuil dépend directement des hypothèses économiques. Par exemple :
- Avec une valeur de 240 € par abonné conservé, le seuil serait environ deux fois plus élevé.
- Avec une valeur de 60 €, il serait environ deux fois plus faible.

### Conclusion

Notre classement KNN permet de repérer la moitié des départs historiques en contactant **194 abonnés, soit 39 % de la clientèle**.

Cependant, pour réellement retenir la moitié des abonnés qui risquent de partir, il faut aussi tenir compte du taux de réussite de l'offre. Avec un taux de réussite de 40 %, cet objectif n'est pas atteignable dans notre simulation.

Enfin, avec une valeur estimée de 120 € par abonné conservé et un taux de réussite de 40 %, le coût maximal pour atteindre l'objectif de repérage est d'environ **14,35 € par contact**.

Ces résultats restent théoriques, car la valeur économique d'un abonné et le taux de réussite de l'offre sont des hypothèses. Ils devront être remplacés par des données réelles pour prendre une décision commerciale.

La commande suivante régénère les graphiques et le [CSV de rentabilité](resultats/questions/q6_simulation_rentabilite.csv).

```powershell
python src/q6_simulation.py
```

## Question 7 : Typologie des stations

### Méthode

Pour cette question, nous avons étudié les **140 stations** du réseau City Cycle afin d'identifier leurs différences de fonctionnement.

Nous avons utilisé l'algorithme **K-Means**, qui permet de regrouper les stations ayant des caractéristiques similaires.

On cherchait à construire une typologie à partir des mesures disponibles. K-means affecte chaque station à un groupe et permet de résumer chaque groupe par un profil moyen. C’est utile pour proposer une politique par type de station en Q8. DBSCAN serait une option pour chercher des groupes de points denses et des stations isolées. Le kNN ou la régression conviendraient si l’on disposait d’un type connu ou d’une valeur à prédire.

Pour réaliser cette classification, nous avons pris en compte cinq variables :

- La capacité de la station.
- Son altitude.
- Le nombre d'interventions par mois.
- Le nombre de départs.
- Le nombre d'arrivées.

Le nombre de départs et d'arrivées a été calculé à partir des 700 trajets disponibles.

Nous avons ensuite normalisé les variables pour qu'elles aient le même poids dans le calcul des groupes.

Enfin, nous avons testé plusieurs nombres de clusters, de 2 à 7, en utilisant le score de silhouette pour comparer les résultats.

Le meilleur résultat est obtenu avec **3 clusters**, avec un score de silhouette de **0,189**.

### Combien de types de stations existe-t-il ?

L'analyse permet de distinguer **3 grands types de stations** parmi les 140 stations étudiées.

| Cluster | Nombre de stations | Quartier dominant |
|---|---:|---|
| Cluster 0 | 56 | Bureaux |
| Cluster 1 | 14 | Gare |
| Cluster 2 | 70 | Résidentiel |

### Qu'est-ce qui caractérise chaque type de station ?

**Cluster 0 : Stations des quartiers de bureaux (56 stations)**

Ces stations ont une capacité moyenne de 20,14 places et une altitude moyenne de 73,48 m.

Elles enregistrent en moyenne 4,79 départs et 5,75 arrivées. Elles présentent donc légèrement plus d'arrivées que de départs.

**Cluster 1 : Stations proches des gares (14 stations)**

Ces stations se distinguent principalement par leur nombre élevé d'interventions, avec une moyenne de **13,29 interventions par mois**.

Leur capacité moyenne est de 17,57 places. Elles enregistrent 5 départs et 3,86 arrivées en moyenne.

**Cluster 2 : Stations des quartiers résidentiels (70 stations)**

Ce groupe représente la moitié des stations étudiées.

Il possède la capacité moyenne la plus élevée, avec **24,11 places**, et une altitude moyenne de 37,91 m.

Ces stations enregistrent en moyenne 5,17 départs et 4,63 arrivées.

### Comparaison des méthodes

Nous avons également testé une deuxième méthode en ajoutant le type de quartier parmi les variables utilisées pour le clustering.

Les résultats obtenus sont les suivants :

| Méthode | Nombre de clusters | Score silhouette |
|---|---:|---:|
| Sans le type de quartier | 3 | 0,189 |
| Avec le type de quartier | 3 | 0,170 |

L'ajout du type de quartier n'a pas amélioré le score de silhouette. Nous avons donc conservé la première méthode, qui donne le meilleur résultat.

Le type de quartier a néanmoins été utilisé pour mieux interpréter les groupes obtenus.

### Conclusion

Les 140 stations du réseau City Cycle ne fonctionnent pas toutes de la même manière. Notre analyse a permis d'identifier **3 grands profils de stations** : celles des quartiers de bureaux, celles proches des gares et celles des quartiers résidentiels.

Chaque groupe possède des caractéristiques différentes en matière de capacité, d'altitude, d'activité et d'interventions.

Cette classification permet de mieux comprendre le fonctionnement du réseau et montre qu'il serait intéressant d'adapter la gestion des stations selon leurs caractéristiques.

Cependant, le score de silhouette de 0,189 reste faible. Les groupes ne sont donc pas parfaitement séparés et cette classification doit être considérée comme une première typologie exploratoire.

[Graphique de la typologie](resultats/questions/q7_typologie.png) · [Profils des groupes](resultats/questions/q7_profils_clusters.csv) · [Affectation des stations](resultats/questions/q7_stations_clusters.csv)

Pour reproduire la typologie, lancer la commande suivante.

```powershell
python src/q7_typologie_stations.py
```

## Question 8 : Rééquilibrage par type de station

On a repris les trois groupes de la Q7. Pour chaque groupe et chaque valeur de la colonne `heure`, on a calculé le solde **arrivées − départs**. Le script utilise la même heure du trajet pour rattacher le départ et l’arrivée à un créneau. Le solde est donc un indicateur des flux associés à ce créneau, sans mesure du stock réel à cette heure.

On a choisi le solde parce que son signe indique si les arrivées ou les départs dominent. Sa valeur absolue permet de repérer les créneaux où l’écart est le plus marqué. Un nouveau clustering referait la typologie de la Q7. Une prévision des ruptures demanderait des relevés de stock, absents des fichiers.

| Profil dominant | Créneau du plus grand déséquilibre | Arrivées | Départs | Solde |
| --- | ---: | ---: | ---: | ---: |
| Bureaux | 13 h | 21 | 11 | +10 |
| Gares | 19 h | 8 | 2 | +6 |
| Résidentiel | 13 h | 13 | 21 | −8 |

Autour de 13 h, on vérifierait les places libres dans les stations du groupe bureaux et les vélos disponibles dans celles du groupe résidentiel. Les signes opposés donnent une piste de rééquilibrage entre les deux groupes, à confirmer station par station. Pour les gares, on contrôlerait surtout les places libres autour du créneau de 19 h. Les soldes sont cumulés dans l’échantillon. Le nombre de vélos à déplacer dépend du stock réel, de la capacité disponible et de la proximité des stations.

[Courbes du groupe bureaux](resultats/questions/q8_cluster_0.png) · [Gares](resultats/questions/q8_cluster_1.png) · [Résidentiel](resultats/questions/q8_cluster_2.png)

Après la Q7, relancer le calcul avec la commande suivante.

```powershell
python src/q8_reequilibrage.py
```

## Question 9 : Implantation de stations

On a cartographié les stations et comparé les **flux**, définis comme la somme des départs et des arrivées. Un trajet contribue une fois au quartier de départ et une fois au quartier d’arrivée. La comparaison par station tient compte du nombre de stations déjà présentes dans chaque type de quartier.

On a choisi la carte et les flux par station pour croiser deux informations utiles à l’implantation, la répartition des stations et l’intensité d’usage du réseau existant. Un K-means ou un DBSCAN pourrait repérer des concentrations parmi les stations connues. Pour recommander une adresse, il faudrait aussi des observations sur la demande hors du réseau actuel.

| Type de quartier | Stations | Départs | Arrivées | Flux total | Flux par station |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bureaux | 51 | 275 | 250 | 525 | 10,29 |
| Résidentiel | 39 | 178 | 201 | 379 | 9,72 |
| Université | 29 | 155 | 155 | 310 | 10,69 |
| Gare | 21 | 92 | 94 | 186 | 8,86 |

Les **quartiers de bureaux** concentrent le plus de flux. Les **quartiers universitaires** ont le flux moyen par station le plus élevé, de peu devant les bureaux. On commencerait donc par étudier ces deux types de quartiers. Les trajets observés relient des stations déjà présentes. Pour choisir une nouvelle adresse, il faudrait compléter ces cartes avec la couverture du réseau, la demande dans les zones non desservies et les emplacements disponibles.

[Carte des stations](resultats/questions/q9_carte_stations.png) · [Carte des arrivées](resultats/questions/q9_carte_arrivees.png) · [Comparaison des quartiers](resultats/questions/q9_comparaison_quartiers.csv)

```powershell
python src/q9_carte_stations.py
python src/q9_comparaison.py
```

## Synthèse pour la collectivité

On propose de préparer **deux ouvertures pilotes**, d’adapter les tournées aux besoins des stations et de mesurer la disponibilité aux heures clés avant d’étendre le plan.

### Stations à ouvrir

On propose de rechercher **un emplacement dans un quartier de bureaux** et **un emplacement dans un quartier universitaire**. Les bureaux concentrent **525 départs et arrivées cumulés** dans l’échantillon, le volume le plus élevé. Les zones universitaires ont le plus de flux par station (**10,69**, contre **10,29** dans les bureaux). Dans chacune de ces zones, on chercherait un emplacement mal couvert à pied et on vérifierait la demande sur place avant de valider l’ouverture. La carte montre la couverture actuelle. Les trajets enregistrés entre les stations existantes ne suffisent pas à choisir une adresse précise.

![Carte des stations existantes par type de quartier](resultats/questions/q9_carte_stations.png)

### Politique de rééquilibrage

| Quand | Décision proposée | Ce qu’on a observé |
| --- | --- | --- |
| Avant 8 h | Vérifier les vélos disponibles, en priorité dans les stations proches des gares. Le week-end, décider des interventions à partir du stock constaté. | On observe 61 départs à 8 h sur le réseau. Sur les essais du samedi et du dimanche, la prévision donne zéro dans 8 des 11 cas où une station enregistre un départ. |
| Autour de 13 h | Vérifier si des vélos peuvent être transférés des stations du groupe bureaux vers celles du groupe résidentiel, selon le stock et les places libres. | Les flux associés à ce créneau donnent un solde de **+10** pour le groupe bureaux et de **−8** pour le groupe résidentiel. |
| Autour de 19 h | Libérer des places dans les stations du groupe gares qui approchent de la saturation. | Les flux associés à ce créneau donnent un solde de **+6** dans ce groupe. |

![Départs et arrivées par créneau pour le groupe résidentiel](resultats/questions/q8_cluster_2.png)

### Objectif de disponibilité

Pour le pilote, on propose que **95 % des contrôles** aux heures clés trouvent **au moins un vélo à emprunter et une place libre pour le rendre**. On contrôlerait les mêmes stations à **8 h, 13 h, 16 h et 19 h**, en semaine et le week-end. On mesurerait d’abord le niveau de départ, puis on comparerait les résultats après la mise en place des nouvelles tournées. On suivrait aussi séparément les stations vides et les stations pleines pour savoir où ajuster les tournées. Les 95 % sont une **cible proposée**. Les données de trajets ne donnent pas le niveau actuel de disponibilité.
