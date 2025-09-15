# Pipeline de Surveillance des Risques Financiers - Cours de l'Or

Flux automatisé de traitement de données boursières visant à surveiller l'évolution du cours de l'or (GC=F) et à détecter les comportements financiers anormaux.

## stack 
* Extraction : yfinance. extraire des données en temps reel directement depuis yahoo! j'ai choisis 5 ans.
* Ingénierie des caractéristiques : pandas
* Machine Learning (Détection d'anomalies) : scikit-learn (Isolation Forest) qui je trouve est ideale pour la detetction d'anomalies! 
* Visualisation : matplotlib, seaborn
* Alerting : logging, j'ai mis un commentaire en expliquant comment le faire sur Dataiku

## Visualisations Generees
![Statistiques Moyennes](graphiques/moyennes.png)
![Semaines Instables](graphiques/instabilitées.png)
![Rendement](graphiques/rendement.png)

## execution
1. pip install pandas scikit-learn matplotlib seaborn yfinance
2. python bourse1.py