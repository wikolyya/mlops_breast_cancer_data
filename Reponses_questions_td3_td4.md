Questions MLFlow :

1. Une expérience dans MLFLow est un dossier crée afin de stocker tous nos runs afin de faciliter la comparaison entre chaque runs. 

2. Un run est une exécution unique d'un entraînement au sein d'une expérience. Chaque fois que train est lancé, on a un nouveau run créée avec ses propres paramètres, métriques et artefacts. 

3. Différence entre paramètre, métrique et artéfact: 
 - Un paramère est une valeur de configuration qui est fixée avant l'entraînement
 - Une métrique est une valeur mesurée après l'entraînement pour évaluer ses performances commme l'accuracy, le f1-score etc. 
 - Un artefact est un fichier qui est produit pendant ou après l'entraînement comme metrics.json qui contient toutes les valeurs des métriques calculées après l'entraînement. 

4. Paramètres :

model_type : type de modèle utilisé
C — paramètre de régularisation de la régression logistique
random_state : graine aléatoire pour la reproductibilité
estimators 

Métriques :

accuracy : proportion de prédictions correctes
f1_score : équilibre entre précision et rappel, utile car le dataset est légèrement déséquilibré

Artefacts :

model.joblib : le pipeline complet entraîné, prêt pour l'inférence
feature_schema.json : le schéma des features attendues par l'API
metrics.json : le résumé des métriques après entraînement



22. Les différentes configurations sont les suivantes : 
Run 1 : modèle LogisticRegression avec C=1.0
Run 2 : modèle RandomForest avec n_estimators=100
Run 3 : RandomForest avec n_estimators=200
Run 4 : LogisticRegression avec C=0.1

23. J'ai choisi ces variations car je souhaitais voir la différence entre modèle lineaire et non linéaire. Ensuite je souhaitais voir si n_estimators changeait la performance du modèle et si C évitait l'overfitting. 

24. Comme expliqué plus bas, il n'y a pas de changement particulier, sûrement à cause de la dataset.

25. Je me base principalement sur le F1-score, il prend à la fois en compte la précision et le rappel, ce qui est adapté à un problème de classification sur la base de données UCI Breast Cancer. 

26. Sur MLFlow je n'ai pas vu de compromis entre plusieurs métriques, il y a sûrement un problème de dataset trop simple pour évaluer correctement les modèles. Il faudrait rajouter du bruit ou baisser l'ensemble d'entraînement pour obtenir des différences. 

27. Non, l'accuracy peut pas exemple être trompeuse notamment en cas de déséquilibre des classes. Même si le F1-score apporte une vision plus globale, il est important d'analyser avec plusieurs métriques afin de bien comprendre comment agit le modèle.

28. Je retiendrai le RandomForest avec n=100 estimators en raison de la latence plus courte. 



TP4 : Questions CI/CD

Questions préliminaires : 

1. Lorsqu'on teste localement, on vérifie juste que le code fonctionnen sur notre machine, dans l'environnement que l'on a définit. Mais déployer une application, c'est rendre ce même code accessible et fonctionnel sur d'autres machines. 

2. En CI/CD, le Dockerfile s'assure que notre application se construit bien et fonctionne/s'exécute bien sur n'importe quelle machine.

3. Une app qui marche en local mais qui échoue en production peut avoir plusieurs origines : par exemple des dépendances non présente en production, qui ne seraient pas installée automatiquement de requirements.txt, un port fixe non configurable/

4. /health permet juste de savoir si l'application est fonctionnelle

5. Ci c'est le continuous integration, il automatise les vérifications à chaque modifications du code tandis que le CD permet de déployer automatiquement le code, une fois qu'il est validé par la CI. 

Questions CI :

22. Différence entre pipeline vert et rouge : Une pipeline verte signifie que toutes les étapes définies ont réussi, les tests passent + le build Docker fonctionne. Tandis que une pipeline rouge signifie que au moins une étape a échoué, donc le code ne peut être mis en production.

23. Les tests permettent de voir si le code fonctionne correctement, dans le sens que l'on souhaite. SI l'on effectue les tests après déploiement, on risque de publier un code défectueux. 

24. Tester localement ne suffit pas pour qu'un build soit robuste quelque soit la machine sur laquelle il est exécuté. La Ci va reconstruire l'image dans un environnement neutre et reproductible, c'est pour cela qu'on doit le rajouter dans la CI. En gros cela garantit que le Dockerfile est correct pour n'importe quel environnement. 

25. Pull se déclenche après la fusion du code sur la branche tandis que pll_request se déclenche avant, quand le code est en review. 

26. Comme on a vu avec le test que l'on a fait volontairement échouer, on regarde dans Actions, puis on clique sur celle qui a échoué, puis "Test & Build Docker", l'erreur est automatiquement montrée dans cet onglet-ci. Le message d'erreur explique où et pourquoi la pipeline a échoué. 


Questions CD : 

33. Le continuous delivery se dessine comme ceci : 
push ---> CI avec tests ---> artifact ready ---> déploiement avec action humaine

Tandis que le continuous deployement rend le tout automatique, pas besoin d'action humain pour déployer un modèle.


Questions variables d'environnements : 

34. Le projet devra utiliser comme variables d'environnements :PORT : 8080; MODEL_VERSION : 1.0.0 et la clé secrète RENDER_DEPLOR_HOOK_URL, qui correspond au lien vers le Deploy Hook de mon déploiement sur Render. 

35. Configuration fonctionnelle : PORT et MODEL_vERSIOn

36. Secret : RENDER_DEPLOY_HOOk_URL

37. Lors de mon projet j'ai fait cette erreur, mon .gitignore était mal configuré donc mon .env a été versionné. Malgré le retrait du venv, on peut toujours voir qu'il est présent dans l'historique. Ainsi, supprimer un .venv ou un .env ne supprime pas totalement ce fichier, ce qui illustre parfaitement pourquoi il ne faut jamais versionner le .env.

38. le .env doit contenir PORT ou MODEL_VERSION mais ne doit jamais contenir, en dépôt public, RENDER_DEPLOY_HOOK_URL par exemple, donc une clé secrète. 

 