# RANSAC-LiDAR Studio — V0.9.0

Projet universitaire de segmentation de nuages de points par RANSAC — FST Tanger, Géoinformation. Le moteur RANSAC est une implémentation NumPy : extraction séquentielle, ajustement orthogonal sur covariance 3×3, réaffectation des inliers et arrêt adaptatif. Les résultats inclus ont été calculés sur les données réelles transmises, avec une graine fixe 42. V0.9 reste une version candidate jusqu'au test de l'interface Windows.

## Démarrage Windows 11 / Python 3.12.6

1. Extraire le ZIP dans un **nouveau** dossier, sans écraser le projet initial.
2. Copier `Salle_E121M_resampled.las` dans `data/input/` (ou sélectionner le fichier par son chemin local). Les données brutes volumineuses ne sont pas dans l'archive.
3. Double-cliquer sur `install.bat` (connexion Internet nécessaire pour les dépendances), puis `start.bat`. Le navigateur doit ouvrir `http://127.0.0.1:8501`.
4. Dans Importation, sélectionner le LAS puis cliquer sur **Charger le nuage**. Dans Segmentation, choisir Rapide (0,100 m, 500 itérations), garder 6 plans et lancer. Dans Visualisation 3D, choisir Nuage segmenté.

Équivalent PowerShell depuis la racine du projet :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Aucune activation PowerShell ni modification de FastAPI/Starlette dans Python global n'est nécessaire. Arrêter avec Ctrl+C. Pour PLY et PCD en entrée, installer facultativement `requirements-optional.txt` dans ce même environnement. La sortie PLY colorée ne dépend pas d'Open3D.

## Formats et unités

- LAS : lecture testée sur 1 000 000 points, via lecteur NumPy minimal de secours (LAS 1.0–1.2 non compressé formats 0–3) dans l'environnement de calcul. Le chemin laspy sera utilisé si installé et doit être vérifié sous Windows. LAZ requiert laspy/lazrs, non testés ici.
- XYZ/TXT/PTS : lecteur texte par blocs, choix des colonnes, séparateur et lignes d'en-tête ; PTS à en-tête numérique testé sur fixture. Le fichier PTS de 1,4 Go n'a pas été chargé intégralement ; la lecture par blocs limite la taille du bloc de parsing mais le nuage final reste en RAM. Préférer le chemin local (limite d'upload 200 Mio).
- Salle_E12.xyz : 1 653 246 lignes de 6 colonnes, trois colonnes 3–5 candidates XYZ et colonne 6 candidate intensité. Les étendues observées sont très différentes du LAS, donc ne pas les assimiler à la même scène complète sans confirmation du format par le professeur. Vérifier le choix des colonnes.
- PLY/PCD : import via Open3D facultatif, non testé dans cet environnement. Pas de faux fallback XYZ sous extension PLY/PCD.
- Coordonnées cartésiennes en mètres supposées ; aucun reprojetage ni contrôle automatique de l'unité du système de référence.

## Utilisation

Voir `GUIDE_UTILISATEUR.md`. Les exports XYZ utilisent les colonnes X Y Z segment_id, avec 0 = résiduel, 1…N = plan. Le fichier PLY contient les coordonnées en double précision, RGB et segment_id. Les exports concernent tous les points soumis à RANSAC, pas automatiquement les points du nuage brut après voxelisation. L'HTML contient au maximum 50 000 points affichés, de manière reproductible.

## Tests et expériences

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe experiments\run_experiments.py data\input\Salle_E121M_resampled.las
.\.venv\Scripts\python.exe experiments\validate_synthetic.py
.\.venv\Scripts\python.exe experiments\compare_planes.py
.\.venv\Scripts\python.exe test_real_lidar.py data\input\Salle_E121M_resampled.las
```

Les quatre premières commandes exécutent les tests, les six seuils de distance, les quatre prétraitements, la validation avec vérité terrain synthétique et la comparaison des plans. La dernière génère les exports complets du million de points, potentiellement volumineux, dans `data/output/real/`.

Les CSV, PNG, protocole JSON et fiche PDF déjà produits sont dans `data/output/experiments/`. Les figures de référence sont également dans `rapport/figures/`. `VALIDATION.md` précise les tests exécutés et les limites. Les temps mesurés dans le conteneur Linux ne sont pas comparables directement aux temps Windows de Devin.

## Architecture

`app.py` — interface 7 pages ; `src/io.py` — lecture ; `src/preprocessing.py` — filtrage et voxels ; `src/ransac.py` — moteur ; `src/geometry.py` et `classification.py` — géométrie ; `src/results.py` — statistiques et exports ; `src/visualization.py` — visualisation ; `src/session_manager.py` — état ; `src/ui_components.py` — composants ; `experiments/` — protocole reproductible ; `tests/` — tests.

Limites scientifiques : la couverture n'est pas une exactitude ; le RMSD mesure l'écart au modèle ajusté ; l'aire de l'enveloppe convexe peut être surestimée ; RANSAC peut fusionner des surfaces coplanaires disjointes ; les points résiduels ne sont pas nécessairement aberrants. Les cylindres, sphères, DBSCAN et réaffectation intégrale du nuage brut restent hors périmètre de cette version.
