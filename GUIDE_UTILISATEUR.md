# Guide utilisateur — RANSAC-LiDAR Studio

1. **Importation** : choisir un fichier local, chemin ou téléversement ; pour texte sélectionner X Y Z après lecture de l'aperçu. Cliquer Charger. Contrôler les métadonnées, les étendues et le nuage.
2. **Prétraitement** : facultatif. Comparer sans traitement, filtrage statistique (20 voisins et ratio 2), voxelisation (0,05 m), ou les deux. Appliquer. Les résultats antérieurs sont invalidés ; revenir au nuage original si nécessaire.
3. **Segmentation RANSAC** : préréglages Rapide, Équilibré et Précis, tous modifiables. Pour E12, premier essai à 0,100 m, 500 itérations, 6 plans, 50 points minimum, confiance 0,99, ratio 0,02 et graine 42. Le ratio se rapporte à l'ensemble des points traités. Lancer explicitement le calcul. Les résultats dépendent des paramètres.
4. **Visualisation 3D** : Nuage segmenté ; sélectionner les plans, masquer le plan horizontal supérieur pour voir l'intérieur. Ajuster densité d'affichage, taille, opacité, caméra ; activer les normales, centroïdes ou enveloppes convexes. Comparaison côte à côte : mêmes axes et vue initiale, caméras indépendantes. L'affichage est échantillonné, le calcul ne l'est pas.
5. **Analyse** : comparer effectifs, orientations, équations, RMSD, aires, histogrammes des écarts, angles entre plans et écart vertical estimé. Les orientations utilisent l'axe Z ; le sol/plafond sont des interprétations à confirmer.
6. **Exportation** : Préparer les fichiers, puis télécharger les fichiers ou le ZIP. La préparation peut prendre quelques secondes et de la mémoire sur le million de points. Les fichiers XYZ/PLY contiennent le nuage traité entier ; le HTML est une visualisation échantillonnée.
7. **Réinitialiser** : bouton latéral, efface la session mais pas les fichiers d'origine.

## Contrôle final sur Windows

- Import LAS : nom exact, LAS, 1 000 000 points, étendues approximatives X=11,12 m, Y=10,75 m, Z=3,75 m.
- Segmentation sur le nuage complet : six plans, vérifier deux horizontaux et quatre verticaux ; les statistiques doivent respecter l'identité points segmentés + résidus = points traités.
- Tester le mode coloré, l'isolation de plans, les normales et l'export ; ouvrir HTML dans un navigateur et CSV dans un tableur ; ouvrir PLY dans CloudCompare si disponible.
- Revenir à Importation : les résultats doivent persister. Charger un nouveau fichier : les anciens résultats doivent disparaître.
- Capturer les écrans utiles pour le rapport, notamment paramètres, segmentation multicolore, vue intérieure et analyse.
