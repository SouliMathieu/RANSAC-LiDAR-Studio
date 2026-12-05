# V0.9.0 — version candidate

- Correction de la référence de session périmée après import ; chargement explicite et gestion des métadonnées.
- Boucle adaptative réellement appliquée, générateur aléatoire local, consensus final recalculé, contrôle des indices et des distances.
- Ajustement orthogonal via matrice 3×3 et aire correcte pour trois points ; filtrage par blocs.
- Lecture PTS/XYZ/TXT configurable ; LAS/LAZ via laspy, lecteur LAS historique de secours ; Open3D en option.
- Interface compacte sept pages, thème cohérent, visualisation segmentée, masquage, vues, normales, centroïdes, enveloppes, résidus et écart au plan.
- Exports CSV, XYZ, PLY, PDF, HTML, ZIP et métadonnées JSON ; scripts expérimentaux et résultats réels.
- Scripts Windows isolés, documentation et tests.
- V1.0 après validation de l'interface sous Windows. Pas de DBSCAN/cylindres/sphères/réaffectation complète du brut dans cette version.
