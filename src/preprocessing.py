"""
Module Preprocessing : Prétraitement des nuages de points LiDAR.

Ce module contient les fonctions de nettoyage, filtrage et préparation
des nuages de points avant l'application de RANSAC.
"""

import numpy as np
from typing import Tuple, Optional


class PointCloudPreprocessor:
    """
    Classe pour le prétraitement des nuages de points.
    """

    def __init__(self):
        self.original_points = None
        self.processed_points = None

    def remove_outliers_statistical(self, points: np.ndarray,
                                    nb_neighbors: int = 20,
                                    std_ratio: float = 2.0) -> np.ndarray:
        """
        Supprimer les outliers statistiques.

        Args:
            points: Array numpy (N, 3) des coordonnées
            nb_neighbors: Nombre de voisins à considérer
            std_ratio: Ratio d'écart-type pour le filtrage

        Returns:
            Array numpy filtré
        """
        from scipy.spatial import cKDTree

        if nb_neighbors < 1 or std_ratio < 0:
            raise ValueError("Paramètres de filtrage invalides")
        if len(points) < nb_neighbors + 1:
            return points

        # Construire un KD-tree pour recherche de voisins
        tree = cKDTree(points)

        # Calculer les distances aux k plus proches voisins pour chaque point
        mean_distances = np.empty(len(points), dtype=float)
        for start in range(0, len(points), 50000):
            end = min(start + 50000, len(points))
            distances, _ = tree.query(points[start:end], k=nb_neighbors + 1)
            mean_distances[start:end] = np.mean(distances[:, 1:], axis=1)

        # Calculer la moyenne et l'écart-type global
        global_mean = np.mean(mean_distances)
        global_std = np.std(mean_distances)

        # Seuil
        threshold = global_mean + std_ratio * global_std

        # Filtrer les points
        mask = mean_distances <= threshold
        filtered_points = points[mask]

        return filtered_points

    def downsample_voxel(self, points: np.ndarray,
                        voxel_size: float = 0.05) -> np.ndarray:
        """
        Sous-échantillonnage par voxel grid.

        Args:
            points: Array numpy (N, 3) des coordonnées
            voxel_size: Taille des voxels

        Returns:
            Array numpy sous-échantillonné
        """
        if not np.isfinite(voxel_size) or voxel_size <= 0:
            raise ValueError("Taille de voxel positive requise")
        if not len(points):
            return points

        # Calculer les indices de voxel pour chaque point
        voxel_indices = np.floor(points / voxel_size).astype(int)

        # Trouver les points uniques par voxel
        # Utiliser une vue structurée pour trouver les lignes uniques
        dtype = np.dtype((np.void, voxel_indices.dtype.itemsize * voxel_indices.shape[1]))
        _, unique_indices = np.unique(voxel_indices.view(dtype), return_index=True)

        # Sélectionner un point par voxel (le premier trouvé)
        downsampled_points = points[unique_indices]

        return downsampled_points

    def remove_nan(self, points: np.ndarray) -> np.ndarray:
        """
        Supprimer les points avec des valeurs NaN.

        Args:
            points: Array numpy (N, 3) des coordonnées

        Returns:
            Array numpy sans NaN
        """
        mask = np.isfinite(points).all(axis=1)
        return points[mask]

    def normalize(self, points: np.ndarray,
                 method: str = 'center') -> Tuple[np.ndarray, dict]:
        """
        Normaliser les coordonnées des points.

        Args:
            points: Array numpy (N, 3) des coordonnées
            method: Méthode de normalisation ('center', 'minmax', 'zscore')

        Returns:
            Tuple (points normalisés, paramètres de normalisation)
        """
        if method == 'center':
            center = points.mean(axis=0)
            normalized = points - center
            params = {'center': center, 'method': 'center'}
        elif method == 'minmax':
            min_vals = points.min(axis=0)
            max_vals = points.max(axis=0)
            normalized = (points - min_vals) / (max_vals - min_vals)
            params = {'min': min_vals, 'max': max_vals, 'method': 'minmax'}
        elif method == 'zscore':
            mean = points.mean(axis=0)
            std = points.std(axis=0)
            normalized = (points - mean) / std
            params = {'mean': mean, 'std': std, 'method': 'zscore'}
        else:
            raise ValueError(f"Méthode de normalisation inconnue: {method}")

        return normalized, params

    def denormalize(self, points: np.ndarray, params: dict) -> np.ndarray:
        """
        Dé-normaliser les coordonnées des points.

        Args:
            points: Array numpy (N, 3) des coordonnées normalisées
            params: Paramètres de normalisation

        Returns:
            Array numpy dé-normalisé
        """
        method = params['method']

        if method == 'center':
            return points + params['center']
        elif method == 'minmax':
            return points * (params['max'] - params['min']) + params['min']
        elif method == 'zscore':
            return points * params['std'] + params['mean']
        else:
            raise ValueError(f"Méthode de normalisation inconnue: {method}")
