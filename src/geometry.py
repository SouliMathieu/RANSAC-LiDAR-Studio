"""
Module Geometry : Calculs géométriques sur les plans.

Ce module contient les fonctions pour calculer les caractéristiques géométriques
des plans (angle, orientation, etc.).
"""

import numpy as np
from typing import Tuple
from src.ransac import Plane
from scipy.spatial import ConvexHull


class PlaneGeometry:
    """
    Classe pour les calculs géométriques sur les plans.
    """

    @staticmethod
    def compute_angle_with_horizontal(plane: Plane) -> float:
        """
        Calculer l'angle entre le plan et le plan horizontal (z = 0).

        Args:
            plane: Objet Plane

        Returns:
            Angle en degrés entre 0 et 90
        """
        # La normale du plan horizontal est (0, 0, 1)
        horizontal_normal = np.array([0, 0, 1])

        # Calculer l'angle entre les normales
        cos_angle = np.abs(np.dot(plane.normal, horizontal_normal))
        angle_rad = np.arccos(np.clip(cos_angle, -1, 1))
        angle_deg = np.degrees(angle_rad)

        return angle_deg

    @staticmethod
    def compute_angle_with_vertical(plane: Plane) -> float:
        """
        Calculer l'angle entre le plan et un plan vertical.

        Args:
            plane: Objet Plane

        Returns:
            Angle en degrés entre 0 et 90
        """
        # L'angle avec le vertical est le complément de l'angle avec l'horizontal
        angle_horizontal = PlaneGeometry.compute_angle_with_horizontal(plane)
        angle_vertical = 90 - angle_horizontal

        return angle_vertical

    @staticmethod
    def compute_plane_area(points: np.ndarray, plane: Plane) -> float:
        """
        Estimer l'aire du plan à partir des inliers en utilisant ConvexHull.

        Args:
            points: Array numpy (N, 3) des coordonnées
            plane: Objet Plane

        Returns:
            Aire estimée du plan
        """
        from scipy.spatial import QhullError
        vertices = points[plane.inliers]
        if len(vertices) < 3:
            return 0.0
        n = plane.normal
        u = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        q = vertices - vertices.mean(axis=0)
        uv = np.column_stack((q @ u, q @ v))
        try:
            return float(ConvexHull(uv).volume)
        except QhullError:
            return 0.0

    @staticmethod
    def compute_plane_centroid(points: np.ndarray, plane: Plane) -> np.ndarray:
        """
        Calculer le centroïde des inliers du plan.

        Args:
            points: Array numpy (N, 3) des coordonnées
            plane: Objet Plane

        Returns:
            Array numpy (3,) du centroïde
        """
        inlier_points = points[plane.inliers]
        centroid = inlier_points.mean(axis=0)

        return centroid

    @staticmethod
    def compute_plane_bounding_box(points: np.ndarray, plane: Plane) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculer la bounding box des inliers du plan.

        Args:
            points: Array numpy (N, 3) des coordonnées
            plane: Objet Plane

        Returns:
            Tuple (min_coords, max_coords)
        """
        inlier_points = points[plane.inliers]
        min_coords = inlier_points.min(axis=0)
        max_coords = inlier_points.max(axis=0)

        return min_coords, max_coords

    @staticmethod
    def project_points_to_plane(points: np.ndarray, plane: Plane) -> np.ndarray:
        """
        Projeter des points sur le plan.

        Args:
            points: Array numpy (N, 3) des coordonnées
            plane: Objet Plane

        Returns:
            Array numpy (N, 3) des points projetés
        """
        # Distance signée au plan
        signed_distances = np.dot(points, plane.normal) + plane.d

        # Projeter : P_proj = P - distance * normale
        projected = points - signed_distances[:, np.newaxis] * plane.normal

        return projected
