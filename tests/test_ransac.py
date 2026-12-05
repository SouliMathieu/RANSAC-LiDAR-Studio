"""
Tests unitaires pour le module RANSAC.
"""

import numpy as np
import sys
sys.path.append('..')
from src.ransac import RANSACPlaneDetector, Plane


def test_fit_plane():
    """Test de l'ajustement d'un plan à 3 points."""
    detector = RANSACPlaneDetector()

    # Créer 3 points dans le plan z = 0
    points = np.array([
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0]
    ])

    normal, d = detector.fit_plane(points)

    # Vérifier que la normale est approximativement (0, 0, 1)
    assert np.allclose(normal, [0, 0, 1], atol=1e-6)
    assert np.abs(d) < 1e-6

    print("[OK] test_fit_plane passed")


def test_point_to_plane_distance():
    """Test du calcul de distance point-plan."""
    detector = RANSACPlaneDetector()

    # Plan z = 0
    normal = np.array([0, 0, 1])
    d = 0

    points = np.array([
        [0, 0, 0],    # Sur le plan
        [0, 0, 1],    # Distance 1
        [0, 0, -1],   # Distance 1
        [1, 1, 0.5]   # Distance 0.5
    ])

    distances = detector.point_to_plane_distance(points, normal, d)

    assert np.abs(distances[0]) < 1e-6
    assert np.abs(distances[1] - 1.0) < 1e-6
    assert np.abs(distances[2] - 1.0) < 1e-6
    assert np.abs(distances[3] - 0.5) < 1e-6

    print("[OK] test_point_to_plane_distance passed")


def test_detect_plane():
    """Test de la détection d'un plan avec RANSAC."""
    detector = RANSACPlaneDetector(
        distance_threshold=0.1,
        max_iterations=1000
    )

    # Créer un nuage de points avec un plan dominant
    np.random.seed(42)
    plane_points = np.random.rand(100, 3)
    plane_points[:, 2] = 0  # Plan z = 0

    # Ajouter du bruit
    noise = np.random.randn(20, 3) * 0.5
    points = np.vstack([plane_points, noise])

    plane = detector.detect_plane(points)

    assert plane is not None
    assert plane.inlier_count > 50  # La plupart des points du plan doivent être détectés

    print("[OK] test_detect_plane passed")


if __name__ == "__main__":
    test_fit_plane()
    test_point_to_plane_distance()
    test_detect_plane()
    print("\n[SUCCESS] All tests passed!")
