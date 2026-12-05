"""
Tests scientifiques pour le module RANSAC avec données synthétiques.

Ce module teste la capacité de l'algorithme RANSAC à détecter plusieurs plans
dans des nuages de points synthétiques reproductibles.
"""

import numpy as np
import sys
sys.path.append('..')
from src.ransac import RANSACPlaneDetector
from src.geometry import PlaneGeometry
from src.classification import PlaneClassifier


def generate_synthetic_data():
    """
    Générer des données synthétiques avec trois plans et du bruit.

    Returns:
        Tuple (points, ground_truth_planes) où:
        - points: Array numpy (N, 3) des coordonnées
        - ground_truth_planes: Liste de dictionnaires décrivant les plans
    """
    np.random.seed(42)  # Pour la reproductibilité

    points_list = []
    ground_truth = []

    # Plan 1: Horizontal (z = 0)
    # 200 points avec bruit gaussien
    plane1_points = np.random.rand(200, 3)
    plane1_points[:, 0] = plane1_points[:, 0] * 10  # x: 0-10
    plane1_points[:, 1] = plane1_points[:, 1] * 10  # y: 0-10
    plane1_points[:, 2] = 0  # z = 0
    # Ajouter du bruit gaussien
    plane1_points += np.random.randn(200, 3) * 0.02
    points_list.append(plane1_points)
    ground_truth.append({
        'type': 'horizontal',
        'normal': np.array([0, 0, 1]),
        'd': 0,
        'expected_points': 200
    })

    # Plan 2: Vertical (x = 5)
    # 150 points avec bruit gaussien
    plane2_points = np.random.rand(150, 3)
    plane2_points[:, 0] = 5  # x = 5
    plane2_points[:, 1] = plane2_points[:, 1] * 10  # y: 0-10
    plane2_points[:, 2] = plane2_points[:, 2] * 5 + 2  # z: 2-7
    # Ajouter du bruit gaussien
    plane2_points += np.random.randn(150, 3) * 0.02
    points_list.append(plane2_points)
    ground_truth.append({
        'type': 'vertical',
        'normal': np.array([1, 0, 0]),
        'd': -5,
        'expected_points': 150
    })

    # Plan 3: Incliné (2x + y - z = 0)
    # 180 points avec bruit gaussien
    plane3_points = np.random.rand(180, 3)
    plane3_points[:, 0] = plane3_points[:, 0] * 5  # x: 0-5
    plane3_points[:, 1] = plane3_points[:, 1] * 5  # y: 0-5
    # Calculer z pour satisfaire 2x + y - z = 0
    plane3_points[:, 2] = 2 * plane3_points[:, 0] + plane3_points[:, 1]
    # Ajouter du bruit gaussien
    plane3_points += np.random.randn(180, 3) * 0.02
    points_list.append(plane3_points)
    # Normaliser l'équation du plan
    normal = np.array([2, 1, -1])
    normal = normal / np.linalg.norm(normal)
    ground_truth.append({
        'type': 'inclined',
        'normal': normal,
        'd': 0,
        'expected_points': 180
    })

    # Points aberrants (outliers)
    # 100 points aléatoires distribués uniformément
    outliers = np.random.rand(100, 3)
    outliers[:, 0] = outliers[:, 0] * 15 - 2  # x: -2 à 13
    outliers[:, 1] = outliers[:, 1] * 15 - 2  # y: -2 à 13
    outliers[:, 2] = outliers[:, 2] * 10 - 2  # z: -2 à 8
    points_list.append(outliers)

    # Combiner tous les points
    all_points = np.vstack(points_list)

    return all_points, ground_truth


def run_scientific_ransac():
    """Test scientifique complet de l'algorithme RANSAC."""
    print("\n" + "="*70)
    print("TEST SCIENTIFIQUE RANSAC - DONNÉES SYNTHÉTIQUES")
    print("="*70)

    # Générer les données synthétiques
    points, ground_truth = generate_synthetic_data()

    print(f"\n[DATA] Synthetic data generated:")
    print(f"   - Nombre total de points : {len(points)}")
    print(f"   - Plan horizontal (z=0) : {ground_truth[0]['expected_points']} points")
    print(f"   - Plan vertical (x=5) : {ground_truth[1]['expected_points']} points")
    print(f"   - Plan incliné (2x+y-z=0) : {ground_truth[2]['expected_points']} points")
    print(f"   - Points aberrants : 100 points")

    # Initialiser le détecteur RANSAC
    detector = RANSACPlaneDetector(
        distance_threshold=0.1,
        max_iterations=2000,
        min_points=10,
        confidence=0.99
    )

    print(f"\n[CONFIG]  Paramètres RANSAC :")
    print(f"   - Seuil de distance : {detector.distance_threshold} m")
    print(f"   - Itérations maximales : {detector.max_iterations}")
    print(f"   - Points minimum : {detector.min_points}")
    print(f"   - Confiance : {detector.confidence}")

    # Détecter les plans
    print(f"\n[SEARCH] Détection des plans en cours...")
    planes = detector.detect_multiple_planes(
        points,
        max_planes=5,
        min_inlier_ratio=0.05
    )

    print(f"\n[OK] Plans détectés : {len(planes)}")

    # Classificateur pour l'orientation
    classifier = PlaneClassifier()

    # Analyser chaque plan détecté
    print(f"\n[ANALYSIS] Analyse des plans détectés :")
    print("-" * 70)

    total_detected_points = 0
    for i, plane in enumerate(planes):
        plane_type = classifier.classify(plane)
        angle_horizontal = PlaneGeometry.compute_angle_with_horizontal(plane)
        angle_vertical = PlaneGeometry.compute_angle_with_vertical(plane)
        area = PlaneGeometry.compute_plane_area(points, plane)
        centroid = PlaneGeometry.compute_plane_centroid(points, plane)

        total_detected_points += plane.inlier_count

        print(f"\nPlan {i+1} :")
        print(f"   Type : {plane_type}")
        print(f"   Équation : {plane.equation()}")
        print(f"   Normale : [{plane.normal[0]:.4f}, {plane.normal[1]:.4f}, {plane.normal[2]:.4f}]")
        print(f"   Angle avec l'horizontal : {angle_horizontal:.2f}°")
        print(f"   Angle avec le vertical : {angle_vertical:.2f}°")
        print(f"   Nombre d'inliers : {plane.inlier_count}")
        print(f"   RMSD : {plane.rmsd:.6f} m")
        print(f"   Aire estimée : {area:.2f} m²")
        print(f"   Centroïde : [{centroid[0]:.2f}, {centroid[1]:.2f}, {centroid[2]:.2f}]")

    # Points résiduels
    residual_points = len(points) - total_detected_points
    print(f"\n[DATA] Résumé :")
    print(f"   - Points initiaux : {len(points)}")
    print(f"   - Points détectés (tous plans) : {total_detected_points}")
    print(f"   - Points résiduels (non classés) : {residual_points}")
    print(f"   - Taux de couverture : {total_detected_points/len(points)*100:.1f}%")

    # Statistiques de classification
    stats = classifier.classify_multiple(planes)
    print(f"\n[LABEL]  Classification :")
    print(f"   - Horizontaux : {stats['horizontal']}")
    print(f"   - Verticaux : {stats['vertical']}")
    print(f"   - Inclinés : {stats['inclined']}")

    # Vérifications
    print(f"\n[OK] Vérifications :")
    success = True

    # Devrait détecter au moins 2 plans
    if len(planes) >= 2:
        print(f"   [OK] Au moins 2 plans détectés ({len(planes)})")
    else:
        print(f"   [FAIL] Moins de 2 plans détectés ({len(planes)})")
        success = False

    # Devrait détecter un plan horizontal
    if stats['horizontal'] >= 1:
        print(f"   [OK] Au moins 1 plan horizontal détecté")
    else:
        print(f"   [FAIL] Aucun plan horizontal détecté")
        success = False

    # Devrait avoir un bon taux de couverture
    coverage = total_detected_points / len(points)
    if coverage > 0.5:
        print(f"   [OK] Bon taux de couverture ({coverage*100:.1f}%)")
    else:
        print(f"   [FAIL] Taux de couverture faible ({coverage*100:.1f}%)")
        success = False

    if success:
        print(f"\n[SUCCESS] TEST SCIENTIFIQUE RÉUSSI !")
    else:
        print(f"\n[WARNING]  TEST SCIENTIFIQUE PARTIELLEMENT RÉUSSI")

    return success


def run_single_plane_detection():
    """Test la détection d'un plan unique."""
    print("\n" + "="*70)
    print("TEST DÉTECTION PLAN UNIQUE")
    print("="*70)

    np.random.seed(123)

    # Créer un plan simple
    points = np.random.rand(100, 3)
    points[:, 0] = points[:, 0] * 10
    points[:, 1] = points[:, 1] * 10
    points[:, 2] = 0
    points += np.random.randn(100, 3) * 0.01

    detector = RANSACPlaneDetector(distance_threshold=0.05, max_iterations=500)
    plane = detector.detect_plane(points)

    if plane is not None:
        print(f"[OK] Plan détecté")
        print(f"  Inliers : {plane.inlier_count}/{len(points)}")
        print(f"  RMSD : {plane.rmsd:.6f}")
        print(f"  Équation : {plane.equation()}")

        # Vérifier que la normale est approximativement (0, 0, 1)
        angle = PlaneGeometry.compute_angle_with_horizontal(plane)
        if angle < 5:
            print(f"[OK] Plan correctement orienté (angle: {angle:.2f}°)")
            return True
        else:
            print(f"[FAIL] Mauvaise orientation (angle: {angle:.2f}°)")
            return False
    else:
        print(f"[FAIL] Aucun plan détecté")
        return False


def run_collinear_points():
    """Test la gestion des points colinéaires."""
    print("\n" + "="*70)
    print("TEST GESTION POINTS COLINÉAIRES")
    print("="*70)

    detector = RANSACPlaneDetector()

    # Trois points colinéaires
    points = np.array([
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2]
    ])

    try:
        normal, d = detector.fit_plane(points)
        print(f"[FAIL] Erreur : devrait lever une exception pour des points colinéaires")
        return False
    except ValueError as e:
        print(f"[OK] Exception correctement levée : {e}")
        return True


def test_scientific_ransac():
    assert run_scientific_ransac()

def test_single_plane_detection():
    assert run_single_plane_detection()

def test_collinear_points():
    assert run_collinear_points()


if __name__ == "__main__":
    print("\n" + "="*70)
    print("SUITE DE TESTS SCIENTIFIQUES RANSAC-LiDAR")
    print("="*70)

    results = []

    # Test 1: Points colinéaires
    results.append(("Points colinéaires", run_collinear_points()))

    # Test 2: Plan unique
    results.append(("Plan unique", run_single_plane_detection()))

    # Test 3: Test scientifique complet
    results.append(("Test scientifique complet", run_scientific_ransac()))

    # Résumé final
    print("\n" + "="*70)
    print("RÉSUMÉ DES TESTS")
    print("="*70)

    for test_name, result in results:
        status = "[OK] RÉUSSI" if result else "[FAILED] ÉCHOUÉ"
        print(f"{test_name} : {status}")

    total = len(results)
    passed = sum(1 for _, r in results if r)

    print(f"\nTotal : {passed}/{total} tests réussis")

    if passed == total:
        print("\n[SUCCESS] TOUS LES TESTS SONT PASSÉS !")
    else:
        print(f"\n[WARNING]  {total - passed} test(s) échoué(s)")
