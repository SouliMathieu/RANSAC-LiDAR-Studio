"""
Module Classification : Classification des plans détectés.

Ce module contient les fonctions pour classifier les plans en
horizontal, vertical ou incliné.
"""

import numpy as np
from typing import Literal
from src.ransac import Plane
from src.geometry import PlaneGeometry


class PlaneClassifier:
    """
    Classe pour classifier les plans selon leur orientation.
    """

    def __init__(self,
                 horizontal_threshold: float = 10.0,
                 vertical_threshold: float = 10.0):
        """
        Initialiser le classificateur.

        Args:
            horizontal_threshold: Seuil d'angle (en degrés) pour considérer un plan comme horizontal
            vertical_threshold: Seuil d'angle (en degrés) pour considérer un plan comme vertical
        """
        self.horizontal_threshold = horizontal_threshold
        self.vertical_threshold = vertical_threshold

    def classify(self, plane: Plane) -> Literal['horizontal', 'vertical', 'inclined']:
        """
        Classifier un plan selon son orientation.

        Args:
            plane: Objet Plane

        Returns:
            Type de plan : 'horizontal', 'vertical' ou 'inclined'
        """
        angle_with_horizontal = PlaneGeometry.compute_angle_with_horizontal(plane)

        if angle_with_horizontal <= self.horizontal_threshold:
            return 'horizontal'
        elif angle_with_horizontal >= (90 - self.vertical_threshold):
            return 'vertical'
        else:
            return 'inclined'

    def classify_multiple(self, planes: list) -> dict:
        """
        Classifier plusieurs plans.

        Args:
            planes: Liste d'objets Plane

        Returns:
            Dictionnaire avec les statistiques de classification
        """
        classifications = [self.classify(plane) for plane in planes]

        stats = {
            'horizontal': classifications.count('horizontal'),
            'vertical': classifications.count('vertical'),
            'inclined': classifications.count('inclined'),
            'total': len(planes),
            'classifications': classifications
        }

        return stats

    def get_classification_summary(self, planes: list) -> str:
        """
        Générer un résumé textuel de la classification.

        Args:
            planes: Liste d'objets Plane

        Returns:
            Chaîne de caractères décrivant la classification
        """
        stats = self.classify_multiple(planes)

        summary = f"""
Classification des plans détectés :
- Total : {stats['total']} plans
- Horizontaux : {stats['horizontal']} plans
- Verticaux : {stats['vertical']} plans
- Inclinés : {stats['inclined']} plans
        """.strip()

        return summary
