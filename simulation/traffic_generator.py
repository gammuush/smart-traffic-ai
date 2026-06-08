"""
simulation/traffic_generator.py
-------------------------------
Generates traffic flows, routes, and XML files for SUMO simulation,
or procedural mock traffic for the Python fallback simulator.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional
import xml.etree.ElementTree as ET
from xml.dom import minidom

from utils.config import cfg


class TrafficGenerator:
    """
    Generates vehicle route files and flows for SUMO, or procedural
    traffic data for fallback modes.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        random.seed(seed)
        
        # Directions: North, South, East, West
        # Mappings: (source_junction, destination_junction)
        self.routes = {
            "N_S": ("N", "S"),
            "N_E": ("N", "E"),
            "N_W": ("N", "W"),
            "S_N": ("S", "N"),
            "S_E": ("S", "E"),
            "S_W": ("S", "W"),
            "E_W": ("E", "W"),
            "E_N": ("E", "N"),
            "E_S": ("E", "S"),
            "W_E": ("W", "E"),
            "W_N": ("W", "N"),
            "W_S": ("W", "S")
        }

    def get_spawn_probabilities(self, density: str) -> Dict[str, float]:
        """Returns flow probability per step for each direction based on density profile."""
        if density == "low":
            return {"NS": 0.05, "EW": 0.05, "left_turn": 0.02}
        elif density == "high":
            return {"NS": 0.20, "EW": 0.20, "left_turn": 0.08}
        elif density == "rush_hour":
            # Asymmetrical rush hour: high NS flow, medium EW
            return {"NS": 0.35, "EW": 0.12, "left_turn": 0.10}
        else:  # medium / default
            return {"NS": 0.12, "EW": 0.12, "left_turn": 0.05}

    def generate_route_file(
        self,
        output_path: Path,
        max_steps: int = 5400,
        density: str = "medium"
    ) -> None:
        """
        Generates a standard SUMO route file (.rou.xml) with randomized traffic.
        Writes to the designated path.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        probs = self.get_spawn_probabilities(density)

        root = ET.Element("routes")
        
        # Vehicle types
        # Standard passenger car
        ET.SubElement(
            root, "vType",
            id="car",
            accel="2.6",
            decel="4.5",
            sigma="0.5",
            length="5.0",
            minGap="2.5",
            maxSpeed="13.89",  # 50 km/h
            guiShape="passenger"
        )
        
        # Emergency vehicle (high acceleration, obeys custom rules where possible)
        ET.SubElement(
            root, "vType",
            id="emergency",
            accel="4.0",
            decel="6.0",
            sigma="0.2",
            length="6.5",
            minGap="1.5",
            maxSpeed="22.22",  # 80 km/h
            guiShape="emergency",
            color="1,0,0"  # Red
        )

        # Route definitions corresponding to lanes
        # Edge IDs must match networks: e.g. from North to Center is N2C, Center to South is C2S
        for route_id, (src, dest) in self.routes.items():
            ET.SubElement(
                root, "route",
                id=route_id,
                edges=f"{src}2C C2{dest}"
            )

        # Vehicle emission generation
        car_counter = 0
        emergency_counter = 0

        for step in range(max_steps):
            # Check if standard cars spawn
            # North-South flow
            if random.random() < probs["NS"]:
                route = random.choice(["N_S", "S_N"])
                ET.SubElement(
                    root, "vehicle",
                    id=f"car_ns_{car_counter}",
                    type="car",
                    route=route,
                    depart=str(step),
                    departSpeed="max"
                )
                car_counter += 1

            # East-West flow
            if random.random() < probs["EW"]:
                route = random.choice(["E_W", "W_E"])
                ET.SubElement(
                    root, "vehicle",
                    id=f"car_ew_{car_counter}",
                    type="car",
                    route=route,
                    depart=str(step),
                    departSpeed="max"
                )
                car_counter += 1

            # Left turns (which cross flow and usually cause backups)
            if random.random() < probs["left_turn"]:
                route = random.choice(["N_E", "S_W", "E_N", "W_S"])
                ET.SubElement(
                    root, "vehicle",
                    id=f"car_lt_{car_counter}",
                    type="car",
                    route=route,
                    depart=str(step),
                    departSpeed="max"
                )
                car_counter += 1

            # Dynamic Emergency vehicles priority check: rare spawn rate
            if random.random() < 0.005:  # 0.5% chance per step
                route = random.choice(list(self.routes.keys()))
                ET.SubElement(
                    root, "vehicle",
                    id=f"emergency_{emergency_counter}",
                    type="emergency",
                    route=route,
                    depart=str(step),
                    departSpeed="max"
                )
                emergency_counter += 1

        # Format and write XML
        xml_str = ET.tostring(root, encoding="utf-8")
        parsed = minidom.parseString(xml_str)
        pretty_xml = parsed.toprettyxml(indent="  ")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(pretty_xml)
