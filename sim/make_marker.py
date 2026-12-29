#!/usr/bin/env python3
"""Draw the landing pad's texture: ArUco marker 7 with the white border it needs."""
from pathlib import Path

import cv2
import numpy as np

SIDE = 600             # pixels across the black square: 100 per cell, 6 cells
BORDER = SIDE // 6     # one cell of white all round, so the picture is 4/3 of the marker

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
marker = cv2.aruco.generateImageMarker(dictionary, 7, SIDE)
picture = np.pad(marker, BORDER, constant_values=255)
cv2.imwrite(str(Path(__file__).parent / 'models/landing_pad/marker.png'), picture)
