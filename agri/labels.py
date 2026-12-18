"""CropAndWeed Fine24 mapping, adapted from the official dataset definitions.
https://github.com/cropandweed/cropandweed-dataset/blob/main/cnw/utilities/datasets.py
"""
import numpy as np

GROUPS = [
    ("Maize", [1,2,3,4,5,6]), ("Sugar beet", [7,8,9,10,11,12]),
    ("Soy", [94]), ("Sunflower", [24]), ("Potato", [18]), ("Pea", [13]),
    ("Bean", [26,27]), ("Pumpkin", [15]),
    ("Grasses", [31,48,62,65,68,69,74,75,81,84,86]), ("Amaranth", [32]),
    ("Goosefoot", [29,33,37,49]), ("Knotweed", [30,44,66,87,89,91]),
    ("Corn spurry", [61]), ("Chickweed", [79]), ("Solanales", [34,41,52]),
    ("Potato weed", [35]), ("Chamomile", [36,78]), ("Thistle", [38,39,71,72,88]),
    ("Mercuries", [42]), ("Geranium", [45,70]),
    ("Crucifer", [47,51,54,58,60,80,83,96]), ("Poppy", [22,63,85]),
    ("Plantago", [56,57,64,77]), ("Labiate", [50,59,67,76]),
]
# The official Fine24 mapping leaves some raw IDs unmapped. Ignore them.
IGNORE = 255
N_CLASSES = 25  # 0 = soil, 1..24 = Fine24 groups
NAMES = ["Soil"] + [name for name, _ in GROUPS]
KINDS = ["background"] + ["crop"] * 8 + ["weed"] * 16
LUT = np.full(256, IGNORE, dtype=np.uint8)
LUT[0] = 0
for index, (_, raw_ids) in enumerate(GROUPS, 1):
    LUT[raw_ids] = index

def remap(raw):
    if raw.ndim != 2 or raw.dtype != np.uint8:
        raise ValueError("Expected a single-channel uint8 raw label mask")
    return LUT[raw]

