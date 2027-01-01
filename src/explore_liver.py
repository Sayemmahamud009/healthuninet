"""Explore the fatty liver .mat dataset structure. Version: v1

Run from the project root (healthuninet/) with the venv activated:
    python src/explore_liver.py

Loads data/liver/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat
and prints its keys, shapes and dtypes so we can build the audit/split.
Needs scipy:  pip install scipy
"""

import numpy as np
from scipy.io import loadmat

PATH = "data/liver/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat"


def describe(name, value, depth=0):
    pad = "  " * depth
    if isinstance(value, np.ndarray):
        print(f"{pad}{name}: ndarray shape={value.shape} dtype={value.dtype}")
        if value.dtype == object and value.size > 0 and depth < 3:
            describe(name + "[0]", value.flat[0], depth + 1)
        elif value.size <= 20:
            print(f"{pad}  values: {value}")
        elif np.issubdtype(value.dtype, np.number):
            print(f"{pad}  min={value.min()} max={value.max()} mean={value.mean():.2f}")
    else:
        print(f"{pad}{name}: {type(value).__name__} {value}")


def main():
    print("explore_liver v1")
    data = loadmat(PATH)
    for key, value in data.items():
        if key.startswith("__"):
            continue
        describe(key, value)


if __name__ == "__main__":
    main()
