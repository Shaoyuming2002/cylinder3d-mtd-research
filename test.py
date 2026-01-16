import os
import glob
import numpy as np
from collections import Counter

ID_TO_NAME = {
    1: "Person",
    2: "Rider",
    3: "Car",
    4: "Truck",
    5: "Bus",
    6: "Motorcycle",
    7: "Bicycle",
    8: "Paved Road",
    9: "Unpaved Road",
    10: "Sidewalk",
    11: "Building",
    12: "Window",
    13: "Perimeter Barrier",
    14: "Other Barrier",
    15: "Overhead Bridge",
    16: "Gate",
    17: "Stop",
    18: "Pole-like Object",
    19: "Traffic Sign",
    20: "Traffic Cone",
    21: "Drain",
    22: "Terrain",
    23: "Trunks",
    24: "Vegetation",
    27: "Obscurant",
    28: "Others",
    29: "Sky",
    30: "Water Body",
    255: "Unlabeled",
}

def analyze_sequence_labels(seq_label_dir):
    label_files = sorted(glob.glob(os.path.join(seq_label_dir, "*.label")))
    assert len(label_files) > 0, f"No label files found in {seq_label_dir}"

    counter = Counter()
    total_points = 0

    for f in label_files:
        labels = np.fromfile(f, dtype=np.uint32)
        labels = labels & 0xFFFF
        counter.update(labels.tolist())
        total_points += labels.shape[0]

    stats = []
    for cls_id, cnt in counter.items():
        prob = cnt / total_points
        cls_name = ID_TO_NAME.get(cls_id, "Unknown")
        stats.append((cls_id, cls_name, cnt, prob))

    # 🔑 核心修改：按 ID 从小到大排序
    stats.sort(key=lambda x: x[0])

    print(f"\nSequence label statistics: {seq_label_dir}")
    print(f"Total points: {total_points:,}")
    print("-" * 80)
    print(f"{'ID':>4} | {'Class':<22} | {'Count':>12} | {'Probability':>12}")
    print("-" * 80)

    for cls_id, cls_name, cnt, prob in stats:
        print(f"{cls_id:>4} | {cls_name:<22} | {cnt:>12,} | {prob:>11.6f}")

    return stats


if __name__ == "__main__":
    seq = "10"
    label_dir = f"/mnt/data/yuming/Cylinder3D/sequences/{seq}/labels"
    analyze_sequence_labels(label_dir)



