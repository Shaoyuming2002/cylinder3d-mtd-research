import numpy as np

def read_semkitti_label(path):
    lbl = np.fromfile(path, dtype=np.uint32)
    sem = lbl & 0xFFFF  # 低16位是语义ID
    return sem

sem = read_semkitti_label("/mnt/data/yuming/Cylinder3D/dataset/semanticKITTI/dataset/sequences/00/labels/000001.label")
ids, cnt = np.unique(sem, return_counts=True)
pairs = list(zip(ids.tolist(), cnt.tolist()))[:30]
print("unique IDs in file (前30个):", pairs)
