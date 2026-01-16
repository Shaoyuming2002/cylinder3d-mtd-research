# -*- coding:utf-8 -*-
# author: Xinge
# @file: pc_dataset.py

import os
import numpy as np
from torch.utils import data
import yaml
import pickle
from os.path import join

REGISTERED_PC_DATASET_CLASSES = {}


def register_dataset(cls, name=None):
    global REGISTERED_PC_DATASET_CLASSES
    if name is None:
        name = cls.__name__
    assert name not in REGISTERED_PC_DATASET_CLASSES, f"exist class: {REGISTERED_PC_DATASET_CLASSES}"
    REGISTERED_PC_DATASET_CLASSES[name] = cls
    return cls


def get_pc_model_class(name):
    global REGISTERED_PC_DATASET_CLASSES
    assert name in REGISTERED_PC_DATASET_CLASSES, f"available class: {REGISTERED_PC_DATASET_CLASSES}"
    return REGISTERED_PC_DATASET_CLASSES[name]


def absoluteFilePaths(directory):
    """Yield absolute file paths under directory (recursive)."""
    for dirpath, _, filenames in os.walk(directory):
        filenames.sort()
        for f in filenames:
            yield os.path.abspath(os.path.join(dirpath, f))


def list_files_by_ext(directory, ext_lower=".bin", recursive=True):
    """List files with given extension (case-insensitive)."""
    out = []
    if recursive:
        for p in absoluteFilePaths(directory):
            if os.path.splitext(p)[1].lower() == ext_lower:
                out.append(p)
    else:
        for fn in os.listdir(directory):
            p = os.path.join(directory, fn)
            if os.path.isfile(p) and os.path.splitext(fn)[1].lower() == ext_lower:
                out.append(os.path.abspath(p))
    out = sorted(set(out))
    return out


def _read_multicam_indices(multicam_txt_path):
    """
    multicam_timestamp.txt contains whitespace triples per line:
      index start_ts end_ts
    We only need the first token (index).
    """
    idx = []
    with open(multicam_txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            idx.append(line.split()[0])
    return idx


def _find_bin_case_insensitive(folder, stem_8):
    """Find {stem_8}.bin with any-case extension (non-recursive)."""
    for ext in ["bin", "BIN", "Bin", "bIn", "biN", "BIn", "bIN", "BiN"]:
        p = os.path.join(folder, f"{stem_8}.{ext}")
        if os.path.isfile(p):
            return os.path.abspath(p)
    # fallback: scan directory
    for fn in os.listdir(folder):
        base, ext = os.path.splitext(fn)
        if base == stem_8 and ext.lower() == ".bin":
            return os.path.abspath(os.path.join(folder, fn))
    return None


def _find_label_case_insensitive(folder, stem_8):
    """Find {stem_8}.label with any-case extension (non-recursive)."""
    for ext in ["label", "LABEL", "Label", "lAbel", "laBel", "labEl", "labeL"]:
        p = os.path.join(folder, f"{stem_8}.{ext}")
        if os.path.isfile(p):
            return os.path.abspath(p)
    for fn in os.listdir(folder):
        base, ext = os.path.splitext(fn)
        if base == stem_8 and ext.lower() == ".label":
            return os.path.abspath(os.path.join(folder, fn))
    return None


@register_dataset
class SemKITTI_demo(data.Dataset):
    """
    Supports:
      - SemKITTI .bin: float32, N x 4 (x,y,z,intensity)
      - AISG   .bin: float32, N x 5 (x,y,z,intensity,sensorId)

    If multicam_timestamp.txt exists in data_path:
      - ONLY bins listed there are loaded (by 8-digit stem, case-insensitive .bin extension)

    IMPORTANT FIXES vs original:
      - Do NOT pre-fill self.im_idx with *all* files under data_path (which can include non-.bin)
      - Avoid duplicating paths
      - In val mode, align labels strictly by stem (not by directory walk order)
      - Add sanity checks for empty/invalid reads and label/point count mismatch
    """

    def __init__(self, data_path, imageset='demo',
                 return_ref=True, label_mapping="dso_mapping.yaml", demo_label_path=None):
        with open(label_mapping, 'r') as stream:
            semkittiyaml = yaml.safe_load(stream)
        self.learning_map = semkittiyaml['learning_map']
        self.imageset = imageset
        self.return_ref = return_ref

        self.im_idx = []
        self.label_idx = []

        multicam_txt = os.path.join(data_path, 'multicam_timestamp.txt')
        use_multicam = os.path.isfile(multicam_txt)

        if use_multicam:
            indices = _read_multicam_indices(multicam_txt)
            for k in indices:
                stem = str(k).zfill(8)
                p = _find_bin_case_insensitive(data_path, stem)
                if p is not None:
                    self.im_idx.append(p)
        else:
            # fallback: process all .bin under data_path (recursive, but only .bin)
            self.im_idx = list_files_by_ext(data_path, ext_lower=".bin", recursive=True)

        # Deduplicate + sort
        self.im_idx = sorted(set(self.im_idx))

        # Optional: if you only expect bins in the root of data_path, you can switch recursive=False above.

        if self.imageset == 'val':
            if demo_label_path is None:
                raise ValueError("imageset='val' requires demo_label_path")

            # Align label files strictly by stem of each bin (robust for both multicam and non-multicam)
            for p in self.im_idx:
                stem = os.path.splitext(os.path.basename(p))[0].zfill(8)
                lab = _find_label_case_insensitive(demo_label_path, stem)
                if lab is None:
                    raise FileNotFoundError(f"Missing label for frame {stem} in {demo_label_path}")
                self.label_idx.append(lab)

        # Final sanity: ensure we didn't accidentally include non-bin
        self.im_idx = [p for p in self.im_idx if os.path.splitext(p)[1].lower() == ".bin"]
        if len(self.im_idx) == 0:
            raise FileNotFoundError(f"No .bin files found under: {data_path}")

    def __len__(self):
        return len(self.im_idx)

    def __getitem__(self, index):
        bin_path = self.im_idx[index]

        # Guard: ensure correct file type
        if os.path.splitext(bin_path)[1].lower() != ".bin":
            raise ValueError(f"Non-bin file in im_idx: {bin_path}")

        raw_data = np.fromfile(bin_path, dtype=np.float32)

        # Guard: empty read
        if raw_data.size == 0:
            raise ValueError(f"Empty bin file (0 floats): {bin_path}")
        
        pts = raw_data.reshape((-1, 4))
        xyz = pts[:, :3]
        intensity = pts[:, 3]
        sensor_id = np.full((pts.shape[0],), 71.0, dtype=np.float32)  # default if absent

        # Parse layout
        # if raw_data.size % 5 == 0:
        #     pts = raw_data.reshape((-1, 5))
        #     xyz = pts[:, :3]
        #     intensity = pts[:, 3]
        #     sensor_id = pts[:, 4]
        # elif raw_data.size % 4 == 0:
        #     pts = raw_data.reshape((-1, 4))
        #     xyz = pts[:, :3]
        #     intensity = pts[:, 3]
        #     sensor_id = np.full((pts.shape[0],), 71.0, dtype=np.float32)  # default if absent
        # else:
        #     # Provide better debug info
        #     candidates = [k for k in range(3, 17) if raw_data.size % k == 0]
        #     raise ValueError(
        #         f"Bad bin length {raw_data.size}: not divisible by 4 or 5.\n"
        #         f"Possible divisors (3..16): {candidates}\n"
        #         f"File: {bin_path}"
        #     )

        if self.imageset == 'demo':
            annotated_data = np.zeros((xyz.shape[0], 1), dtype=np.uint8)
        elif self.imageset == 'val':
            lab_path = self.label_idx[index]
            annotated_data = np.fromfile(lab_path, dtype=np.uint32).reshape((-1, 1))
            annotated_data = annotated_data & 0xFFFF  # delete high 16 digits binary
            annotated_data = np.vectorize(self.learning_map.__getitem__)(annotated_data)

            # Hard sanity: point/label length must match
            if annotated_data.shape[0] != xyz.shape[0]:
                stem = os.path.splitext(os.path.basename(bin_path))[0].zfill(8)
                raise ValueError(
                    f"Label/point count mismatch for frame {stem}:\n"
                    f"  pts={xyz.shape[0]} labels={annotated_data.shape[0]}\n"
                    f"  bin={bin_path}\n"
                    f"  label={lab_path}"
                )
        else:
            raise ValueError(f"Unsupported imageset: {self.imageset}")

        # IMPORTANT: keep the return format consistent with SemKITTI_sk.
        # - For Cylinder3D datasets, a 3-tuple (xyz, labels, sig) is interpreted as sig features as-is.
        # - A 4-tuple (xyz, labels, ref, stem) is treated as "ref" and gets divided by 255 in
        #   dataloader/dataset_semantickitti.py, which is NOT appropriate for LiDAR intensity.
        data_tuple = (xyz, annotated_data.astype(np.uint8))
        if self.return_ref:
            data_tuple += (intensity.astype(np.float32),)
        return data_tuple


@register_dataset
class SemKITTI_sk(data.Dataset):
    def __init__(self, data_path, imageset='train',
                 return_ref=False, label_mapping="dso_mapping.yaml", nusc=None):
        self.return_ref = return_ref
        with open(label_mapping, 'r') as stream:
            semkittiyaml = yaml.safe_load(stream)
        self.learning_map = semkittiyaml['learning_map']
        self.imageset = imageset
        if imageset == 'train':
            split = semkittiyaml['split']['train']
        elif imageset == 'val':
            split = semkittiyaml['split']['valid']
        elif imageset == 'test':
            split = semkittiyaml['split']['test']
        else:
            raise Exception('Split must be train/val/test')

        self.im_idx = []
        for i_folder in split:
            self.im_idx += absoluteFilePaths('/'.join([data_path, str(i_folder).zfill(2), 'velodyne']))

    def __len__(self):
        return len(self.im_idx)

    def __getitem__(self, index):
        raw_data = np.fromfile(self.im_idx[index], dtype=np.float32).reshape((-1, 4))
        if self.imageset == 'test':
            annotated_data = np.expand_dims(np.zeros_like(raw_data[:, 0], dtype=int), axis=1)
        else:
            annotated_data = np.fromfile(self.im_idx[index].replace('velodyne', 'labels')[:-3] + 'label',
                                         dtype=np.uint32).reshape((-1, 1))
            annotated_data = annotated_data & 0xFFFF  # delete high 16 digits binary
            annotated_data = np.vectorize(self.learning_map.__getitem__)(annotated_data)

        data_tuple = (raw_data[:, :3], annotated_data.astype(np.uint8))
        if self.return_ref:
            data_tuple += (raw_data[:, 3],)
        return data_tuple


@register_dataset
class SemKITTI_nusc(data.Dataset):
    def __init__(self, data_path, imageset='train',
                 return_ref=False, label_mapping="nuscenes.yaml", nusc=None):
        self.return_ref = return_ref

        with open(imageset, 'rb') as f:
            data = pickle.load(f)

        with open(label_mapping, 'r') as stream:
            nuscenesyaml = yaml.safe_load(stream)
        self.learning_map = nuscenesyaml['learning_map']

        self.nusc_infos = data['infos']
        self.data_path = data_path
        self.nusc = nusc

    def __len__(self):
        return len(self.nusc_infos)

    def __getitem__(self, index):
        info = self.nusc_infos[index]
        lidar_path = info['lidar_path'][16:]
        lidar_sd_token = self.nusc.get('sample', info['token'])['data']['LIDAR_TOP']
        lidarseg_labels_filename = os.path.join(self.nusc.dataroot,
                                                self.nusc.get('lidarseg', lidar_sd_token)['filename'])

        points_label = np.fromfile(lidarseg_labels_filename, dtype=np.uint8).reshape([-1, 1])
        points_label = np.vectorize(self.learning_map.__getitem__)(points_label)
        points = np.fromfile(os.path.join(self.data_path, lidar_path), dtype=np.float32, count=-1).reshape([-1, 4])

        data_tuple = (points[:, :3], points_label.astype(np.uint8))
        if self.return_ref:
            data_tuple += (points[:, 3],)
        # import pdb; pdb.set_trace()
        return data_tuple


def SemKITTI2train(label):
    if isinstance(label, list):
        return [SemKITTI2train_single(a) for a in label]
    else:
        return SemKITTI2train_single(label)


def SemKITTI2train_single(label):
    remove_ind = label == 0
    label -= 1
    label[remove_ind] = 255
    return label


@register_dataset
class SemKITTI_sk_multiscan(data.Dataset):
    def __init__(self, data_path, imageset='train', return_ref=False, label_mapping="semantic-kitti-multiscan.yaml"):
        self.return_ref = return_ref
        with open(label_mapping, 'r') as stream:
            semkittiyaml = yaml.safe_load(stream)
        self.learning_map = semkittiyaml['learning_map']
        self.imageset = imageset
        self.data_path = data_path
        if imageset == 'train':
            split = semkittiyaml['split']['train']
        elif imageset == 'val':
            split = semkittiyaml['split']['valid']
        elif imageset == 'test':
            split = semkittiyaml['split']['test']
        else:
            raise Exception('Split must be train/val/test')

        multiscan = 2  # additional two frames are fused with target-frame. Hence, 3 point clouds in total
        self.multiscan = multiscan
        self.im_idx = []

        self.calibrations = []
        self.times = []
        self.poses = []

        self.load_calib_poses()

        for i_folder in split:
            self.im_idx += absoluteFilePaths('/'.join([data_path, str(i_folder).zfill(2), 'velodyne']))

    def __len__(self):
        return len(self.im_idx)

    def load_calib_poses(self):
        """
        load calib poses and times.
        """
        self.calibrations = []
        self.times = []
        self.poses = []

        for seq in range(0, 22):
            seq_folder = join(self.data_path, str(seq).zfill(2))

            # Read Calib
            self.calibrations.append(self.parse_calibration(join(seq_folder, "calib.txt")))

            # Read times
            self.times.append(np.loadtxt(join(seq_folder, 'times.txt'), dtype=np.float32))

            # Read poses
            poses_f64 = self.parse_poses(join(seq_folder, 'poses.txt'), self.calibrations[-1])
            self.poses.append([pose.astype(np.float32) for pose in poses_f64])

    def parse_calibration(self, filename):
        """ read calibration file with given filename

        Returns
        -------
        dict
            Calibration matrices as 4x4 numpy arrays.
        """
        calib = {}

        calib_file = open(filename)
        for line in calib_file:
            key, content = line.strip().split(":")
            values = [float(v) for v in content.strip().split()]

            pose = np.zeros((4, 4))
            pose[0, 0:4] = values[0:4]
            pose[1, 0:4] = values[4:8]
            pose[2, 0:4] = values[8:12]
            pose[3, 3] = 1.0

            calib[key] = pose

        calib_file.close()
        return calib

    def parse_poses(self, filename, calibration):
        """ read poses file with per-scan poses from given filename

        Returns
        -------
        list
            list of poses as 4x4 numpy arrays.
        """
        file = open(filename)

        poses = []

        Tr = calibration["Tr"]
        Tr_inv = np.linalg.inv(Tr)

        for line in file:
            values = [float(v) for v in line.strip().split()]

            pose = np.zeros((4, 4))
            pose[0, 0:4] = values[0:4]
            pose[1, 0:4] = values[4:8]
            pose[2, 0:4] = values[8:12]
            pose[3, 3] = 1.0

            poses.append(np.matmul(Tr_inv, np.matmul(pose, Tr)))

        return poses

    def fuse_multi_scan(self, points, pose0, pose):
        hpoints = np.hstack((points[:, :3], np.ones_like(points[:, :1])))
        new_points = np.sum(np.expand_dims(hpoints, 2) * pose.T, axis=1)

        new_points = new_points[:, :3]
        new_coords = new_points - pose0[:3, 3]
        new_coords = np.sum(np.expand_dims(new_coords, 2) * pose0[:3, :3], axis=1)
        new_coords = np.hstack((new_coords, points[:, 3:]))

        return new_coords

    def __getitem__(self, index):
        raw_data = np.fromfile(self.im_idx[index], dtype=np.float32).reshape((-1, 4))
        origin_len = len(raw_data)
        if self.imageset == 'test':
            annotated_data = np.expand_dims(np.zeros_like(raw_data[:, 0], dtype=int), axis=1)
        else:
            annotated_data = np.fromfile(self.im_idx[index].replace('velodyne', 'labels')[:-3] + 'label',
                                         dtype=np.int32).reshape((-1, 1))
            annotated_data = annotated_data & 0xFFFF  # delete high 16 digits binary

        number_idx = int(self.im_idx[index][-10:-4])
        dir_idx = int(self.im_idx[index][-22:-20])

        pose0 = self.poses[dir_idx][number_idx]

        if number_idx - self.multiscan >= 0:
            for fuse_idx in range(self.multiscan):
                plus_idx = fuse_idx + 1

                pose = self.poses[dir_idx][number_idx - plus_idx]

                newpath2 = self.im_idx[index][:-10] + str(number_idx - plus_idx).zfill(6) + self.im_idx[index][-4:]
                raw_data2 = np.fromfile(newpath2, dtype=np.float32).reshape((-1, 4))

                if self.imageset == 'test':
                    annotated_data2 = np.expand_dims(np.zeros_like(raw_data2[:, 0], dtype=int), axis=1)
                else:
                    annotated_data2 = np.fromfile(newpath2.replace('velodyne', 'labels')[:-3] + 'label',
                                                  dtype=np.int32).reshape((-1, 1))
                    annotated_data2 = annotated_data2 & 0xFFFF  # delete high 16 digits binary

                raw_data2 = self.fuse_multi_scan(raw_data2, pose0, pose)

                if len(raw_data2) != 0:
                    raw_data = np.concatenate((raw_data, raw_data2), 0)
                    annotated_data = np.concatenate((annotated_data, annotated_data2), 0)

        annotated_data = np.vectorize(self.learning_map.__getitem__)(annotated_data)

        data_tuple = (raw_data[:, :3], annotated_data.astype(np.uint8))

        if self.return_ref:
            data_tuple += (raw_data[:, 3], origin_len)  # origin_len indicates the length of target-scan

        return data_tuple


# load Semantic KITTI class info
def get_SemKITTI_label_name(label_mapping):
    with open(label_mapping, 'r') as stream:
        semkittiyaml = yaml.safe_load(stream)
    SemKITTI_label_name = dict()
    for i in sorted(list(semkittiyaml['learning_map'].keys()))[::-1]:
        SemKITTI_label_name[semkittiyaml['learning_map'][i]] = semkittiyaml['labels'][i]
    return SemKITTI_label_name

def get_DSO_label_name(label_mapping):
    with open(label_mapping, 'r') as stream:
        dsoyaml = yaml.safe_load(stream)
    DSO_label_name = dict()
    for i in sorted(list(dsoyaml['learning_map'].keys()))[::-1]:
        val_ = dsoyaml['learning_map'][i]
        DSO_label_name[val_] = dsoyaml['labels'][i]
    return DSO_label_name


def get_nuScenes_label_name(label_mapping):
    with open(label_mapping, 'r') as stream:
        nuScenesyaml = yaml.safe_load(stream)
    nuScenes_label_name = dict()
    for i in sorted(list(nuScenesyaml['learning_map'].keys()))[::-1]:
        val_ = nuScenesyaml['learning_map'][i]
        nuScenes_label_name[val_] = nuScenesyaml['labels_16'][val_]
    return nuScenes_label_name
