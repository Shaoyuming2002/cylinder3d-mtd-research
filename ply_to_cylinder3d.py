#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import argparse
import numpy as np

# --------- PLY scalar type mapping (binary_little_endian) ----------
PLY_TO_NP = {
    "char":   np.int8,
    "uchar":  np.uint8,
    "short":  np.int16,
    "ushort": np.uint16,
    "int":    np.int32,
    "uint":   np.uint32,
    "float":  np.float32,
    "double": np.float64,
}

def _read_ply_header(f):
    """
    Minimal PLY header parser for:
      - format binary_little_endian 1.0  OR ascii 1.0
      - single element 'vertex' with scalar properties
    Returns: (fmt, vertex_count, props[(name, ply_type)], header_bytes_len)
    """
    header_lines = []
    while True:
        line = f.readline()
        if not line:
            raise ValueError("Unexpected EOF while reading PLY header.")
        header_lines.append(line)
        if line.strip() == b"end_header":
            break

    header = b"".join(header_lines).decode("utf-8", errors="replace").splitlines()

    fmt = None
    vertex_count = None
    props = []
    in_vertex = False

    for line in header:
        s = line.strip()
        if s.startswith("format "):
            # format binary_little_endian 1.0
            fmt = s.split()[1]
        elif s.startswith("element "):
            parts = s.split()
            elem_name = parts[1]
            elem_count = int(parts[2])
            in_vertex = (elem_name == "vertex")
            if in_vertex:
                vertex_count = elem_count
        elif s.startswith("property ") and in_vertex:
            parts = s.split()
            # only scalar properties (no list)
            if parts[1] == "list":
                raise ValueError("This script does not support PLY list properties.")
            ply_type = parts[1]
            name = parts[2]
            props.append((name, ply_type))

    if fmt is None or vertex_count is None:
        raise ValueError("Failed to parse PLY header (format/vertex count missing).")

    header_len = sum(len(x) for x in header_lines)
    return fmt, vertex_count, props, header_len


def read_ply_vertices(ply_path: str) -> np.ndarray:
    """
    Reads PLY vertex data into a structured numpy array.
    Supports:
      - binary_little_endian 1.0
      - ascii 1.0 (basic)
    Requires: element vertex only and scalar properties.
    """
    with open(ply_path, "rb") as f:
        fmt, n, props, header_len = _read_ply_header(f)

        # Build numpy dtype for the vertex record
        dtype_fields = []
        for name, ply_type in props:
            if ply_type not in PLY_TO_NP:
                raise ValueError(f"Unsupported PLY type: {ply_type}")
            dtype_fields.append((name, PLY_TO_NP[ply_type]))

        v_dtype = np.dtype(dtype_fields)

        f.seek(header_len)

        if fmt == "binary_little_endian":
            data = np.fromfile(f, dtype=v_dtype, count=n)
            return data
        elif fmt == "ascii":
            # slow but simple ascii reader
            txt = f.read().decode("utf-8", errors="replace").strip().splitlines()
            if len(txt) < n:
                raise ValueError("ASCII PLY: fewer lines than vertex count.")
            arr = np.empty(n, dtype=v_dtype)
            for i in range(n):
                vals = txt[i].split()
                if len(vals) != len(props):
                    raise ValueError(f"ASCII PLY line {i} has wrong column count.")
                for (name, ply_type), v in zip(props, vals):
                    arr[name][i] = np.array(v, dtype=PLY_TO_NP[ply_type])
            return arr
        else:
            raise ValueError(f"Unsupported PLY format: {fmt}")


def write_bin(points_xyz_i: np.ndarray, out_bin: str):
    """
    points_xyz_i: (N,4) float32
    """
    os.makedirs(os.path.dirname(out_bin), exist_ok=True)
    points_xyz_i.astype(np.float32).tofile(out_bin)


def write_label(semantic: np.ndarray, instance: np.ndarray, out_label: str):
    """
    semantic: (N,) int/uint, will be cast to uint32 and masked to 16 bits
    instance: (N,) int/uint, will be cast to uint32 and masked to 16 bits
    label_u32 = (instance<<16) | semantic
    """
    os.makedirs(os.path.dirname(out_label), exist_ok=True)
    sem = semantic.astype(np.uint32) & np.uint32(0xFFFF)
    ins = instance.astype(np.uint32) & np.uint32(0xFFFF)
    packed = (ins << np.uint32(16)) | sem
    packed.astype(np.uint32).tofile(out_label)


def write_submission_ply(sensor_id: np.ndarray, semantic_label: np.ndarray, out_ply: str):
    """
    Writes a PLY with ONLY:
      - uint sensorId
      - uchar semanticLabel
    Binary little endian 1.0, element vertex N
    """
    os.makedirs(os.path.dirname(out_ply), exist_ok=True)

    sensor_id = sensor_id.astype(np.uint32)
    semantic_label = semantic_label.astype(np.uint8)

    n = sensor_id.shape[0]
    rec = np.empty(n, dtype=[("sensorId", np.uint32), ("semanticLabel", np.uint8)])
    rec["sensorId"] = sensor_id
    rec["semanticLabel"] = semantic_label

    header = "\n".join([
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        "property uint sensorId",
        "property uchar semanticLabel",
        "end_header\n"
    ])

    with open(out_ply, "wb") as f:
        f.write(header.encode("ascii"))
        rec.tofile(f)


def convert_one(ply_path: str, out_root: str, sensorid_source: str):
    v = read_ply_vertices(ply_path)

    required = ["x", "y", "z", "intensity", "semantic"]
    for k in required:
        if k not in v.dtype.names:
            raise KeyError(f"{ply_path}: missing required field '{k}'. Found: {v.dtype.names}")

    # instance is optional; if missing, use 0
    if "instance" in v.dtype.names:
        instance = v["instance"].astype(np.uint32)
    else:
        instance = np.zeros(v.shape[0], dtype=np.uint32)

    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    intensity = v["intensity"].astype(np.float32).reshape(-1, 1)
    pts4 = np.concatenate([xyz, intensity], axis=1)  # (N,4)

    semantic = v["semantic"].astype(np.uint32)

    # sensorId for “photo 3” ply:
    if sensorid_source == "index":
        sensor_id = np.arange(v.shape[0], dtype=np.uint32)
    elif sensorid_source == "device_id":
        if "device_id" not in v.dtype.names:
            raise KeyError(f"{ply_path}: sensorid_source=device_id but 'device_id' not found.")
        # device_id is float in your PLY; cast safely
        sensor_id = v["device_id"].astype(np.float32)
        sensor_id = np.round(sensor_id).astype(np.uint32)
    else:
        raise ValueError("sensorid_source must be 'index' or 'device_id'")

    stem = os.path.splitext(os.path.basename(ply_path))[0]

    out_bin   = os.path.join(out_root, "velodyne", f"{stem}.bin")
    out_label = os.path.join(out_root, "labels",   f"{stem}.label")
    out_ply   = os.path.join(out_root, "ply_out",  f"{stem}.ply")

    write_bin(pts4, out_bin)
    write_label(semantic, instance, out_label)
    write_submission_ply(sensor_id, semantic.astype(np.uint8), out_ply)

    return {
        "ply_in": ply_path,
        "bin": out_bin,
        "label": out_label,
        "ply_out": out_ply,
        "N": v.shape[0],
        "semantic_min": int(semantic.min()) if semantic.size else None,
        "semantic_max": int(semantic.max()) if semantic.size else None,
        "intensity_min": float(intensity.min()) if intensity.size else None,
        "intensity_max": float(intensity.max()) if intensity.size else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", type=str, default=None,
                    help="Path to one .ply file")
    ap.add_argument("--ply_dir", type=str, default=None,
                    help="Directory containing .ply files (convert all *.ply)")
    ap.add_argument("--out", type=str, required=True,
                    help="Output root folder")
    ap.add_argument("--sensorid_source", type=str, default="index",
                    choices=["index", "device_id"],
                    help="How to generate sensorId for the output PLY")
    args = ap.parse_args()

    if (args.ply is None) == (args.ply_dir is None):
        raise SystemExit("Specify exactly one of --ply or --ply_dir")

    ply_list = [args.ply] if args.ply else sorted(glob.glob(os.path.join(args.ply_dir, "*.ply")))
    if not ply_list:
        raise SystemExit("No .ply files found.")

    for p in ply_list:
        info = convert_one(p, args.out, args.sensorid_source)
        print(f"[OK] {os.path.basename(p)} -> N={info['N']}  "
              f"semantic[{info['semantic_min']},{info['semantic_max']}]  "
              f"intensity[{info['intensity_min']:.3f},{info['intensity_max']:.3f}]")
        print(f"     bin:   {info['bin']}")
        print(f"     label: {info['label']}")
        print(f"     ply:   {info['ply_out']}")


if __name__ == "__main__":
    main()
