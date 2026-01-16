# run_mtd_seg.py
import os
from pathlib import Path


def run_mtd_seg(input_dir: Path, output_dir: Path):
    """
    Task 4: read .bin from input_dir, write .ply to output_dir.
    """
    # Make sure output_dir exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # If your demo_folder.main() uses argparse, refactor it into a function like:
    # run_demo(config_path, demo_folder, save_folder, demo_label_folder)
    # For now, suppose we changed demo_folder.py to provide such a function.

    from demo_folder_ply_ps import run_demo  # you define this

    config_path = "./config/semantickitti.yaml"
    demo_folder = str(input_dir)      # where .bin files are
    save_folder = str(output_dir)     # where .ply files should go
    demo_label_folder = ""            # or path if you use labels for val

    run_demo(
        config_path=config_path,
        demo_folder=demo_folder,
        save_folder=save_folder,
        demo_label_folder=demo_label_folder,
    )
