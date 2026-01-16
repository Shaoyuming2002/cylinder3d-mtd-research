# main.py
import sys
from pathlib import Path

from run_mtd_seg import run_mtd_seg  # you will create this

def dispatch(task: int, input_dir: str, output_dir: str):
    """
    Decide what to do for each task number.
    You’ll fill these according to challenge spec.
    """
    # Normalise paths to Path objects (optional but nice)
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if task == 1:
        # TODO: implement task 1
        # e.g. run_detection(input_path, output_path)
        pass

    elif task == 2:
        # Example: MTD 3D segmentation task
        pass

    elif task == 3:
        # TODO: implement task 3
        pass

    elif task == 4:
        # TODO: implement task 4
        run_mtd_seg(input_path, output_path)

    elif task == 5:
        # TODO: implement task 5
        pass

    else:
        # Unknown task – in practice you probably won't see this,
        # but it's safer to not crash.
        # You can log to stderr if you want.
        print(f"Unknown task: {task}", file=sys.stderr)


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        task = int(line)
        if task == -1:
            break  # evaluation script finished

        # next two lines: input_dir, output_dir
        input_dir = sys.stdin.readline().strip()
        output_dir = sys.stdin.readline().strip()

        dispatch(task, input_dir, output_dir)


if __name__ == "__main__":
    main()
