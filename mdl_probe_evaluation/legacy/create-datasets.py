import os
from pathlib import Path
from typing import List
import pandas as pd


def find_raw_score_only_paths(root_directory: str) -> List[str]:
    raw_score_paths = []
    root_path = Path(root_directory)
    for path in root_path.rglob("*"):
        # modifications for irrelevant_setup, if you want to use conflicting setups, change the following if condition to "conflicting_setup"
        if "irrelevant_setup" not in path.parts:
            continue
        if (
            path.is_dir()
        ):  # this will create some false positives such as `rank_only` and `score_only` dirs but we will filter them out later
            if any(f.name.startswith("context_instance_features_desc_order") for f in path.iterdir() if f.is_file()) or any(
                f.name.startswith("memory_instance_features_desc_order") for f in path.iterdir() if f.is_file()
            ):
                raw_score_paths.append(str(path))
    return raw_score_paths


if __name__ == "__main__":
    current_dir = "."
    paths_pathlib = find_raw_score_only_paths(current_dir)
    with open("all_raw_score_only_paths_irrelevant_setup.txt", "w") as f:
        for path in paths_pathlib:
            print(path)
            df1 = pd.read_csv(os.path.join(path, "context_instance_features_desc_order.csv"))
            df2 = pd.read_csv(os.path.join(path, "memory_instance_features_desc_order.csv"))
            combined_df = pd.concat([df1, df2])
            combined_df = combined_df.sample(frac=1, random_state=42)
            combined_df.to_csv(os.path.join(path, "randomized.csv"), index=False)
            f.write(os.path.join(path, "randomized.csv") + "\n")
