import os
from pathlib import Path
from typing import List
import pandas as pd


def find_raw_score_only_paths(root_directory: str, setup_name: str) -> List[str]:
    raw_score_paths = []
    root_path = Path(root_directory)
    for path in root_path.rglob("*"):
        if (
            path.is_dir()
        ):  # this will create some false positives such as `rank_only` and `score_only` dirs but we will filter them out later
            if setup_name not in path.parts:
                continue
            if any(f.name.startswith("label0_instance_features_desc_order") for f in path.iterdir() if f.is_file()) or any(
                f.name.startswith("label1_instance_features_desc_order") for f in path.iterdir() if f.is_file()
            ):
                raw_score_paths.append(str(path))
    return raw_score_paths


if __name__ == "__main__":
    current_dir = "."
    setup_names = ["double_conflicting_setup", "mixed_setup", "double_conflicting_swap_setup", "mixed_swap_setup"]
    for setup_name in setup_names:
        paths_pathlib = find_raw_score_only_paths(root_directory=current_dir, setup_name=setup_name)
        with open(f"all_raw_score_only_paths_rq2_{setup_name}.txt", "w") as f:
            print("Processing setup:", setup_name, "with", len(paths_pathlib), "paths")
            for path in paths_pathlib:
                print(path)
                exclude_cols = [f"c1_score_{i}" for i in range(6, 11)] + [f"c2_score_{i}" for i in range(6, 11)]
                df1 = pd.read_csv(os.path.join(path, "label0_instance_features_desc_order.csv"))
                # df1 = df1.loc[:, [col for col in df1.columns if col not in exclude_cols]]
                df2 = pd.read_csv(os.path.join(path, "label1_instance_features_desc_order.csv"))
                # df2 = df2.loc[:, [col for col in df2.columns if col not in exclude_cols]]
                combined_df = pd.concat([df1, df2])
                combined_df = combined_df.sample(frac=1, random_state=42)
                combined_df.to_csv(os.path.join(path, "randomized.csv"), index=False)
                f.write(os.path.join(path, "randomized.csv") + "\n")
        print(f"Written paths to all_raw_score_only_paths_rq2_{setup_name}.txt")
        print()
