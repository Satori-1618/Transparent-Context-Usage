import re
import pandas as pd
import argparse

argparser = argparse.ArgumentParser(description="Process output file to extract metrics.")
argparser.add_argument("--input_file", type=str, required=True, help="Path to the input text file")
argparser.add_argument("--output_file", type=str, default=None, help="Path to the output CSV file")
args = argparser.parse_args()

lines = open(args.input_file).readlines()
data = []
current_context = None

pattern = re.compile(r"([^/]+)/[^/]+/([^/]+)/([^/]+)/[^/]+\.csv")

for line in lines:
    line = line.strip()
    if not line:
        continue
    line = line.replace("raw_score_only/", "")  # sanitization for GPT
    # Match file path pattern
    match = pattern.match(line)
    if match:
        dataset, model, method = match.groups()
        current_context = {"dataset": dataset, "model": model, "method": method, "metrics": {}}
        continue

    # If we are inside a context, collect 4 lines as metrics
    if current_context and len(current_context["metrics"]) < 4:
        if ":" in line:
            metric_name, value = line.split(":", 1)
            current_context["metrics"][metric_name.strip()] = value.strip()
        else:
            # fallback in case line doesn't have a colon
            current_context["metrics"][f"metric{len(current_context['metrics'])+1}"] = line
        if len(current_context["metrics"]) == 4:
            data.append(current_context)
            current_context = None

# Now normalize into rows with metric names as headers
all_metric_names = set()
for entry in data:
    all_metric_names.update(entry["metrics"].keys())

rows = []
for entry in data:
    row = {"dataset": entry["dataset"], "model": entry["model"], "method": entry["method"]}
    for m in all_metric_names:
        row[m] = entry["metrics"].get(m, "")
    rows.append(row)

df = pd.DataFrame(rows)
print(list(df.columns))
method_order = pd.CategoricalDtype(categories=["abl", "grad", "attn", "mi"], ordered=True)
model_order = pd.CategoricalDtype(
    categories=["gpt2_xl", "pythia_2.8b", "qwen2.5_3b", "pythia_6.9b", "qwen2.5_7b"],
    ordered=True,
)
dataset_order = pd.CategoricalDtype(
    categories=["world_capital", "counterfact", "fakepedia", "conflictqa"],
    ordered=True,
)
df_fixed = df.copy()
df_fixed["method"] = df_fixed["method"].astype(method_order)
df_fixed["model"] = df_fixed["model"].astype(model_order)
df_fixed["dataset"] = df_fixed["dataset"].astype(dataset_order)
df_fixed_sorted = df_fixed.sort_values(by=["dataset", "model", "method"])


if args.output_file is None:
    args.output_file = args.input_file.rsplit(".", 1)[0] + ".csv"
df_fixed_sorted.to_csv(args.output_file, index=False)
print(f"Extracted data saved to {args.output_file}")
