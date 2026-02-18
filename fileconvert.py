import os
import re
import pandas as pd


# =========================
# SETTINGS
# =========================
folder_path = r'/Users/evanquan/Desktop/Lego Plug-in Gait Outputs'
file_name = "Marleigh_BL.csv"   # <- change this one at a time
window_size = 5
header_lines = 5           # how many header rows to use for flattening

# =========================
# IC DICTIONARY
# =========================
IC_dict = {
    "Ali_BL": 482, "Ali_L1": 426, "Ali_L2": 512, "Ali_LS": 527, "Ali_LP": 484,
    "Alice_BL": 245, "Alice_L1": 251, "Alice_L2": 273, "Alice_LS": 202, "Alice_LP": 230,
    "Alyanna_BL": 249, "Alyanna_L1": 300, "Alyanna_L2": 218, "Alyanna_LS": 254, "Alyanna_LP": 266,
    "Ava_BL": 512, "Ava_L1": 362, "Ava_L2": 408, "Ava_LS": 430, "Ava_LP": 556,
    "Blake_BL": 596, "Blake_L1": 819, "Blake_L2": 565, "Blake_LS": 553, "Blake_LP": 548,
    "Brooke_BL": 370, "Brooke_L1": 359, "Brooke_L2": 234, "Brooke_LS": 275, "Brooke_LP": 247,
    "Caleigh_BL": 240, "Caleigh_L1": 279, "Caleigh_L2": 232, "Caleigh_LS": 275, "Caleigh_LP": 294,
    "Carhys_BL": 621, "Carhys_L1": 822, "Carhys_L2": 580, "Carhys_LS": 501, "Carhys_LP": 587,
    "Isabella_BL": 434, "Isabella_L1": 345, "Isabella_L2": 386, "Isabella_LS": 352, "Isabella_LP": 304,
    "Jasper_BL": 1213, "Jasper_L1": 935, "Jasper_L2": 970, "Jasper_LS": 762, "Jasper_LP": 869,
    "Makayla_BL": 310, "Makayla_L1": 531, "Makayla_L2": 545, "Makayla_LS": 477, "Makayla_LP": 525,
    "Marleigh_BL": 414, "Marleigh_L1": 235, "Marleigh_L2": 230, "Marleigh_LS": 245, "Marleigh_LP": 154,
    "Matthias_BL": 87, "Matthias_L1": 99, "Matthias_L2": 136, "Matthias_LS": 153, "Matthias_LP": 255,
    "Olivia_G_BL": 254, "Olivia_G_L1": 165, "Olivia_G_L2": 241, "Olivia_G_LS": 173, "Olivia_G_LP": 180,
    "Ruby_BL": 199, "Ruby_L1": 287, "Ruby_L2": 253, "Ruby_LS": 285, "Ruby_LP": 416,
    "Selma_BL": 339, "Selma_L1": 261, "Selma_L2": 389, "Selma_LS": 456, "Selma_LP": 284,
    "Teiko_BL": 253, "Teiko_L1": 311, "Teiko_L2": 267, "Teiko_LS": 346, "Teiko_LP": 270,
    "Victoria_BL": 340, "Victoria_L1": 259, "Victoria_L2": 322, "Victoria_LS": 374, "Victoria_LP": 338
}

# =========================
# JOINTS TO EXTRACT
# =========================
joints = {
    "LAnkleAngles": ["X", "Y"],
    "LKneeAngles": ["X"],
    "LHipAngles": ["X"],
    "RAnkleAngles": ["X", "Y"],
    "RKneeAngles": ["X"],
    "RHipAngles": ["X"],
    "LAnkleMoment": ["X"],
    "RAnkleMoment": ["X"],
}

# =========================
# ROBUST FILE READER (no pandas parsing for header)
# =========================

_data_row_pattern = re.compile(r'^\s*"?\d+(\.\d+)?"?\s*,\s*"?\d+(\.\d+)?"?\s*,')

def read_lines(file_path: str) -> list[str]:
    with open(file_path, "r", errors="ignore") as f:
        return [line.rstrip("\n\r") for line in f]

def find_data_start_row(lines: list[str], max_scan: int = 220) -> int:
    """
    Finds the first TRUE numeric data row by requiring:
      Frame,SubFrame,...  -> two numeric leading cells
    This avoids catching the metadata line "100".
    """
    for i, line in enumerate(lines[:max_scan]):
        if _data_row_pattern.match(line):
            return i
    raise ValueError("Could not find numeric data start row (Frame,SubFrame,...) in first 200 lines.")

def rows_to_dataframe(rows: list[list[str]]) -> pd.DataFrame:
    """Pads ragged rows so we always get a rectangular DataFrame."""
    max_len = max((len(r) for r in rows), default=0)
    padded = [r + [""] * (max_len - len(r)) for r in rows]
    return pd.DataFrame(padded)

def read_vicon_csv_robust(file_path: str, header_lines: int = 5):
    lines = read_lines(file_path)
    data_start = find_data_start_row(lines)

    # Split ALL pre-data lines by commas (ragged allowed)
    pre_rows = [ln.split(",") for ln in lines[:data_start]]
    pre_df = rows_to_dataframe(pre_rows).astype(str)

    # Keep only "wide" rows (more than 1 non-empty cell) so we ignore single-field metadata lines
    nonempty_counts = (pre_df != "").sum(axis=1)
    wide_df = pre_df.loc[nonempty_counts > 1]

    if wide_df.shape[0] < header_lines:
        # If there are fewer than expected header lines, just use what exists
        header_df = wide_df.copy()
    else:
        header_df = wide_df.tail(header_lines).copy()

    header_df = header_df.reset_index(drop=True)

    # Split data rows
    data_rows = [ln.split(",") for ln in lines[data_start:]]
    data_df = rows_to_dataframe(data_rows)

    return header_df, data_df, data_start

# =========================
# PROCESS SINGLE FILE
# =========================
file_path = os.path.join(folder_path, file_name)
print(f"\nProcessing: {file_name}")

# Normalize base name for IC lookup (handles "Olivia G_L1.csv")
base_name = os.path.splitext(file_name)[0].strip().replace(" ", "_")
participant_id, trial = base_name.rsplit("_", 1)

initial_contact = IC_dict.get(base_name)
if initial_contact is None:
    raise ValueError(f"IC not found in IC_dict for '{base_name}' (check filename spacing/underscores).")

# --- Read CSV robustly ---
header_rows, data, data_start = read_vicon_csv_robust(file_path, header_lines=header_lines)
print(f"Detected data start line: {data_start+1} (1-indexed), header rows used: {header_rows.shape[0]}")

# --- Forward fill header rows (across columns) ---
header_rows = header_rows.replace("", pd.NA).ffill(axis=1).fillna("")

# --- Flatten headers ---
new_columns = []
for col in range(header_rows.shape[1]):
    parts = []
    for row in range(header_rows.shape[0]):
        val = str(header_rows.iat[row, col]).strip()
        if val and val.lower() != "nan":
            parts.append(val)
    new_columns.append("_".join(parts) if parts else f"col_{col}")

# --- Ensure column count matches data ---
# If data has more columns than headers, extend; if fewer, trim
if data.shape[1] > len(new_columns):
    extra = [f"extra_{i}" for i in range(len(new_columns), data.shape[1])]
    new_columns = new_columns + extra
elif data.shape[1] < len(new_columns):
    new_columns = new_columns[:data.shape[1]]

data.columns = new_columns

# --- Drop columns that are completely empty ---
data = data.loc[:, (data != "").any(axis=0)]

# --- Find Frame column robustly ---
# Prefer exact match of a header token ending in "_Frame" or containing "Frame"
frame_candidates = [c for c in data.columns if c.endswith("_Frame") or c == "Frame" or "Frame" in c]
if not frame_candidates:
    raise ValueError(f"No Frame column found. First 15 cols: {list(data.columns)[:15]}")
frame_col = frame_candidates[0]
data = data.rename(columns={frame_col: "Frame"})

# --- Drop subframe columns if present ---
sub_cols = [c for c in data.columns if "Sub Frame" in c or c.endswith("_Sub Frame")]
if sub_cols:
    data = data.drop(columns=sub_cols)

# --- Map joint columns ---
columns_mapping = {}
for col in data.columns:
    for joint, axes in joints.items():
        for axis in axes:
            # match things like "...LAnkleAngles_X..." anywhere in col name
            if f"{joint}_{axis}" in col:
                columns_mapping[col] = f"{joint}{axis}"

if not columns_mapping:
    raise ValueError(
        "No joint columns matched your mapping. "
        "Print data.columns and confirm the header contains LAnkleAngles_X etc."
    )

cols_to_keep = ["Frame"] + list(columns_mapping.keys())
data = data[cols_to_keep].rename(columns=columns_mapping)

# --- Convert to numeric ---
data["Frame"] = pd.to_numeric(data["Frame"], errors="coerce")
for col in data.columns:
    if col != "Frame":
        data[col] = pd.to_numeric(data[col], errors="coerce")

data = data.dropna(subset=["Frame"])
data["Frame"] = data["Frame"].astype(int)
data = data.set_index("Frame").sort_index()

# --- Window + mean ---
window = data.loc[initial_contact - window_size : initial_contact + window_size]
if window.empty:
    raise ValueError(
        f"Window empty. IC={initial_contact}, data frame range={data.index.min()}..{data.index.max()}"
    )

print("\nWindow Data:")
print(window)

mean_values = window.mean(numeric_only=True)

# --- Output dict ---
result = mean_values.to_dict()
result["Participant"] = participant_id
result["Trial"] = trial
result["IC_Frame"] = initial_contact
result["File"] = file_name

# --- Save/append ---
output_path = os.path.join(folder_path, "IC_summary_results.csv")
df_out = pd.DataFrame([result])

if os.path.exists(output_path):
    df_out.to_csv(output_path, mode="a", header=False, index=False)
else:
    df_out.to_csv(output_path, index=False)

print("\nMean Results:")
print(df_out)
print(f"\nSaved to: {output_path}")
