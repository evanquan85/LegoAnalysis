import pandas as pd

file_path = r'C:\Users\VICON-OEM\Desktop\Lego Plug-in Gait Outputs\Ali_BL.csv'

# --- Step 1: Read headers and data ---
header_rows = pd.read_csv(file_path, nrows=5, header=None)
data = pd.read_csv(file_path, skiprows=5, header=None)

# --- Step 2: Flatten headers ---
new_columns = []
for col in range(header_rows.shape[1]):
    parts = [str(header_rows.iloc[row, col]).strip() for row in range(5) if str(header_rows.iloc[row, col]).strip() not in ["nan",""]]
    new_columns.append("_".join(parts))

data.columns = new_columns

# --- Step 3: Drop unnecessary columns ---
data = data.loc[:, ~data.columns.str.contains("Unnamed")]

# --- Step 4: Rename Frame and drop Sub Frame ---
data = data.rename(columns={'Model Outputs_100_Frame': 'Frame'})
if 'Sub Frame' in data.columns:
    data = data.drop(columns=['Sub Frame'])

# --- Step 5: Build mapping dynamically ---

# Joints and what axes we want
joints = {
    'LAnkleAngles': ['X','Y'],
    'LKneeAngles': ['X'],
    'LHipAngles': ['X'],
    'RAnkleAngles': ['X','Y'],
    'RKneeAngles': ['X'],
    'RHipAngles': ['X'],
    'LAnkleMoment': ['X'],
    'RAnkleMoment': ['X']
}

columns_mapping = {}

for col in data.columns:
    for joint, axes in joints.items():
        for axis in axes:
            if f"{joint}_{axis}" in col or f"{joint}_{axis}_deg" in col or f"{joint}_{axis}_N.mm/kg" in col:
                # Map original column to simple name like LAnkleX
                columns_mapping[col] = f"{joint}{axis}"

# --- Step 6: Keep only Frame + mapped columns ---
cols_to_keep = ['Frame'] + list(columns_mapping.keys())
data = data[cols_to_keep]

# --- Step 7: Rename to clean names ---
data = data.rename(columns=columns_mapping)

# --- Step 8: Check result ---
print(data.head())
print(data.columns)
