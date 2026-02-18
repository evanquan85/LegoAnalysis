import os
import pandas as pd

folder_path = r'C:\Users\VICON-OEM\Desktop\Lego Plug-in Gait Outputs'
window_size = 5

all_results = []

for file_name in os.listdir(folder_path):

    if file_name.endswith(".csv"):

        file_path = os.path.join(folder_path, file_name)

        print(f"Processing: {file_name}")

        # ---- Example: Extract participant + trial from filename ----
        # Assumes format like: Ali_BL.csv
        base_name = os.path.splitext(file_name)[0]
        participant_id, trial = base_name.split("_")

        IC_dict = {
            "Ali_BL": 482,
            "Ali_L1": 426,
            "Ali_L2": 512,
            "Ali_LS": 527,
            "Ali_LP": 484,
            "Alice_BL": 245,
            "Alice_L1": 251,
            "Alice_L2": 273,
            "Alice_LS": 202,
            "Alice_LP": 230,
            "Alyanna_BL": 249,
            "Alyanna_L1": 300,
            "Alyanna_L2": 218,
            "Alyanna_LS": 254,
            "Alyanna_LP": 266,
            "Ava_BL": 512,
            "Ava_L1": 362,
            "Ava_L2": 408,
            "Ava_LS": 430,
            "Ava_LP": 556,
            "Blake_BL": 596,
            "Blake_L1": 819,
            "Blake_L2": 565,
            "Blake_LS": 553,
            "Blake_LP": 548,
            "Brooke_BL": 370,
            "Brooke_L1": 359,
            "Brooke_L2": 234,
            "Brooke_LS": 275,
            "Brooke_LP": 247,
            "Caleigh_BL": 240,
            "Caleigh_L1": 279,
            "Caleigh_L2": 232,
            "Caleigh_LS": 275,
            "Caleigh_LP": 294,
            "Carhys_BL": 621,
            "Carhys_L1": 822,
            "Carhys_L2": 580,
            "Carhys_LS": 501,
            "Carhys_LP": 587,
            "Isabella_BL": 434,
            "Isabella_L1": 345,
            "Isabella_L2": 386,
            "Isabella_LS": 352,
            "Isabella_LP": 304,
            "Jasper_BL": 1213,
            "Jasper_L1": 935,
            "Jasper_L2": 970,
            "Jasper_LS": 762,
            "Jasper_LP": 869,
            "Makayla_BL": 310,
            "Makayla_L1": 531,
            "Makayla_L2": 545,
            "Makayla_LS": 477,
            "Makayla_LP": 525,
            "Marleigh_BL": 414,
            "Marleigh_L1": 235,
            "Marleigh_L2": 230,
            "Marleigh_LS": 245,
            "Marleigh_LP": 154,
            "Matthias_BL": 87,
            "Matthias_L1": 99,
            "Matthias_L2": 136,
            "Matthias_LS": 153,
            "Matthias_LP": 255,
            "Olivia_G": 254,
            "Olivia_G_L1": 165,
            "Olivia_G_L2": 241,
            "Olivia_G_LS": 173,
            "Olivia_G_LP": 180,
            "Ruby_BL": 199,
            "Ruby_L1": 287,
            "Ruby_L2": 253,
            "Ruby_LS": 285,
            "Ruby_LP": 416,
            "Selma_BL": 339,
            "Selma_L1": 261,
            "Selma_L2": 389,
            "Selma_LS": 456,
            "Selma_LP": 284,
            "Teiko_BL": 253,
            "Teiko_L1": 311,
            "Teiko_L2": 267,
            "Teiko_LS": 346,
            "Teiko_LP": 270,
            "Victoria_BL": 340,
            "Victoria_L1": 259,
            "Victoria_L2": 322,
            "Victoria_LS": 374,
            "Victoria_LP": 338
        }

        # ---- MANUAL IC INPUT (Replace with your actual method later) ----
        initial_contact = IC_dict[base_name]   # You can replace this per file if needed

        # --- Read header + data ---
        header_rows = pd.read_csv(file_path, nrows=5, header=None)
        data = pd.read_csv(file_path, skiprows=5, header=None)

        header_rows = header_rows.ffill(axis=1)

        # --- Flatten headers ---
        new_columns = []
        for col in range(header_rows.shape[1]):
            parts = [
                str(header_rows.iloc[row, col]).strip()
                for row in range(5)
                if str(header_rows.iloc[row, col]).strip() not in ["nan", ""]
            ]
            new_columns.append("_".join(parts))

        data.columns = new_columns

        # --- Drop unnecessary columns ---
        data = data.loc[:, ~data.columns.str.contains("Unnamed")]

        # --- Rename Frame ---
        data = data.rename(columns={'Model Outputs_100_Frame': 'Frame'})
        if 'Sub Frame' in data.columns:
            data = data.drop(columns=['Sub Frame'])

        # --- Select desired joint columns ---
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
                    if f"{joint}_{axis}" in col:
                        columns_mapping[col] = f"{joint}{axis}"

        cols_to_keep = ['Frame'] + list(columns_mapping.keys())
        data = data[cols_to_keep]
        data = data.rename(columns=columns_mapping)

        # --- Set Frame as index ---
        data['Frame'] = pd.to_numeric(data['Frame'])
        data = data.set_index('Frame')
        data = data.sort_index()

        # --- Extract ± window ---
        window = data.loc[initial_contact - window_size : initial_contact + window_size]
        mean_values = window.mean()

        # --- Store results ---
        result_dict = mean_values.to_dict()
        result_dict["Participant"] = participant_id
        result_dict["Trial"] = trial
        result_dict["IC_Frame"] = initial_contact

        all_results.append(result_dict)

# ---- Create summary DataFrame ----
summary_df = pd.DataFrame(all_results)

print("\nAll Participants Summary:")
print(summary_df)

# Optional: Save master file
summary_df.to_csv("IC_summary_results.csv", index=False)
