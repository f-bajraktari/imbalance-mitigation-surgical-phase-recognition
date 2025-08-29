import pandas as pd

# Path to the pickle file
pickle_file = "/home/vega1/KF_TECNO/CR-Data-Augmentation-main/tecno/TeCNO-master_org_2_fps2/cholec80/dataframes/cholec_split_250px_25fps.pkl"  # Update with the correct path

# Load the DataFrame
df_raw = pd.read_pickle(pickle_file)

# Ensure the loaded object is a DataFrame
if isinstance(df_raw, pd.DataFrame):
    df = df_raw
else:
    raise TypeError("Loaded object is not a DataFrame")

# Inspect the structure
print("DataFrame Info:")
print(df.info())  # Overview of columns, data types, and non-null counts

print("\nDataFrame Head and Tail:")
print(df.head())  # First 5 rows of the DataFrame
print(df.tail())  # Last 5 rows of the DataFrame


# Check if specific indices exist
indices_to_check = [1983913, 900090]
existing_indices = [idx for idx in indices_to_check if idx in df.index]
print(f"Indices present in the DataFrame: {existing_indices}")

# # Remove existing indices
# df = df.drop(existing_indices, errors='ignore')
# print("\nUpdated DataFrame shape after index removal:", df.shape)

# Check for NaN values
print("\nNaN Values Per Column:")
print(df.isnull().sum())

# # Print all rows that contain NaN values
# nan_rows = df[df.isnull().any(axis=1)]
# if not nan_rows.empty:
#     print("\nRows containing NaN values:")
#     print(nan_rows)

#     # Print the previous row if it does not contain NaN values
#     print("\nPrevious rows without NaN values:")
#     for index in nan_rows.index:
#         prev_index = index - 1
#         if prev_index in df.index and not df.loc[prev_index].isnull().any():
#             print(df.loc[prev_index])

# # Ensure first column is numeric
# df.iloc[:, 0] = pd.to_numeric(df.iloc[:, 0], errors='coerce')

# # Find missing indices in the first column
# missing_indices = df.iloc[:, 0].diff() > 1
# missing_rows = df[missing_indices]
# if not missing_rows.empty:
#     print("\nRows with missing indices:")
#     for i in missing_rows.index:
#         print(df.loc[i - 1])
#         print(df.loc[i])


# Check overall shape
print(f"\nDataFrame shape: {df.shape}")

# # Optionally drop NaN rows
# print("\nDrop NaN rows from df")
# df = df.dropna()
# assert df.isnull().sum().sum() == 0, "DataFrame contains NaN elements"
# df = df.reset_index(drop=True)

# # Save cleaned DataFrame
# df.to_pickle(pickle_file)
# print(f"Cleaned DataFrame saved to {pickle_file}")


