import pandas as pd

# Path to the pickle file
pickle_file = "/home/imt/data/cholec80data_tecno_1fps/cholec80/dataframes/cholec_split_250px_1fps.pkl"  # Update the path accordingly

# Load the DataFrame
df_raw = pd.read_pickle(pickle_file)
if not isinstance(df_raw, pd.DataFrame):
    raise TypeError("Loaded object is not a DataFrame")

df = df_raw.copy()

# Select relevant columns
VIDEO_IDX_COL = "video_idx"
CLASS_COL = "class"
TIME_COL = "time"
df = df[[VIDEO_IDX_COL, CLASS_COL, TIME_COL]]

# Get the maximum time value per video_idx (last row per video_idx + 1)
frame_count_per_video = df.groupby(VIDEO_IDX_COL).last()[TIME_COL] + 1

# Count occurrences of each class
class_counts = df.groupby([VIDEO_IDX_COL, CLASS_COL]).size().unstack(fill_value=0)

# Ensure all class columns from 0 to 6 exist
for i in range(7):
    if i not in class_counts.columns:
        class_counts[i] = 0

# Ensure correct column order
class_counts = class_counts[[i for i in range(7)]]

# Calculate the max ratio of class occurrences within each video_idx in 1:X format
max_class_count = class_counts.max(axis=1)

# Find the smallest nonzero class count for each video
min_class_count = class_counts.replace(0, float('inf')).min(axis=1)
min_class_count[min_class_count == float('inf')] = 1  # Replace inf with 1 if all are zero

class_ratio_values = (max_class_count / min_class_count).round(2)
class_ratio = "1:" + class_ratio_values.astype(str)

# Merge the data into a final DataFrame
result_df = frame_count_per_video.to_frame(name="frame_count").join(class_counts)
result_df["class_ratio"] = class_ratio
result_df["class_ratio_value"] = class_ratio_values  # Temporary column for sorting
result_df.reset_index(inplace=True)

# Set column names
result_df.columns = ["video_idx", "frame_count", "class0", "class1", "class2", "class3", "class4", "class5", "class6", "class_ratio", "class_ratio_value"]

# Sort by class_ratio_value (ascending order)
result_df = result_df.sort_values(by="class_ratio_value").drop(columns=["class_ratio_value"])

# Insert an empty row after the first 40 data rows
first_40 = result_df.iloc[:40]
remaining = result_df.iloc[40:]

# Sort the remaining rows by ascending video_idx
remaining = remaining.sort_values(by="video_idx")

# Concatenate the data back together with an empty row
empty_row = pd.DataFrame([[''] * len(result_df.columns)], columns=result_df.columns)
final_df = pd.concat([first_40, empty_row, remaining], ignore_index=True)

# Save output to a .txt file
output_file = "/home/imt/data/cholec80data_tecno_1fps/dataframe-split/class_counts_per_video.txt"
final_df.to_csv(output_file, sep='\t', index=False)

print(f"Results saved in: {output_file}")
