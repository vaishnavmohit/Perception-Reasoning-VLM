import pandas as pd

# Define the path to your Excel file
# model = 'gemini-2.0-flash-exp'
# $HOME/output_winoground/gemini_activity/qwen2.5:14b/scores_winoground.xlsx
model = 'phi4' # 'gpt-4o-2024-08-06' 
excel_file_path = f'$HOME/output_winoground/gemini_activity/{model}/scores_winoground.xlsx'
# '$HOME/output_winoground/gpt_activity/gpt-4o-2024-08-06/scores_winoground.xlsx'

# Define the columns you want to analyze
columns_of_interest = ['text_score', 'image_score', 'group_score']

try:
    # Read the Excel file into a pandas DataFrame
    df = pd.read_excel(excel_file_path)

    print(f"Successfully loaded '{excel_file_path}'.\n")

    # Calculate and print accuracy for each specified column
    for column_name in columns_of_interest:
        if column_name in df.columns:
            # Check if the column contains numeric data
            if pd.api.types.is_numeric_dtype(df[column_name]):
                # Drop rows where the score is missing (NaN) for accurate count
                valid_scores = df[column_name].dropna()
                total_count = len(valid_scores)

                if total_count > 0:
                    # Count how many scores are equal to 1 (assuming 1 means correct)
                    correct_count = (valid_scores == 1).sum()

                    # Calculate the accuracy percentage
                    accuracy = (correct_count / total_count) * 100
                    print(f"Accuracy for '{column_name}': {accuracy:.2f}% ({correct_count}/{total_count})")
                else:
                    print(f"Column '{column_name}' contains no valid scores to calculate accuracy.")
            else:
                print(f"Warning: Column '{column_name}' is not numeric. Cannot calculate accuracy based on '1's.")
        else:
            print(f"Error: Column '{column_name}' not found in the Excel file.")

except FileNotFoundError:
    print(f"Error: The file '{excel_file_path}' was not found. Please make sure it's in the correct directory.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")

