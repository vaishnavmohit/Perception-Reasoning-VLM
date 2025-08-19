import pandas as pd
import os

def analyze_results(output_dir, neg_pattern='cat_1', pos_pattern='cat_2'):
    """
    Analyzes the results stored in results.xlsx and generates an analysis report.

    Args:
        output_dir (str): The directory where results.xlsx is located and where analysis_results.xlsx will be saved.
        neg_pattern (str): The pattern to identify negative samples (default: 'cat_1').
        pos_pattern (str): The pattern to identify positive samples (default: 'cat_2').
    """
    # Define file paths
    results_file = os.path.join(output_dir, "results.xlsx")
    analysis_results_file = os.path.join(output_dir, "analysis_results.xlsx")

    try:
        # Load the results from the Excel file
        df = pd.read_excel(results_file)

        # Add a column to indicate correctness
        df['is_correct'] = df['test_cat_label'] == df['test_category_identified']

        # Perform overall analysis
        total = len(df)
        total_correct = df['is_correct'].sum()
        total_incorrect = total - total_correct
        accuracy = total_correct / total * 100

        # Breakdown of incorrect and correct results
        incorrect_with_neg = df[~df['is_correct'] & df['test_id'].str.contains(neg_pattern)].shape[0]
        incorrect_with_pos = df[~df['is_correct'] & df['test_id'].str.contains(pos_pattern)].shape[0]
        correct_with_neg = df[df['is_correct'] & df['test_id'].str.contains(neg_pattern)].shape[0]
        correct_with_pos = df[df['is_correct'] & df['test_id'].str.contains(pos_pattern)].shape[0]

        # Additional analyses
        total_neg = df[df['test_id'].str.contains(neg_pattern)].shape[0]
        total_pos = df[df['test_id'].str.contains(pos_pattern)].shape[0]

        accuracy_neg = (correct_with_neg / total_neg * 100) if total_neg > 0 else 0
        accuracy_pos = (correct_with_pos / total_pos * 100) if total_pos > 0 else 0

        accuracy_by_concept = df.groupby('concept')['is_correct'].mean() * 100
        errors_by_concept = df[~df['is_correct']].groupby('concept').size()
        test_cat_label_distribution = df['test_cat_label'].value_counts()
        test_category_identified_distribution = df['test_category_identified'].value_counts()

        # Display the main analysis on the terminal
        print("\n=== Analysis Summary ===")
        print(f"Total Samples: {total}")
        print(f"Total Correct: {total_correct}")
        print(f"Total Incorrect: {total_incorrect}")
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"Accuracy for {neg_pattern} samples: {accuracy_neg:.2f}%")
        print(f"Accuracy for {pos_pattern} samples: {accuracy_pos:.2f}%")
        print("\n--- Pattern Breakdown ---")
        print(f"Incorrect with {neg_pattern}: {incorrect_with_neg}")
        print(f"Incorrect with {pos_pattern}: {incorrect_with_pos}")
        print(f"Correct with {neg_pattern}: {correct_with_neg}")
        print(f"Correct with {pos_pattern}: {correct_with_pos}")

        # Save results to an Excel file
        with pd.ExcelWriter(analysis_results_file) as writer:
            # Save individual analyses to separate sheets
            pd.DataFrame({'Metric': ['Total Samples', 'Total Correct', 'Total Incorrect', 'Accuracy (%)', 
                                    f'Accuracy ({neg_pattern} samples)', f'Accuracy ({pos_pattern} samples)'],
                        'Value': [total, total_correct, total_incorrect, accuracy, accuracy_neg, accuracy_pos]}).to_excel(writer, sheet_name='Summary', index=False)
            
            pd.DataFrame({'Test ID Pattern': [f'Incorrect with {neg_pattern}', f'Incorrect with {pos_pattern}', 
                                            f'Correct with {neg_pattern}', f'Correct with {pos_pattern}'],
                        'Count': [incorrect_with_neg, incorrect_with_pos, correct_with_neg, correct_with_pos]}).to_excel(writer, sheet_name='Pattern Breakdown', index=False)

            accuracy_by_concept.to_frame('Accuracy (%)').to_excel(writer, sheet_name='Accuracy By Concept')
            errors_by_concept.to_frame('Error Count').to_excel(writer, sheet_name='Errors By Concept')
            test_cat_label_distribution.to_frame('Count').to_excel(writer, sheet_name='Test Cat Label Distribution')
            test_category_identified_distribution.to_frame('Count').to_excel(writer, sheet_name='Category Identified Dist')
            
            # Save the detailed DataFrame
            df.to_excel(writer, sheet_name='Detailed Results', index=False)

        print(f"\nAnalysis completed and results saved to {analysis_results_file}")

    except Exception as e:
        print(f"Error analyzing results: {e}")
        raise

# Example Usage
output_directory = "$HOME/output/bongard_ow_single_llama32_vision_90b_1"
# neg_pattern = "cat_1" # "_neg_"  # Customize for your dataset
# pos_pattern = "cat_2" # "_pos_"
neg_pattern = "_neg_" # "_neg_"  # Customize for your dataset
pos_pattern = "_pos_" # "_pos_"
# neg_pattern = "cat_0" # "_neg_"  # Customize for your dataset
# pos_pattern = "cat_1" # "_pos_"
analyze_results(output_directory, neg_pattern, pos_pattern)