import pandas as pd
import os
from glob import glob

def analyze_all_results(base_dir):
    """
    Analyzes all results across variants and models, keeping multi and multi_test separate.
    
    Args:
        base_dir (str): Base directory containing all experiment results
    """
    # Define all variants and model patterns
    variants = ['sosa', 'soua', 'uosa', 'uoua']
    experiment_types = ['single', 'multi', 'multi_test']  # Explicitly separate multi and multi_test
    model_families = ["gemini_2_flash_exp", "gpt4o", "pixtral-12b-2409"]
    
    # Initialize results storage
    all_results = []
    
    # Process each variant
    for variant in variants:
        variant_dir = os.path.join(base_dir, variant)
        
        # Process each experiment type and model family
        for exp_type in experiment_types:
            for model_family in model_families:
                # Find matching directories
                pattern = os.path.join(variant_dir, f"{exp_type}_{model_family}")
                exp_dirs = glob(pattern)
                
                for exp_dir in exp_dirs:
                    results_file = os.path.join(exp_dir, "results.xlsx")
                    
                    if os.path.exists(results_file):
                        try:
                            # Analyze this experiment's results
                            df = pd.read_excel(results_file)
                            
                            # Calculate metrics
                            total = len(df)
                            accuracy = (df['test_cat_label'] == df['test_category_identified']).mean() * 100
                            
                            # Extract model details from path
                            model_name = os.path.basename(exp_dir)
                            
                            # Store results
                            all_results.append({
                                'Variant': variant,
                                'Experiment Type': exp_type,  # Now explicitly tracks multi vs multi_test
                                'Model Family': model_family,
                                'Model Name': model_name,
                                'Total Samples': total,
                                'Accuracy (%)': accuracy,
                                'Results Path': exp_dir
                            })
                            
                        except Exception as e:
                            print(f"Error processing {results_file}: {str(e)}")
    
    # Convert to DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Generate pivot tables with proper separation
    pivot_accuracy = results_df.pivot_table(
        index=['Model Family', 'Experiment Type'],  # Now includes Experiment Type
        columns='Variant',
        values='Accuracy (%)',
        aggfunc='mean'
    )
    
    pivot_counts = results_df.pivot_table(
        index=['Model Family', 'Experiment Type'],
        columns='Variant',
        values='Total Samples',
        aggfunc='sum'
    )
    
    # Save consolidated report
    output_file = os.path.join(base_dir, "consolidated_analysis_separated.xlsx")
    with pd.ExcelWriter(output_file) as writer:
        results_df.to_excel(writer, sheet_name='All Results', index=False)
        pivot_accuracy.to_excel(writer, sheet_name='Accuracy Comparison')
        pivot_counts.to_excel(writer, sheet_name='Sample Counts')
        
        # Add formatted summary with proper separation
        summary_df = results_df.groupby(
            ['Model Family', 'Experiment Type', 'Variant']
        )['Accuracy (%)'].mean().unstack()
        summary_df.to_excel(writer, sheet_name='Formatted Summary')
    
    print(f"Consolidated analysis with separated experiment types saved to {output_file}")
    return results_df

# Example Usage
base_directory = "$HOME/output_bongard_hoi"
results_df = analyze_all_results(base_directory)