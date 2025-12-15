"""
Main script for sklearn-based regression experiments.
This script loads the datasets and runs Decision Tree and Random Forest experiments.

Usage:
    python main.py

Datasets:
    1. Munich Rent Prices
    2. Seoul Bike Sharing
    3. Residential Building Sale Prices
"""

import pandas as pd
import numpy as np
import os
import sys
from typing import Dict, Tuple, Any

# Import our modules
from decision_tree import run_decision_tree_experiment
from random_forest import run_random_forest_experiment, print_feature_importance


def load_dataset(
    train_path: str,
    test_path: str,
    target_column: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
    """
    Load a dataset from CSV files.
    
    Args:
        train_path: Path to training CSV file
        test_path: Path to test CSV file
        target_column: Name of the target column
        
    Returns:
        Tuple of (X_train, y_train, X_test, y_test, feature_names)
    """
    # Load data
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    # Handle missing values
    train_df = train_df.dropna()
    test_df = test_df.dropna()
    
    # Separate features and target
    feature_columns = [col for col in train_df.columns if col != target_column]
    
    X_train = train_df[feature_columns].values
    y_train = train_df[target_column].values
    X_test = test_df[feature_columns].values
    y_test = test_df[target_column].values
    
    return X_train, y_train, X_test, y_test, feature_columns


def print_dataset_info(
    dataset_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> None:
    """
    Print information about a dataset.
    
    Args:
        dataset_name: Name of the dataset
        X_train: Training features
        y_train: Training target values
        X_test: Test features
        y_test: Test target values
    """
    print(f"\n{'#'*60}")
    print(f"# Dataset: {dataset_name}")
    print(f"{'#'*60}")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    print(f"Number of features: {X_train.shape[1]}")
    print(f"Target statistics (train):")
    print(f"  Mean:   {np.mean(y_train):.4f}")
    print(f"  Std:    {np.std(y_train):.4f}")
    print(f"  Min:    {np.min(y_train):.4f}")
    print(f"  Max:    {np.max(y_train):.4f}")


def create_summary_table(results: Dict[str, Any]) -> pd.DataFrame:
    """
    Create a summary table of all results.
    
    Args:
        results: Dictionary containing results for all datasets
        
    Returns:
        DataFrame with summary statistics
    """
    summary_data = []

    print(results)
    
    for dataset_name, dataset_results in results.items():
        # Regression Tree results
        dt_results = dataset_results['regression_tree']
        summary_data.append({
            'Dataset': dataset_name,
            'Model': 'Regression Tree',
            'Config': 'Default',
            'Test MAE': dt_results['test_metrics']['MAE'],
            'Test RMSE': dt_results['test_metrics']['RMSE'],
            'CV MAE (mean)': dt_results['cv_results']['MAE'][0],
            'CV MAE (std)': dt_results['cv_results']['MAE'][1],
            'CV RMSE (mean)': dt_results['cv_results']['RMSE'][0],
            'CV RMSE (std)': dt_results['cv_results']['RMSE'][1]
        })

        dt_scratch_results = dataset_results['regression_tree_scratch']
        summary_data.append({
            'Dataset': dataset_name,
            'Model': 'Regression Tree Scratch',
            'Config': 'Default',
            'Test MAE': dt_scratch_results['test_metrics']['MAE'],
            'Test RMSE': dt_scratch_results['test_metrics']['RMSE'],
            'CV MAE (mean)': dt_scratch_results['cv_results']['MAE'][0],
            'CV MAE (std)': dt_scratch_results['cv_results']['MAE'][1],
            'CV RMSE (mean)': dt_scratch_results['cv_results']['RMSE'][0],
            'CV RMSE (std)': dt_scratch_results['cv_results']['RMSE'][1]
        })


        
        # Regression Forest results (all configurations)
        rf_results = dataset_results['regression_forest']
        for config_result in rf_results['all_results']:
            summary_data.append({
                'Dataset': dataset_name,
                'Model': 'Regression Forest',
                'Config': config_result['config_name'],
                'Test MAE': config_result['test_metrics']['MAE'],
                'Test RMSE': config_result['test_metrics']['RMSE'],
                'CV MAE (mean)': config_result['cv_results']['MAE'][0],
                'CV MAE (std)': config_result['cv_results']['MAE'][1],
                'CV RMSE (mean)': config_result['cv_results']['RMSE'][0],
                'CV RMSE (std)': config_result['cv_results']['RMSE'][1]
            })
        
        # Scratch Regression Forest results (all configurations)
        rf_scratch_results = dataset_results['regression_forest_scratch']
        for config_result in rf_scratch_results['all_results']:
            summary_data.append({
                'Dataset': dataset_name,
                'Model': 'Regression Forest Scratch',
                'Config': config_result['config_name'],
                'Test MAE': config_result['test_metrics']['MAE'],
                'Test RMSE': config_result['test_metrics']['RMSE'],
                'CV MAE (mean)': config_result['cv_results']['MAE'][0],
                'CV MAE (std)': config_result['cv_results']['MAE'][1],
                'CV RMSE (mean)': config_result['cv_results']['RMSE'][0],
                'CV RMSE (std)': config_result['cv_results']['RMSE'][1]
            })

    return pd.DataFrame(summary_data)


def main():
    """
    Main function to run all experiments.
    """
    print("="*60)
    print("sklearn Regression Experiments")
    print("Decision Tree and Random Forest")
    print("="*60)
    
    # Configuration
    N_CV_FOLDS = 5
    RANDOM_STATE = 42
    
    # Define dataset paths (relative to script location)
    # Update these paths according to your directory structure
    datasets = {
        'Munich Rent': {
            'train': 'data/munich_rent_TRAIN.csv',
            'test': 'data/munich_rent_TEST.csv',
            'target': 'rent'
        },
        'Seoul Bike Sharing': {
            'train': 'data/seoul_bike_TRAIN.csv',
            'test': 'data/seoul_bike_TEST.csv',
            'target': 'Rented_Bike_Count'
        },
        'Residential Building': {
            'train': 'data/residential_TRAIN.csv',
            'test': 'data/residential_TEST.csv',
            'target': 'Sale_Price'
        }
    }
    
    # Store all results
    all_results = {}
    
    # Process each dataset
    for dataset_name, dataset_info in datasets.items():
        try:
            # Load data
            X_train, y_train, X_test, y_test, feature_names = load_dataset(
                dataset_info['train'],
                dataset_info['test'],
                dataset_info['target']
            )
            
            # Print dataset info
            print_dataset_info(dataset_name, X_train, y_train, X_test, y_test)
            
            # Run Decision Tree experiment
            dt_results = run_decision_tree_experiment(
                X_train, y_train, X_test, y_test,
                dataset_name,
                n_cv_folds=N_CV_FOLDS,
                random_state=RANDOM_STATE
            )
            
            # Run Random Forest experiment
            rf_results = run_random_forest_experiment(
                X_train, y_train, X_test, y_test,
                dataset_name,
                n_cv_folds=N_CV_FOLDS,
                random_state=RANDOM_STATE
            )

            dt_scratch_results = run_decision_tree_experiment(
                X_train, y_train, X_test, y_test,
                dataset_name,
                n_cv_folds=N_CV_FOLDS,
                random_state=RANDOM_STATE,
                scratch_implementation=True
            )

            rf_scratch_results = run_random_forest_experiment(
                X_train, y_train, X_test, y_test,
                dataset_name,
                n_cv_folds=N_CV_FOLDS,
                random_state=RANDOM_STATE,
                scratch_implementation=True
            )

            # Print feature importance for best Random Forest model
            best_rf_model = rf_results['best_config']['model']
            print_feature_importance(best_rf_model, feature_names, top_n=10)
            
            # Store results
            all_results[dataset_name] = {
                'regression_tree': dt_results,
                'regression_forest': rf_results,
                'regression_tree_scratch': dt_scratch_results,
                'regression_forest_scratch': rf_scratch_results,
                'feature_names': feature_names
            }
            
        except FileNotFoundError as e:
            print(f"\nWarning: Could not load dataset '{dataset_name}': {e}")
            print("Skipping this dataset...")
            continue
    
    # Create and print summary table
    if all_results:
        print("\n" + "="*80)
        print("SUMMARY OF ALL RESULTS")
        print("="*80)
        
        summary_df = create_summary_table(all_results)
        
        # Print summary for each dataset
        for dataset_name in all_results.keys():
            print(f"\n{dataset_name}:")
            print("-" * 60)
            dataset_summary = summary_df[summary_df['Dataset'] == dataset_name]
            print(dataset_summary[['Model', 'Config', 'Test MAE', 'Test RMSE', 
                                   'CV MAE (mean)', 'CV RMSE (mean)']].to_string(index=False))
        
        # Save results to CSV
        output_path = 'results_summary.csv'
        summary_df.to_csv(output_path, index=False)
        print(f"\n\nResults saved to: {output_path}")
    
    return all_results


if __name__ == "__main__":
    main()
