"""
Decision Tree Regressor using sklearn.
This module provides functions for training and evaluating Decision Tree models.
"""

import numpy as np
from sklearn.tree import DecisionTreeRegressor
from implementation.regression_tree_impl import ScratchRegressionTree
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, Tuple, Any


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate MAE and RMSE metrics.
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
        
    Returns:
        Dictionary containing MAE and RMSE values
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return {'MAE': mae, 'RMSE': rmse}


def train_decision_tree_sklearn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    scratch_implementation: bool = False,
    max_depth: int = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    random_state: int = 42,
) -> DecisionTreeRegressor:
    """
    Train a Decision Tree Regressor.
    
    Args:
        X_train: Training features
        y_train: Training target values
        max_depth: Maximum depth of the tree (None for unlimited)
        min_samples_split: Minimum samples required to split a node
        min_samples_leaf: Minimum samples required at a leaf node
        random_state: Random seed for reproducibility
        
    Returns:
        Trained DecisionTreeRegressor model
    """
    if scratch_implementation:
        model = ScratchRegressionTree(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf
        )
        model.fit(X_train, y_train)
    else:
        model = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state
        )
        model.fit(X_train, y_train)
    return model


def evaluate_decision_tree(
    model: DecisionTreeRegressor | ScratchRegressionTree,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict[str, float]:
    """
    Evaluate a trained Decision Tree model on test data.
    
    Args:
        model: Trained DecisionTreeRegressor | ScratchRegressionTree
        X_test: Test features
        y_test: Test target values
        
    Returns:
        Dictionary containing MAE and RMSE metrics
    """
    y_pred = model.predict(X_test)
    return calculate_metrics(y_test, y_pred)


def cross_validate_decision_tree(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    max_depth: int = None,
    scratch_implementation: bool = False,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    random_state: int = 42
) -> Dict[str, Tuple[float, float]]:
    """
    Perform cross-validation for Decision Tree Regressor.
    
    Args:
        X: Feature matrix
        y: Target values
        n_splits: Number of cross-validation folds
        max_depth: Maximum depth of the tree
        min_samples_split: Minimum samples required to split a node
        min_samples_leaf: Minimum samples required at a leaf node
        random_state: Random seed for reproducibility
        
    Returns:
        Dictionary containing mean and std for MAE and RMSE
    """
    if scratch_implementation:
           model = ScratchRegressionTree(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
        )
    else: 
        model = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state
        )
    
    #kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    # Calculate MAE using cross_val_score (negated because sklearn uses negative MAE)
    mae_scores = -cross_val_score_manual(model, X, y, cv=n_splits, scoring='neg_mean_absolute_error')
    
    # Calculate RMSE using cross_val_score
    mse_scores = -cross_val_score_manual(model, X, y, cv=n_splits, scoring='neg_mean_squared_error')
    rmse_scores = np.sqrt(mse_scores)
    
    return {
        'MAE': (np.mean(mae_scores), np.std(mae_scores)),
        'RMSE': (np.mean(rmse_scores), np.std(rmse_scores))
    }


def run_decision_tree_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    dataset_name: str,
    scratch_implementation: bool = False,
    n_cv_folds: int = 5,
    random_state: int = 42
) -> Dict[str, Any]:

    print(f"\n{'='*60}")
    print(f"Decision Tree - {dataset_name}")
    print(f"{'='*60}")

    configurations = get_decision_tree_hyperparameter_configurations()
    results = []

    for config in configurations:
        print(f"\n{'-'*50}")
        print(config['name'])
        print(f"{'-'*50}")
        print(f"Parameters:")
        print(f"  max_depth: {config['max_depth']}")
        print(f"  min_samples_split: {config['min_samples_split']}")
        print(f"  min_samples_leaf: {config['min_samples_leaf']}")

        model = train_decision_tree_sklearn(
            X_train,
            y_train,
            scratch_implementation=scratch_implementation,
            max_depth=config['max_depth'],
            min_samples_split=config['min_samples_split'],
            min_samples_leaf=config['min_samples_leaf'],
            random_state=random_state
        )

        test_metrics = evaluate_decision_tree(model, X_test, y_test)
        print(f"\nTest Set Results:")
        print(f"  MAE:  {test_metrics['MAE']:.4f}")
        print(f"  RMSE: {test_metrics['RMSE']:.4f}")

        cv_results = cross_validate_decision_tree(
            X_train,
            y_train,
            n_splits=n_cv_folds,
            max_depth=config['max_depth'],
            min_samples_split=config['min_samples_split'],
            min_samples_leaf=config['min_samples_leaf'],
            random_state=random_state,
            scratch_implementation=scratch_implementation
        )

        print(f"\nCross-Validation Results ({n_cv_folds}-fold):")
        print(f"  MAE:  {cv_results['MAE'][0]:.4f} (+/- {cv_results['MAE'][1]:.4f})")
        print(f"  RMSE: {cv_results['RMSE'][0]:.4f} (+/- {cv_results['RMSE'][1]:.4f})")

        results.append({
            'config_name': config['name'],
            'config': config,
            'model': model,
            'test_metrics': test_metrics,
            'cv_results': cv_results,
            'tree_depth': model.get_depth(),
            'n_leaves': model.get_n_leaves()
        })

    best_config = min(results, key=lambda x: x['cv_results']['MAE'][0])

    print(f"\n{'='*60}")
    print(f"Best Configuration: {best_config['config_name']}")
    print(f"Best CV MAE: {best_config['cv_results']['MAE'][0]:.4f}")
    print(f"{'='*60}")

    return {
        'all_results': results,
        'best_config': best_config
    }

def cross_val_score_manual(model, X, y, cv=5, scoring='neg_mean_absolute_error', random_state=None):
    """
    Manual replacement for sklearn's cross_val_score.
    Supports basic scoring metrics as strings.
    """
    if scoring == 'neg_mean_absolute_error':
        score_func = lambda y_true, y_pred: -mean_absolute_error(y_true, y_pred)
    elif scoring == 'neg_mean_squared_error':
        score_func = lambda y_true, y_pred: -mean_squared_error(y_true, y_pred)
    elif scoring == 'r2':
        score_func = r2_score
    else:
        raise ValueError(f"Unsupported scoring: {scoring}")

    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    scores = []

    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        scores.append(score_func(y_test, y_pred))

    return np.array(scores)


def get_decision_tree_hyperparameter_configurations() -> list[dict[str, Any]]:
    """
    Get predefined hyperparameter configurations for Decision Tree Regressor.
    Compatible with both sklearn and scratch implementations.
    """
    return [
        {
            'name': 'Config 1 (Default)',
            'max_depth': None,
            'min_samples_split': 2,
            'min_samples_leaf': 1
        },
        {
            'name': 'Config 2 (Shallow Tree)',
            'max_depth': 5,
            'min_samples_split': 2,
            'min_samples_leaf': 1
        },
        {
            'name': 'Config 3 (Regularized)',
            'max_depth': 10,
            'min_samples_split': 10,
            'min_samples_leaf': 5
        },
        {
            'name': 'Config 4 (Deep but Controlled)',
            'max_depth': 20,
            'min_samples_split': 5,
            'min_samples_leaf': 2
        },
        {
            'name': 'Config 5 (Strong Regularization)',
            'max_depth': 8,
            'min_samples_split': 20,
            'min_samples_leaf': 10
        }
    ]
