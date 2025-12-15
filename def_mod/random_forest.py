"""
Random Forest Regressor using sklearn.
This module provides functions for training, evaluating, and tuning Random Forest models.
"""
from decision_tree import cross_val_score_manual
from implementation.random_forest_impl import ScratchRegressionForest
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from typing import Dict, Tuple, Any, List
import time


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


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    max_depth: int = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    max_features: str = 'sqrt',
    bootstrap: bool = True,
    max_samples: float = None,
    random_state: int = 42,
    n_jobs: int = -1,
    scratch_implementation: bool = False

) -> RandomForestRegressor:
    """
    Train a Random Forest Regressor.
    
    Args:
        X_train: Training features
        y_train: Training target values
        n_estimators: Number of trees in the forest
        max_depth: Maximum depth of each tree
        min_samples_split: Minimum samples required to split a node
        min_samples_leaf: Minimum samples required at a leaf node
        max_features: Number of features to consider for best split
        bootstrap: Whether to use bootstrap samples
        max_samples: Number of samples to draw for bootstrap (if bootstrap=True)
        random_state: Random seed for reproducibility
        n_jobs: Number of parallel jobs (-1 for all cores)
        
    Returns:
        Trained RandomForestRegressor model
    """
    if scratch_implementation:
        model = ScratchRegressionForest(
            n_trees=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            bootstrap_size=max_features
        )
    else :  
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=bootstrap,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=n_jobs
        )
    model.fit(X_train, y_train)
    return model


def evaluate_random_forest(
    model: RandomForestRegressor | ScratchRegressionForest,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict[str, float]:
    """
    Evaluate a trained Random Forest model on test data.
    
    Args:
        model: Trained RandomForestRegressor
        X_test: Test features
        y_test: Test target values
        
    Returns:
        Dictionary containing MAE and RMSE metrics
    """
    y_pred = model.predict(X_test)
    return calculate_metrics(y_test, y_pred)


def cross_validate_random_forest(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    n_estimators: int = 100,
    max_depth: int = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    max_features: str = 'sqrt',
    bootstrap: bool = True,
    max_samples: float = None,
    random_state: int = 42,
    n_jobs: int = -1,
    scratch_implementation: bool = False
) -> Dict[str, Tuple[float, float]]:
    """
    Perform cross-validation for Random Forest Regressor.
    
    Args:
        X: Feature matrix
        y: Target values
        n_splits: Number of cross-validation folds
        n_estimators: Number of trees in the forest
        max_depth: Maximum depth of each tree
        min_samples_split: Minimum samples required to split a node
        min_samples_leaf: Minimum samples required at a leaf node
        max_features: Number of features to consider for best split
        bootstrap: Whether to use bootstrap samples
        max_samples: Bootstrap sample size (fraction of training data)
        random_state: Random seed for reproducibility
        n_jobs: Number of parallel jobs
        
    Returns:
        Dictionary containing mean and std for MAE and RMSE
    """
    if scratch_implementation:
        model = ScratchRegressionForest(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            bootstrap_size=max_features
        )
    else:
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=bootstrap,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=n_jobs
        )

    # Calculate MAE using cross_val_score
    mae_scores = -cross_val_score_manual(model, X, y, cv=n_splits, scoring='neg_mean_absolute_error')
    
    # Calculate RMSE using cross_val_score
    mse_scores = -cross_val_score_manual(model, X, y, cv=n_splits, scoring='neg_mean_squared_error')
    rmse_scores = np.sqrt(mse_scores)
    
    return {
        'MAE': (np.mean(mae_scores), np.std(mae_scores)),
        'RMSE': (np.mean(rmse_scores), np.std(rmse_scores))
    }


def get_hyperparameter_configurations() -> List[Dict[str, Any]]:
    """
    Get predefined hyperparameter configurations for Random Forest.
    These configurations explore different aspects of the model.
    
    Returns:
        List of hyperparameter configuration dictionaries
    """
    configurations = [
        # Configuration 1: Default/Baseline
        {
            'name': 'Config 1 (Default)',
            'n_estimators': 100,
            'max_depth': None,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'max_features': 'sqrt',
            'bootstrap': True,
            'max_samples': None
        },
        # Configuration 2: More trees, limited depth
        {
            'name': 'Config 2 (More Trees, Limited Depth)',
            'n_estimators': 200,
            'max_depth': 15,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'max_features': 'sqrt',
            'bootstrap': True,
            'max_samples': 0.8
        },
        # Configuration 3: Fewer trees, more features
        {
            'name': 'Config 3 (Fewer Trees, More Features)',
            'n_estimators': 50,
            'max_depth': 20,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'max_features': 0.5,
            'bootstrap': True,
            'max_samples': None
        },
        # Configuration 4: Deep trees, small bootstrap
        {
            'name': 'Config 4 (Deep Trees, Small Bootstrap)',
            'n_estimators': 150,
            'max_depth': None,
            'min_samples_split': 10,
            'min_samples_leaf': 4,
            'max_features': 'sqrt',
            'bootstrap': True,
            'max_samples': 0.6
        },
        # Configuration 5: All features, large bootstrap
        {
            'name': 'Config 5 (All Features, Large Bootstrap)',
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'max_features': 1.0,
            'bootstrap': True,
            'max_samples': 0.9
        }
    ]
    return configurations


def hyperparameter_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    param_grid: Dict[str, List] = None,
    n_cv_folds: int = 5,
    scoring: str = 'neg_mean_absolute_error',
    random_state: int = 42,
    n_jobs: int = -1
) -> Tuple[RandomForestRegressor, Dict[str, Any]]:
    """
    Perform grid search for hyperparameter tuning.
    
    Args:
        X_train: Training features
        y_train: Training target values
        param_grid: Dictionary of hyperparameters to search
        n_cv_folds: Number of cross-validation folds
        scoring: Scoring metric for optimization
        random_state: Random seed for reproducibility
        n_jobs: Number of parallel jobs
        
    Returns:
        Tuple of (best model, best parameters)
    """
    if param_grid is None:
        param_grid = {
            'n_estimators': [50, 100, 150],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 0.5, 1.0],
            'max_samples': [None, 0.7, 0.9]
        }
    
    base_model = RandomForestRegressor(random_state=random_state, n_jobs=n_jobs)
    
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=n_cv_folds,
        scoring=scoring,
        n_jobs=n_jobs,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    return grid_search.best_estimator_, grid_search.best_params_


def run_random_forest_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    dataset_name: str,
    n_cv_folds: int = 5,
    random_state: int = 42,
    scratch_implementation: bool = False
) -> Dict[str, Any]:
    """
    Run a complete Random Forest experiment with multiple configurations.
    
    Args:
        X_train: Training features
        y_train: Training target values
        X_test: Test features
        y_test: Test target values
        dataset_name: Name of the dataset for logging
        n_cv_folds: Number of cross-validation folds
        random_state: Random seed for reproducibility
        
    Returns:
        Dictionary containing all experimental results
    """
    print(f"\n{'='*60}")
    print(f"Random Forest - {dataset_name}")
    print(f"{'='*60}")
    
    configurations = get_hyperparameter_configurations()
    results = []
    
    for config in configurations:
        print(f"\n{'-'*50}")
        print(f"{config['name']}")
        print(f"{'-'*50}")
        print(f"Parameters:")
        print(f"  n_estimators: {config['n_estimators']}")
        print(f"  max_depth: {config['max_depth']}")
        print(f"  min_samples_split: {config['min_samples_split']}")
        print(f"  min_samples_leaf: {config['min_samples_leaf']}")
        print(f"  max_features: {config['max_features']}")
        print(f"  bootstrap: {config['bootstrap']}")
        print(f"  max_samples (bootstrap size): {config['max_samples']}")
        
        # Measure training time
        start_time = time.time()
        
        # Train model
        model = train_random_forest(
            X_train, y_train,
            n_estimators=config['n_estimators'],
            max_depth=config['max_depth'],
            min_samples_split=config['min_samples_split'],
            min_samples_leaf=config['min_samples_leaf'],
            max_features=config['max_features'],
            bootstrap=config['bootstrap'],
            max_samples=config['max_samples'],
            random_state=random_state,
            scratch_implementation=scratch_implementation
        )
        
        training_time = time.time() - start_time
        
        # Evaluate on test set
        test_metrics = evaluate_random_forest(model, X_test, y_test)
        print(f"\nTest Set Results:")
        print(f"  MAE:  {test_metrics['MAE']:.4f}")
        print(f"  RMSE: {test_metrics['RMSE']:.4f}")
        
        # Cross-validation
        cv_results = cross_validate_random_forest(
            X_train, y_train,
            n_splits=n_cv_folds,
            n_estimators=config['n_estimators'],
            max_depth=config['max_depth'],
            min_samples_split=config['min_samples_split'],
            min_samples_leaf=config['min_samples_leaf'],
            max_features=config['max_features'],
            bootstrap=config['bootstrap'],
            max_samples=config['max_samples'],
            random_state=random_state
        )
        print(f"\nCross-Validation Results ({n_cv_folds}-fold):")
        print(f"  MAE:  {cv_results['MAE'][0]:.4f} (+/- {cv_results['MAE'][1]:.4f})")
        print(f"  RMSE: {cv_results['RMSE'][0]:.4f} (+/- {cv_results['RMSE'][1]:.4f})")
        print(f"\nTraining Time: {training_time:.2f} seconds")
        
        results.append({
            'config_name': config['name'],
            'config': config,
            'model': model,
            'test_metrics': test_metrics,
            'cv_results': cv_results,
            'training_time': training_time
        })
    
    # Find best configuration based on CV MAE
    best_config = min(results, key=lambda x: x['cv_results']['MAE'][0])
    print(f"\n{'='*60}")
    print(f"Best Configuration: {best_config['config_name']}")
    print(f"Best CV MAE: {best_config['cv_results']['MAE'][0]:.4f}")
    print(f"{'='*60}")
    
    return {
        'all_results': results,
        'best_config': best_config
    }


def print_feature_importance(
    model: RandomForestRegressor,
    feature_names: List[str] = None,
    top_n: int = 10
) -> None:
    """
    Print the top N most important features.
    
    Args:
        model: Trained RandomForestRegressor
        feature_names: List of feature names (uses indices if not provided)
        top_n: Number of top features to display
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(len(importances))]
    
    print(f"\nTop {top_n} Feature Importances:")
    for i in range(min(top_n, len(importances))):
        idx = indices[i]
        print(f"  {i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
