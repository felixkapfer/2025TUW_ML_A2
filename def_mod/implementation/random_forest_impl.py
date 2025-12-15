import numpy as np
from implementation.regression_tree_impl import ScratchRegressionTree

class ScratchRegressionForest:
    def __init__(self, n_trees=10, max_depth=None, min_samples_split: int= 2, min_samples_leaf: int=1 , bootstrap_size=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.bootstrap_size = bootstrap_size
        self.trees = []

    def fit(self, X, y):
        n = len(X)
        size = self.bootstrap_size if self.bootstrap_size is (not None or "None") else n
        self.trees = []
        for _ in range(self.n_trees):
            idx = np.random.choice(np.arange(n), size=size, replace=True)
            X_sample = X[idx]
            y_sample = y[idx]
            tree = ScratchRegressionTree(max_depth=self.max_depth, min_samples_split=self.min_samples_split, min_samples_leaf=self.min_samples_leaf)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):
        all_preds = [tree.predict(X) for tree in self.trees]
        y_pred = np.mean(list(zip(*all_preds)), axis=1)
        return np.array(y_pred)