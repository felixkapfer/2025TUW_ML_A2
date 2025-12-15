import numpy as np

from implementation.node import Node


import numpy as np

class ScratchRegressionTree:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf: int = 1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        if self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be >= 1")
        self.root = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.n_features_in_ = X.shape[1]
        self.root = self._build_tree(X, y, None, 0)

    def _build_tree(self, X, y, parent, depth):
        n, m = X.shape

        if np.var(y) == 0:
            leaf = Node(samples=y)
            leaf.parent_node = parent
            leaf.calculate_avg_value()
            return leaf

        if (self.max_depth is not None and depth >= self.max_depth) or n < self.min_samples_split:
            leaf = Node(samples=y)
            leaf.parent_node = parent
            leaf.calculate_avg_value()
            return leaf

        parent_var = np.var(y)

        best_feature = None
        best_threshold = None
        best_reduction = 0
        best_left_idx = None
        best_right_idx = None

        for f in range(m):
            col = X[:, f]
            values = np.sort(np.unique(col))
            if values.size <= 1:
                continue

            thresholds = (values[:-1] + values[1:]) / 2

            for t in thresholds:
                left_idx = col <= t
                right_idx = ~left_idx

                n_left = left_idx.sum()
                n_right = n - n_left

                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue

                y_left = y[left_idx]
                y_right = y[right_idx]

                reduction = parent_var - (
                    (n_left / n) * np.var(y_left) +
                    (n_right / n) * np.var(y_right)
                )

                if reduction > best_reduction:
                    best_reduction = reduction
                    best_feature = f
                    best_threshold = t
                    best_left_idx = left_idx
                    best_right_idx = right_idx

        if best_feature is None:
            leaf = Node(samples=y)
            leaf.parent_node = parent
            leaf.calculate_avg_value()
            return leaf

        node = Node(feature_index=best_feature, threshold=best_threshold, samples=y)
        node.parent_node = parent
        node.left_node = self._build_tree(X[best_left_idx], y[best_left_idx], node, depth + 1)
        node.right_node = self._build_tree(X[best_right_idx], y[best_right_idx], node, depth + 1)
        return node

    def predict(self, X):
        return np.array([self._predict_single(x, self.root) for x in X])

    def _predict_single(self, x, node):
        while node.left_node is not None:
            node = node.left_node if x[node.feature_index] <= node.threshold else node.right_node
        return node.avg_value

    def get_n_leaves(self):
        def _leaves(node):
            if node.left_node is None and node.right_node is None:
                return 1
            return _leaves(node.left_node) + _leaves(node.right_node)

        return _leaves(self.root)

    def get_depth(self):
        def _depth(node):
            if node.left_node is None and node.right_node is None:
                return 1
            return 1 + max(_depth(node.left_node), _depth(node.right_node))

        return _depth(self.root)
