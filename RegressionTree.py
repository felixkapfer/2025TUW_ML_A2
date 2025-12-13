import numpy as np
from Node import Node

class RegressionTree:
    def __init__(self, max_depth=None, min_samples=2):
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.root = None

    def train(self, X: np.array, y : np.array):
        self.root = self._build_tree(X, y, None, 0)

    def _build_tree(self, X, y, parent, depth):
        n, m = X.shape
        if (self.max_depth is not None and depth >= self.max_depth) or n < self.min_samples:
            leaf = Node(samples=y)
            leaf.parent_node = parent
            leaf.calculate_avg_value()
            return leaf

        best_feature = None
        best_threshold = None
        best_reduction = 0
        best_left_idx = None
        best_right_idx = None
        best_left_y = None
        best_right_y = None

        for f in range(m):
            col = X[:, f]
            thresholds = np.unique(col)
            for t in thresholds:
                left_idx = col <= t
                right_idx = ~left_idx
                y_left = y[left_idx]
                y_right = y[right_idx]
                if len(y_left) == 0 or len(y_right) == 0:
                    continue
                parent_node = Node(samples=y)
                parent_node.left_node = Node(samples=y_left)
                parent_node.right_node = Node(samples=y_right)
                reduction = parent_node.calculate_reduction_value()
                if reduction is not None and reduction > best_reduction:
                    best_reduction = reduction
                    best_feature = f
                    best_threshold = t
                    best_left_idx = left_idx
                    best_right_idx = right_idx
                    best_left_y = y_left
                    best_right_y = y_right

        if best_feature is None:
            leaf = Node(samples=y)
            leaf.parent_node = parent
            leaf.calculate_avg_value()
            return leaf

        node = Node(feature_index=best_feature, threshold=best_threshold, samples=y)
        node.parent_node = parent
        node.left_node = self._build_tree(X[best_left_idx], best_left_y, node, depth + 1)
        node.right_node = self._build_tree(X[best_right_idx], best_right_y, node, depth + 1)
        node.calculate_avg_value()
        node.calculate_reduction_value()
        return node

    def predict(self, X):
        return np.array([self._predict_single(x, self.root) for x in X])

    def _predict_single(self, x, node):
        if node.left_node is None and node.right_node is None:
            return node.avg_value
        if x[node.feature_index] <= node.threshold:
            return self._predict_single(x, node.left_node)
        return self._predict_single(x, node.right_node)


