import numpy as np
class Node():
    def __init__(self, feature_index:int = None, left_node : 'Node' = None, right_node : 'Node' = None, parent_node: 'Node' = None,  threshold: float = None, reduction_value : float = None, avg_value : float = None, elements: np.array):
        self.feature_index = feature_index
        self.left_node = left_node
        self.right_node = right_node
        self.parent_node = parent_node
        self.treshhold = tresshold
        self.reduction_value = reduction_value
        self.avg_value = avg_value
        self.elements = elements

    def calculate_reduction_value(self) -> float:
        if (
            self.samples is None 
            or self.left_node is None 
            or self.right_node is None
            or self.left_node.samples is None 
            or self.right_node.samples is None
        ):
            self.reduction_value = None
            return None
        
        parent_var = np.var(self.samples)
        left_var = np.var(self.left_node.samples)
        right_var = np.var(self.right_node.samples)

        n = len(self.samples)
        n_left = len(self.left_node.samples)
        n_right = len(self.right_node.samples)

        weighted_child_var = (n_left/n) * left_var + (n_right/n) * right_var

        self.reduction_value = parent_var - weighted_child_var
        return self.reduction_value

        
    def calculate_avg_value(self):
        if not self.samples:
            self.avg_value = None
        else:
            self.avg_value = np.mean(self.samples)
        
        return self.avg_value



    
    