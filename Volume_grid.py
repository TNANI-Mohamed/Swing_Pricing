import torch
import numpy as np



class Volume_Grid :
    
    """ Swing volume grid management
    
    Args:
        Q_min (float): global constraint min
        Q_max (float): global constraint max
        q_min (1D nmupy array): local constraint min
        q_max (1D numpy array): local constraint max
        ex_dates (numpy.array): exercise dates
    """

    
    def __init__(self, Q_min, Q_max, q_min, q_max, ex_dates):
        
        self.Q_min = Q_min 
        self.Q_max = Q_max
        self.ex_dates = ex_dates
        self.q_min = q_min
        self.q_max = q_max
        
        n_ex_dates = len(ex_dates)
        
        # Upper Bound Volume Grid
        self.upper_bound = np.zeros(n_ex_dates)
        self.upper_bound[0] = q_max[0]
        self.upper_bound[-1] = min(self.Q_max, np.sum(self.q_max))

        for i in range(1, n_ex_dates-2):
            bound1 = np.sum(self.q_max[:i+1])                    
            bound2 = self.Q_max - np.sum(self.q_min[i:])           
            self.upper_bound[i] = min(bound1, bound2)

        self.upper_bound[-1] = min(self.upper_bound[-1],self.q_max[-1]+self.upper_bound[-2])

        # Lower Bound Volume Grid 
        self.lower_bound = np.zeros(n_ex_dates)
        self.lower_bound[0] = q_min[0]
        self.lower_bound[-1] = max(self.Q_min, np.sum(self.q_min))

        for i in range(1, n_ex_dates-2):
            bound1 = np.sum(self.q_min[:i+1])       
            bound2 = self.Q_min - np.sum(self.q_max[i:])  
            self.lower_bound[i] = max(bound1, bound2)

        # Need them in torch tensor
        self.lower_bound = torch.from_numpy(self.lower_bound)
        self.upper_bound = torch.from_numpy(self.upper_bound)

        
    def compute_aggregated_grid(self,step = 1):
        grid = []
        for t in range(self.n_ex_dates + 1):
            qmin = self.lower_bound[t]
            qmax = self.upper_bound[t]
            if qmax < qmin:
                qmin = qmax 

            # Generate discrete grid with given step
            grid_t = np.arange(qmin, qmax + step, step)
            grid_t = np.round(grid_t) 
            grid.append(grid_t)

        return grid
        
    
    def Compute_Constrained_Control(self, xi, Q, n):
        """Compute admissible volume to be purchased given a cumulative consumption up to date n"""
        
        q_min_n = torch.full_like(Q, self.q_min[n])
        q_max_n = torch.full_like(Q, self.q_max[n])

        if n<len(self.ex_dates)-1 :
            upper_bound_n = torch.full_like(Q, self.upper_bound[n + 1])
            lower_bound_n = torch.full_like(Q, self.lower_bound[n + 1])
        else :
            upper_bound_n = torch.full_like(Q, self.Q_max)
            lower_bound_n = torch.full_like(Q, self.Q_min)


        A1 = torch.maximum(lower_bound_n - Q, q_min_n)
        A2 = torch.minimum(upper_bound_n - Q, q_max_n)

        return A1 + (A2 - A1) * xi