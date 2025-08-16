import numpy as np
import torch
import time
import torch_optimizer as opti
import torch.nn as nn

from torch_sgld import SGLD




device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Optimizer : 

      def __init__(self,model,grid,optimize_configs,strike_price) :
            self.model = model
            self.grid = grid
            self.optimize_configs = optimize_configs
            self.strike_price = strike_price

      def Training(self) :
            params = np.random.randn(len(self.grid.ex_dates), 3)
            params = torch.tensor(params, device = device, requires_grad = True)

            if self.optimize_configs["method"] == "pSGLD":
                  optimizer = SGLD([params],lr=self.optimize_configs["lr"],momentum=self.optimize_configs["beta"], weight_decay=0)
                  start_time = time.time()
                  
                  #### Training ####
                  for epoch in range(self.optimize_configs['n_iterations']):
                        for batch in range(self.optimize_configs['nb_batches']):

                              trajectory = self.model.Simulate_S(self.optimize_configs['batch_size']) - self.strike_price
                              Q = torch.zeros(trajectory.shape[0])
                              running_cf = torch.zeros(trajectory.shape[0])
                              trajectory = torch.from_numpy(trajectory)

                              optimizer.zero_grad()
                                    
                              for i,date in enumerate(self.grid.ex_dates):
                                    
                                    if self.grid.Q_max > self.grid.Q_min : 
                                          m_Q = (Q - self.grid.Q_min) / (self.grid.Q_max - self.grid.Q_min)
                                    else :
                                          m_Q = (Q - self.grid.Q_min) / (self.grid.Q_min)

                                    xi = nn.Sigmoid()(params[i][0] * trajectory[:,date-1] + m_Q * params[i][1] + params[i][2])
                                    q = self.grid.Compute_Constrained_Control(xi, Q, i)
                                    Q += q
                                    running_cf += q * trajectory[:,date-1]
                  
                              loss = -torch.mean(running_cf)
                              loss.backward()
                              optimizer.step()
                              
                  exc_time = round(time.time() - start_time, 2)
                  print(exc_time)
                  return params
            
      def valuate(self, params, n_pack, pack_size) :
            """ Learning phase for pv_strat               
                  Args:
                        params : optimized params with training
                        n_pack : number of packs
                  """
            swing_price_test = 0.0
            swing_price_test_bang_bang = 0.0
            n_dates = len(self.grid.ex_dates)
            var_price = 0.0
            var_price_bang_bang = 0.0

            for epoch in range(n_pack) :

                  trajectory = self.model.Simulate_S(pack_size) - self.strike_price
                  Q = torch.zeros(trajectory.shape[0])
                  Q_bang_bang = torch.zeros(trajectory.shape[0])
                  running_cf = torch.zeros(trajectory.shape[0])
                  running_cf_bang_bang = torch.zeros(trajectory.shape[0])
                  trajectory = torch.from_numpy(trajectory)

                  for i,date in enumerate(self.grid.ex_dates): 
                        
                        m_Q = (Q - self.grid.Q_min) / (self.grid.Q_max-self.grid.Q_min)
                        m_Q_bang_bang = (Q_bang_bang - self.grid.Q_min) / (self.grid.Q_max-self.grid.Q_min)
                        
                        if self.grid.Q_max > self.grid.Q_min : 
                              m_Q = (Q - self.grid.Q_min) / (self.grid.Q_max - self.grid.Q_min)
                        else :
                              m_Q = (Q - self.grid.Q_min) / (self.grid.Q_min)

                        xi = nn.Sigmoid()(params[i][0] * trajectory[:,date-1] + m_Q * params[i][1] + params[i][2])
                        xi_bang_bang = nn.Sigmoid()(params[i][0] * trajectory[:,date-1] + m_Q_bang_bang * params[i][1] + params[i][2])
                        xi_bang_bang = (xi_bang_bang >= 0.5).float()

                        q = self.grid.Compute_Constrained_Control(xi, Q, i)
                        q_bang_bang = self.grid.Compute_Constrained_Control(xi_bang_bang, Q_bang_bang, i)

                        Q +=q
                        Q_bang_bang += q_bang_bang

                        running_cf += q * trajectory[:,date-1]
                        running_cf_bang_bang += q_bang_bang * trajectory[:,date-1]

                  swing_price_test += torch.mean(running_cf).item()
                  swing_price_test_bang_bang += torch.mean(running_cf_bang_bang).item()

                  var_price += torch.sum(torch.pow(running_cf / ((n_pack * pack_size) ** 0.5), 2.0)).item()
                  var_price_bang_bang += torch.sum(torch.pow(running_cf_bang_bang / ((n_pack * pack_size) ** 0.5), 2.0)).item()

            
                  
            swing_price_test /= n_pack
            swing_price_test_bang_bang /= n_pack
            var_price -= swing_price_test ** 2
            var_price_bang_bang -= swing_price_test_bang_bang ** 2

            return {'swing_price' : round(swing_price_test, 2), 'var_price': round(var_price, 2), 'swing_price_bang_bang': round(swing_price_test_bang_bang, 2), 
                    'var_price_bang_bang': round(var_price_bang_bang, 2)}
