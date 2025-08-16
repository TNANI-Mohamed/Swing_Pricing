import numpy as np


class LOG_NORMAL :
    def __init__(self,f0,sigma,lamb,ref_date,ex_dates) :
        """
         Args:
            f0 (float): initial forward price
            sigma (float): parameter sigma
            lamb (float) : parameter lambda
            ref_date (date): reference date or pricing date
            ex_dates (numpy.array): exercise dates
        """
        self.f0 = f0
        self.sigma = sigma
        self.lamb = lamb
        self.ref_date = ref_date
        self.ex_dates = ex_dates

    def Simulate_X(self, M):
        """
        Simulates M paths of the process X_t over N time steps (daily if N=252).
        """
        N = self.ref_date
        dt = 1 / 252 
        X = np.zeros((M, N))

        for m in range(M):
            dW = np.random.normal(0.0, np.sqrt(dt), size=N)  
            for t in range(N):
                kernel = np.exp(-self.lamb * dt * (t - np.arange(t + 1))) 
                X[m, t] = np.sum(kernel * dW[:t + 1])

        return X 
    
    def Simulate_S(self,M) :
        dt = 1/252
        X = self.Simulate_X(M)
        M,N = X.shape
        Sigma_square = np.zeros(shape=(M,N))

        for i in range(M) :
            for j in range(N) :
                Sigma_square = (self.sigma**2)*(1-np.exp(-2*self.lamb*dt*j)) / (2*self.lamb)

        return self.f0 * np.exp(self.sigma*X-0.5*Sigma_square)



