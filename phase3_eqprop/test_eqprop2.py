import numpy as np

def rho(x): return 1.0 / (1.0 + np.exp(-x))
def rho_prime(x): r = rho(x); return r * (1 - r)

class EquilibriumPropagationNetwork:
    def __init__(self, n_in, n_hidden, n_out):
        self.n_in = n_in
        self.n_hidden = n_hidden
        self.n_out = n_out
        self.n_total = n_hidden + n_out
        self.W = np.random.randn(self.n_total, self.n_total) * 0.1
        self.W = (self.W + self.W.T) / 2
        np.fill_diagonal(self.W, 0)
        self.W_in = np.random.randn(self.n_total, self.n_in) * 0.1
        self.b = np.zeros(self.n_total)
        
    def free_phase(self, x, steps=60, epsilon=0.2):
        s = np.zeros(self.n_total)
        for _ in range(steps):
            current = self.W.dot(rho(s)) + self.W_in.dot(x) + self.b
            s = s + epsilon * (-s + current)
        return s
        
    def nudged_phase(self, x, s_free, target, beta, steps=60, epsilon=0.2):
        s_beta = np.copy(s_free)
        for _ in range(steps):
            current = self.W.dot(rho(s_beta)) + self.W_in.dot(x) + self.b
            y_indices = slice(self.n_hidden, self.n_total)
            error_signal = beta * (target - rho(s_beta[y_indices])) * rho_prime(s_beta[y_indices])
            current[y_indices] += error_signal
            s_beta = s_beta + epsilon * (-s_beta + current)
        return s_beta
        
    def train_step(self, x, target, alpha, beta):
        s0 = self.free_phase(x)
        sb = self.nudged_phase(x, s0, target, beta)
        rho_0 = rho(s0)
        rho_beta = rho(sb)
        delta_W = (np.outer(rho_beta, rho_beta) - np.outer(rho_0, rho_0)) / beta
        delta_W_in = (np.outer(rho_beta, x) - np.outer(rho_0, x)) / beta
        delta_b = (rho_beta - rho_0) / beta
        self.W += alpha * delta_W
        self.W = (self.W + self.W.T) / 2
        np.fill_diagonal(self.W, 0)
        self.W_in += alpha * delta_W_in
        self.b += alpha * delta_b
        return 0.5 * np.sum((rho_0[self.n_hidden:] - target)**2)

network = EquilibriumPropagationNetwork(n_in=2, n_hidden=10, n_out=1)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = np.array([[0], [1], [1], [0]])

for epoch in range(1001):
    epoch_loss = 0
    indices = np.random.permutation(len(X))
    for i in indices:
        epoch_loss += network.train_step(X[i], Y[i], alpha=0.1, beta=0.5)
    if epoch % 200 == 0:
        print(f"Epoch {epoch} Loss: {epoch_loss/4:.4f}")
