import numpy as np
import matplotlib.pyplot as plt

def rho(x):
    """
    Activation function: Standard Sigmoid
    Provides smooth, non-zero gradients across a wider range to prevent
    the network from getting stuck in local minima during XOR training.
    """
    return 1.0 / (1.0 + np.exp(-x))

class EquilibriumPropagationNetwork:
    """
    A continuous-time Energy-Based Model trained using Equilibrium Propagation (EqProp).
    Unlike standard backpropagation, EqProp computes weight updates using only local 
    neural activity differences between a 'Free Phase' (prediction) and a 'Nudged Phase' (correction).
    """
    def __init__(self, n_in, n_hidden, n_out):
        self.n_in = n_in
        self.n_hidden = n_hidden
        self.n_out = n_out
        self.n_total = n_hidden + n_out
        
        # Symmetric recurrent weights (for hidden and output neurons)
        # Weight from neuron i to j is the same as j to i
        # Xavier Initialization for better gradient flow
        limit = np.sqrt(6 / (self.n_total))
        self.W = np.random.uniform(-limit, limit, (self.n_total, self.n_total))
        self.W = (self.W + self.W.T) / 2
        np.fill_diagonal(self.W, 0)
        
        # Feedforward weights from fixed input to the free neurons
        self.W_in = np.random.uniform(-limit, limit, (self.n_total, self.n_in))
        
        # Biases
        self.b = np.zeros(self.n_total)
        
    def free_phase(self, x, steps=50, epsilon=0.5):
        """
        Phase 1: The network relaxes to a low-energy state based purely on the input.
        This is analogous to the network making a "prediction".
        """
        s = np.zeros(self.n_total) # Internal state (membrane potential)
        
        for _ in range(steps):
            # Total input current to each neuron
            current = self.W.dot(rho(s)) + self.W_in.dot(x) + self.b
            # Leaky integrator dynamics (state naturally decays to 0, but is driven by current)
            ds = -s + current
            s = s + epsilon * ds
            
        return s
        
    def nudged_phase(self, x, s_free, target, beta=1.0, steps=50, epsilon=0.5):
        """
        Phase 2: The output neurons are slightly forced ("nudged") toward the correct target.
        The perturbation ripples backwards through the symmetric weights to the hidden neurons.
        """
        s_beta = np.copy(s_free)
        
        for _ in range(steps):
            current = self.W.dot(rho(s_beta)) + self.W_in.dot(x) + self.b
            
            # The "Nudge": Apply an external driving force proportional to the error
            # specifically to the output neurons.
            y_indices = slice(self.n_hidden, self.n_total)
            error_signal = beta * (target - rho(s_beta[y_indices]))
            current[y_indices] += error_signal
            
            ds = -s_beta + current
            s_beta = s_beta + epsilon * ds
            
        return s_beta
        
    def train_step(self, x, target, alpha=0.1, beta=1.0):
        """
        Execute one complete trial and update the synaptic weights using the local learning rule.
        """
        # 1. Prediction
        s0 = self.free_phase(x)
        # 2. Correction
        sb = self.nudged_phase(x, s0, target, beta)
        
        # Obtain firing rates
        rho_0 = rho(s0)
        rho_beta = rho(sb)
        
        # 3. Local Hebbian Weight Update
        # The change in weights is proportional to the change in co-activation
        # between the nudged phase and the free phase. 
        # Astoundingly, this mathematically approximates backpropagation!
        delta_W = (np.outer(rho_beta, rho_beta) - np.outer(rho_0, rho_0)) / beta
        delta_W_in = (np.outer(rho_beta, x) - np.outer(rho_0, x)) / beta
        delta_b = (rho_beta - rho_0) / beta
        
        # Apply updates
        self.W += alpha * delta_W
        # Enforce symmetry and zero-diagonal
        self.W = (self.W + self.W.T) / 2
        np.fill_diagonal(self.W, 0)
        
        self.W_in += alpha * delta_W_in
        self.b += alpha * delta_b
        
        # Calculate standard Mean Squared Error for monitoring
        prediction = rho_0[self.n_hidden:]
        loss = 0.5 * np.sum((prediction - target)**2)
        return loss

    def predict(self, x):
        """Predict the output for a given input."""
        s = self.free_phase(x)
        return rho(s[self.n_hidden:])

# ==========================================
# Experiment 3: Learning XOR without Backwards Propagation!
# ==========================================
def main():
    print("Initializing Equilibrium Propagation Network...")
    # The XOR problem: inputs are 2D, output is 1D. We use 10 hidden neurons.
    # Increase hidden neurons to give the network more capacity to solve XOR
    network = EquilibriumPropagationNetwork(n_in=2, n_hidden=20, n_out=1)

    # Truth table for XOR
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    Y = np.array([[0], [1], [1], [0]])
    
    epochs = 4000
    beta = 1.0 # Stronger nudging phase
    learning_rate = 0.5 # High initial learning rate
    losses = []

    print(f"Training on XOR task for {epochs} epochs...")
    for epoch in range(epochs):
        epoch_loss = 0
        # Shuffle presentation order
        indices = np.random.permutation(len(X))
        
        # Simple learning rate decay
        current_lr = learning_rate * (1 - (epoch/epochs) * 0.9)
        
        for i in indices:
            x_sample = X[i]
            y_sample = Y[i]
            loss = network.train_step(x_sample, y_sample, alpha=current_lr, beta=beta)
            epoch_loss += loss
            
        losses.append(epoch_loss / len(X))
        
        if (epoch + 1) % 500 == 0:
            print(f"Epoch {epoch + 1}/{epochs} | Avg Loss: {losses[-1]:.4f}")

    # Evaluate
    print("\n--- Final Predictions ---")
    for i in range(len(X)):
        pred = network.predict(X[i])
        print(f"Input: {X[i]} | Target: {Y[i]} | Prediction: {pred[0]:.4f}")

    # Plot loss curve
    plt.figure(figsize=(8, 5))
    plt.plot(losses, label='MSE Loss')
    plt.title("EqProp Training Loss on XOR Task")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig('/Users/atanass/Documents/ebm/phase3_eqprop/eqprop_results.png')
    print("\nTraining curve saved to '/Users/atanass/Documents/ebm/phase3_eqprop/eqprop_results.png'")

if __name__ == "__main__":
    main()
