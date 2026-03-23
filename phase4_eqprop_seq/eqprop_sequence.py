import numpy as np
import matplotlib.pyplot as plt

def rho(x):
    """Standard Sigmoid Activation"""
    return 1.0 / (1.0 + np.exp(-x))

class EqPropSequenceNetwork:
    """
    A recurrent energy-based model trained with Equilibrium Propagation 
    to learn temporal sequences (Phase 4).
    To break the temporal symmetry and prevent the network from collapsing into 
    a single fixed point, we explicitly separate the input Context (state t)
    from the Prediction (state t+1).
    """
    def __init__(self, n_visible, n_hidden):
        self.n_in = n_visible
        self.n_out = n_visible
        self.n_hidden = n_hidden
        self.n_total = self.n_hidden + self.n_out
        
        # Recurrent weights between hidden and output states
        limit = np.sqrt(6 / self.n_total)
        self.W = np.random.uniform(-limit, limit, (self.n_total, self.n_total))
        self.W = (self.W + self.W.T) / 2 # Optional symmetry for pure EqProp
        np.fill_diagonal(self.W, 0)
        
        # Feedforward weights from the clamped Context t
        self.W_in = np.random.uniform(-limit, limit, (self.n_total, self.n_in))
        
        self.b = np.zeros(self.n_total)
        
    def free_phase(self, x_current, steps=100, epsilon=0.5):
        """
        Phase 1: The network predicts the NEXT state in the sequence 
        based on the CURRENT state (x_current) acting as constant context.
        """
        s = np.zeros(self.n_total)
        
        for _ in range(steps):
             # x_current acts as a constant external current
            current = self.W.dot(rho(s)) + self.W_in.dot(x_current) + self.b
            ds = -s + current
            s += epsilon * ds
            
        return s
        
    def nudged_phase(self, x_current, s_free, x_next_target, beta=1.0, steps=100, epsilon=0.5):
        """
        Phase 2: The output neurons are nudged toward the true NEXT state in the sequence.
        """
        s_beta = np.copy(s_free)
        
        for _ in range(steps):
            current = self.W.dot(rho(s_beta)) + self.W_in.dot(x_current) + self.b
            
            # The Nudge is applied to the output units
            y_indices = slice(self.n_hidden, self.n_total)
            error_signal = beta * (x_next_target - rho(s_beta[y_indices]))
            current[y_indices] += error_signal
            
            ds = -s_beta + current
            s_beta = s_beta + epsilon * ds
            
        return s_beta
        
    def train_step(self, x_current, x_next_target, alpha=0.1, beta=1.0):
        """
        Learn the transition x_current -> x_next_target using EqProp local rule.
        """
        s0 = self.free_phase(x_current)
        sb = self.nudged_phase(x_current, s0, x_next_target, beta)
        
        rho_0 = rho(s0)
        rho_beta = rho(sb)
        
        # EqProp Weight Updates
        delta_W = (np.outer(rho_beta, rho_beta) - np.outer(rho_0, rho_0)) / beta
        delta_W_in = (np.outer(rho_beta, x_current) - np.outer(rho_0, x_current)) / beta
        delta_b = (rho_beta - rho_0) / beta
        
        self.W += alpha * delta_W
        self.W = (self.W + self.W.T) / 2
        np.fill_diagonal(self.W, 0)
        
        self.W_in += alpha * delta_W_in
        self.b += alpha * delta_b
        
        prediction = rho_0[self.n_hidden:]
        loss = 0.5 * np.sum((prediction - x_next_target)**2)
        return loss

    def generate_sequence(self, start_pattern, steps=5):
        """
        Give the network a cue and let it autonomously generate the sequence.
        """
        history = [start_pattern]
        current_state = np.copy(start_pattern)
        
        print("Initiating sequence replay...")
        for _ in range(steps):
            next_state_potential = self.free_phase(current_state)
            next_state_firing = rho(next_state_potential[self.n_hidden:])
            
            # Clean up the output state to feed it forward as the next context
            next_state_binary = np.where(next_state_firing > 0.5, 1.0, 0.0)
            history.append(next_state_binary)
            current_state = next_state_binary
            
        return history

# ==========================================
# Experiment 4: Learning a Sequence with EqProp
# ==========================================
def main():
    print("Initializing EqProp Network for Sequence Learning...")
    visible_size = 100 # 10x10 grids
    hidden_size = 50   # Context mapping
    network = EqPropSequenceNetwork(n_visible=visible_size, n_hidden=hidden_size)

    # 4 distinct patterns
    patterns = []
    # Pattern A: Top half active
    patterns.append(np.array([1.0]*50 + [0.0]*50))
    # Pattern B: Left half active
    pB = np.array([[1.0]*5 + [0.0]*5]*10).flatten()
    patterns.append(pB)
    # Pattern C: Bottom half active
    patterns.append(np.array([0.0]*50 + [1.0]*50))
    # Pattern D: Right half active
    pD = np.array([[0.0]*5 + [1.0]*5]*10).flatten()
    patterns.append(pD)

    epochs = 400
    learning_rate = 0.5 
    beta = 1.0 
    losses = []

    print(f"Training sequence A -> B -> C -> D -> A for {epochs} epochs...")
    for epoch in range(epochs):
        epoch_loss = 0
        current_lr = learning_rate * (1 - (epoch/epochs) * 0.9)
        
        transitions = [
            (patterns[0], patterns[1]),
            (patterns[1], patterns[2]),
            (patterns[2], patterns[3]),
            (patterns[3], patterns[0]) 
        ]
        
        np.random.shuffle(transitions)
        
        for x_curr, x_next in transitions:
            loss = network.train_step(x_curr, x_next, alpha=current_lr, beta=beta)
            epoch_loss += loss
            
        losses.append(epoch_loss / len(transitions))
        
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch + 1}/{epochs} | Avg Transition Loss: {losses[-1]:.4f}")

    print("\nCueing trained network with Pattern A...")
    cue = patterns[0]
    states_history = network.generate_sequence(cue, steps=4)

    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    
    axes[0].imshow(cue.reshape(10, 10), cmap='gray', vmin=0, vmax=1)
    axes[0].set_title("Initial Cue (t=0)")
    axes[0].axis('off')

    for i in range(1, 5):
        axes[i].imshow(states_history[i].reshape(10, 10), cmap='gray', vmin=0, vmax=1)
        axes[i].set_title(f"State at t={i}")
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig('/Users/atanass/Documents/ebm/phase4_eqprop_seq/eqprop_seq_results.png')
    print("\nVisualization saved to '/Users/atanass/Documents/ebm/phase4_eqprop_seq/eqprop_seq_results.png'")

if __name__ == "__main__":
    main()
