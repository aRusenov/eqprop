import os
import urllib.request
import gzip
import numpy as np
import matplotlib.pyplot as plt

def rho(x):
    """Standard Sigmoid Activation"""
    return 1.0 / (1.0 + np.exp(-x))

# ==========================================
# MNIST Helper Functions
# ==========================================
def download_mnist():
    """Downloads MNIST images and labels if not present."""
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz"
    ]
    
    data_dir = "/Users/atanass/Documents/ebm/phase4_1_mnist/data/"
    os.makedirs(data_dir, exist_ok=True)
    
    for file in files:
        filepath = os.path.join(data_dir, file)
        if not os.path.exists(filepath):
            print(f"Downloading {file}...")
            urllib.request.urlretrieve(base_url + file, filepath)
            
    return data_dir

def load_mnist_images(filepath):
    with gzip.open(filepath, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    return data.reshape(-1, 784) / 255.0  # Normalize to [0, 1]

def load_mnist_labels(filepath):
    with gzip.open(filepath, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=8)
    return data

# ==========================================
# EqProp Sequence Network
# ==========================================
class EqPropMNISTSequenceNetwork:
    """
    The Phase 4 architecture scaled up for 784-dimensional MNIST patterns.
    """
    def __init__(self, n_visible, n_hidden):
        self.n_in = n_visible
        self.n_out = n_visible
        self.n_hidden = n_hidden
        self.n_total = self.n_hidden + self.n_out
        
        limit = np.sqrt(6 / self.n_total)
        self.W = np.random.uniform(-limit, limit, (self.n_total, self.n_total))
        self.W = (self.W + self.W.T) / 2
        np.fill_diagonal(self.W, 0)
        
        self.W_in = np.random.uniform(-limit, limit, (self.n_total, self.n_in))
        self.b = np.zeros(self.n_total)
        
    def free_phase(self, x_current, s_init=None, steps=100, epsilon=0.5):
        if s_init is None:
            s = np.zeros(self.n_total)
        else:
            s = np.copy(s_init)
            
        for _ in range(steps):
            current = self.W.dot(rho(s)) + self.W_in.dot(x_current) + self.b
            ds = -s + current
            s = s + epsilon * ds
        return s
        
    def nudged_phase(self, x_current, s_free, x_next_target, beta=1.0, steps=100, epsilon=0.5):
        s_beta = np.copy(s_free)
        for _ in range(steps):
            current = self.W.dot(rho(s_beta)) + self.W_in.dot(x_current) + self.b
            y_indices = slice(self.n_hidden, self.n_total)
            error_signal = beta * (x_next_target - rho(s_beta[y_indices]))
            current[y_indices] += error_signal
            ds = -s_beta + current
            s_beta = s_beta + epsilon * ds
        return s_beta
        
    def train_step(self, x_current, x_next_target, alpha=0.1, beta=1.0):
        s0 = self.free_phase(x_current)
        sb = self.nudged_phase(x_current, s0, x_next_target, beta)
        
        rho_0 = rho(s0)
        rho_beta = rho(sb)
        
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

    def generate_sequence(self, start_pattern, steps=4, record_manifold=False):
        history = [start_pattern]
        current_state = np.copy(start_pattern)
        
        manifold_data = [] # stores (step_index, micro_step, hidden_state)
        
        # Biologically Plausible Persistent State:
        # Instead of resetting the membrane potentials to 0, we maintain the 
        # previous state. The new input 'x_current' must physically yank it 
        # from the previous attractor valley to the new one.
        s_persistent = np.zeros(self.n_total) 
        
        print("Initiating MNIST sequence replay with Persistent State...")
        for step_idx in range(steps):
            if record_manifold:
                s = np.copy(s_persistent)
                for micro_step in range(100):
                    current = self.W.dot(rho(s)) + self.W_in.dot(current_state) + self.b
                    ds = -s + current
                    s = s + 0.5 * ds
                    manifold_data.append((step_idx, micro_step, rho(s[:self.n_hidden])))
                next_state_potential = s
            else:
                next_state_potential = self.free_phase(current_state, s_init=s_persistent)
                
            # Update the persistent state for the next macro kick
            s_persistent = next_state_potential
            
            next_state_firing = rho(next_state_potential[self.n_hidden:])
            history.append(next_state_firing)
            current_state = next_state_firing
            
        if record_manifold:
            return history, manifold_data
        else:
            return history

# ==========================================
# Phase 4.1: Learning a Digit Sequence with Metrics
# ==========================================
def main():
    print("Preparing MNIST dataset from Google mirror...")
    data_dir = download_mnist()
    
    # Load data
    X_train = load_mnist_images(os.path.join(data_dir, "train-images-idx3-ubyte.gz"))
    Y_train = load_mnist_labels(os.path.join(data_dir, "train-labels-idx1-ubyte.gz"))

    # Extract one sample of digits 1, 2, 3, 4
    patterns = []
    print("Extracting representative digits (1, 2, 3, 4)...")
    for digit in [1, 2, 3, 4]:
        idx = np.where(Y_train == digit)[0][0]
        patterns.append(X_train[idx])
        
    visible_size = 784 # 28x28 MNIST
    hidden_size = 300  # More hidden capacity needed for 784D data
    
    print(f"Initializing EqProp Network ({visible_size} Visible, {hidden_size} Hidden)...")
    network = EqPropMNISTSequenceNetwork(n_visible=visible_size, n_hidden=hidden_size)

    epochs = 400
    learning_rate = 0.5 
    beta = 1.0 
    losses = []

    print(f"Training sequence 1 -> 2 -> 3 -> 4 -> 1 for {epochs} epochs...")
    for epoch in range(epochs):
        epoch_loss = 0
        current_lr = learning_rate * (1 - (epoch/epochs) * 0.9)
        
        transitions = [
            (patterns[0], patterns[1]), # 1 -> 2
            (patterns[1], patterns[2]), # 2 -> 3
            (patterns[2], patterns[3]), # 3 -> 4
            (patterns[3], patterns[0])  # 4 -> 1
        ]
        
        np.random.shuffle(transitions)
        
        for x_curr, x_next in transitions:
            loss = network.train_step(x_curr, x_next, alpha=current_lr, beta=beta)
            epoch_loss += loss
            
        losses.append(epoch_loss / len(transitions))
        
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch + 1}/{epochs} | Avg Transition Loss: {losses[-1]:.4f}")

    print("\nCueing trained network with Pattern 1...")
    cue = patterns[0]
    # We run 8 steps to see it loop twice across the manifold
    states_history, manifold_data = network.generate_sequence(cue, steps=8, record_manifold=True)

    # ------------------------------------------
    # Quantitative Evaluation
    # ------------------------------------------
    print("\n--- Quantitative Evaluation ---")
    mse_scores = []
    cosine_sims = []
    for i in range(1, 9):
        target = patterns[i % 4]
        generated = states_history[i]
        
        # Mean Squared Error (Standard for continuous EBMs)
        mse = np.mean((generated - target)**2)
        mse_scores.append(mse)
        
        # Cosine Similarity (Measures structural alignment irrespective of magnitude)
        cos_sim = np.dot(generated, target) / (np.linalg.norm(generated) * np.linalg.norm(target) + 1e-8)
        cosine_sims.append(cos_sim)
        
        print(f"Step {i}: Digit {i % 4 + 1} | MSE: {mse:.4f} | Cosine Sim: {cos_sim:.4f}")
        
    print(f"\nAverage Sequence MSE: {np.mean(mse_scores):.4f}")
    print(f"Average Sequence Cosine Sim: {np.mean(cosine_sims):.4f}")

    # ------------------------------------------
    # Manifold Generation (Save to Disk)
    # ------------------------------------------
    print("\n--- Saving Neural Manifold Data ---")
    # Save the raw manifold data for fast offline plotting
    np.save('/Users/atanass/Documents/ebm/phase4_1_mnist/manifold_data.npy', 
            np.array(manifold_data, dtype=object), allow_pickle=True)
    print("Saved raw manifold data to /Users/atanass/Documents/ebm/phase4_1_mnist/manifold_data.npy")

    # ------------------------------------------
    # Save Model Weights for API Server
    # ------------------------------------------
    print("\n--- Saving Model Weights for Web App ---")
    np.savez('/Users/atanass/Documents/ebm/phase4_1_mnist/eqprop_weights.npz',
             W=network.W, W_in=network.W_in, b=network.b, 
             n_visible=visible_size, n_hidden=hidden_size)
    print("Saved weights to /Users/atanass/Documents/ebm/phase4_1_mnist/eqprop_weights.npz")
    
    # Save target patterns for PCA background reference
    np.save('/Users/atanass/Documents/ebm/phase4_1_mnist/target_patterns.npy', np.array(patterns))

    # ==========================================
    # Visualization & Reporting
    # ==========================================
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    
    # Plot 1: Qualitative Generated Sequence
    axes[0, 0].imshow(cue.reshape(28, 28), cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title("Initial Cue (t=0)")
    axes[0, 0].axis('off')

    for i in range(1, 5):
        axes[0, i].imshow(states_history[i].reshape(28, 28), cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title(f"Gen State t={i}")
        axes[0, i].axis('off')

    # Plot 2: True Target Sequence for visual comparison
    axes[1, 0].imshow(patterns[0].reshape(28, 28), cmap='Blues', vmin=0, vmax=1)
    axes[1, 0].set_title("Target (t=0)")
    axes[1, 0].axis('off')
    
    for i in range(1, 5):
        axes[1, i].imshow(patterns[i % 4].reshape(28, 28), cmap='Blues', vmin=0, vmax=1)
        axes[1, i].set_title(f"Target t={i}")
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.savefig('/Users/atanass/Documents/ebm/phase4_1_mnist/eqprop_mnist_seq_results.png')
    
    # Plot 3: Quantitative Training Loss Curve
    plt.figure(figsize=(8, 5))
    plt.plot(losses, color='coral', linewidth=2)
    plt.title("EqProp Training Transition Loss (MSE)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('/Users/atanass/Documents/ebm/phase4_1_mnist/eqprop_mnist_metrics.png')
    
    print("\nVisualizations saved to:")
    print(" - /Users/atanass/Documents/ebm/phase4_1_mnist/eqprop_mnist_seq_results.png")
    print(" - /Users/atanass/Documents/ebm/phase4_1_mnist/eqprop_mnist_metrics.png")

if __name__ == "__main__":
    main()
