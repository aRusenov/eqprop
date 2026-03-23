import numpy as np
import matplotlib.pyplot as plt

class HopfieldNetwork:
    """
    A simple continuous-time Hopfield Network.
    This model demonstrates associative memory: it learns static patterns via Hebbian learning
    and can reconstruct them from noisy or incomplete inputs by settling into "energy minimums".
    """
    def __init__(self, size):
        self.size = size
        # Symmetric weight matrix initialized to zero
        self.W = np.zeros((size, size))
        
    def train(self, patterns):
        """
        Train the network using Hebbian learning.
        patterns: A list or array of binary patterns (usually 1 or -1) of length 'size'.
        """
        print(f"Training on {len(patterns)} patterns...")
        for p in patterns:
            # Hebbian rule: W_ij = sum(x_i * x_j)
            # Outer product of pattern with itself
            self.W += np.outer(p, p)
            
        # Ensure the diagonal is zero (no self-connections)
        np.fill_diagonal(self.W, 0)
        
        # Normalize weights by the number of neurons
        self.W /= self.size

    def energy(self, state):
        """
        Calculate the energy of a given state.
        E = -0.5 * sum(W_ij * x_i * x_j)
        Lower energy means the state is a stable "memory" (an attractor).
        """
        return -0.5 * np.dot(np.dot(state.T, self.W), state)

    def predict(self, input_state, steps=10, sync=False):
        """
        Run the network dynamics to retrieve a pattern from an input clue.
        input_state: The starting pattern (e.g., a noisy version of a memorized pattern).
        steps: How many iterations to run.
        sync: If True, update all neurons simultaneously. If False, update asynchronously.
        """
        state = np.copy(input_state)
        history = [np.copy(state)]
        energy_history = [self.energy(state)]

        print("Starting retrieval process...")
        for step in range(steps):
            if sync:
                # Synchronous update: update all neurons at once
                activation = np.dot(self.W, state)
                # Activation function: sign(x)
                state = np.sign(activation)
                # Handle case where activation is exactly 0 (keep previous state, though rare here)
                state[state == 0] = 1 
            else:
                # Asynchronous update: pick a random neuron to update
                for _ in range(self.size):
                    i = np.random.randint(0, self.size)
                    activation = np.dot(self.W[i], state)
                    state[i] = 1 if activation > 0 else -1
            
            history.append(np.copy(state))
            e = self.energy(state)
            energy_history.append(e)
            
            # Check for convergence (if energy stops changing)
            if step > 0 and energy_history[-1] == energy_history[-2]:
                print(f"Converged at step {step}")
                break

        return state, history, energy_history

# ==========================================
# Experiment 1: Memorizing Simple Patterns
# ==========================================
def generate_patterns(size, num_patterns):
    # Generate random patterns of 1s and -1s
    return np.random.choice([-1, 1], size=(num_patterns, size))

def add_noise(pattern, noise_level):
    noisy_pattern = np.copy(pattern)
    num_noisy_bits = int(noise_level * len(pattern))
    flip_indices = np.random.choice(len(pattern), num_noisy_bits, replace=False)
    # Flip the bits
    noisy_pattern[flip_indices] *= -1
    return noisy_pattern

def main():
    # 1. Setup the network
    size = 100 # 100 neurons (e.g., a 10x10 image)
    network = HopfieldNetwork(size)

    # 2. Create 3 distinct "memories"
    memories = generate_patterns(size, 3)
    
    # Let's forcibly make the first memory a simple split pattern just so we can visualize it easily
    # Top half 1, bottom half -1
    memories[0] = np.array([1]*50 + [-1]*50)

    # 3. Train the network
    network.train(memories)

    # 4. Test Pattern Completion (Associative Memory)
    # Take the first memory and corrupt 30% of it
    original_pattern = memories[0]
    noisy_cue = add_noise(original_pattern, noise_level=0.30)

    # 5. Let the network "think" and retrieve the memory
    print("\nRetrieving memory from a noisy cue (30% corrupted)...")
    retrieved_pattern, states_history, energy_hist = network.predict(noisy_cue, steps=15, sync=False)

    # 6. Calculate accuracy
    matches = np.sum(retrieved_pattern == original_pattern)
    accuracy = (matches / size) * 100
    print(f"Reconstruction Accuracy: {accuracy}%")

    # 7. Visualization
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    
    # Reshape 1D arrays into 10x10 grids for visualization
    axes[0].imshow(original_pattern.reshape(10, 10), cmap='gray')
    axes[0].set_title("Original Memory")
    axes[0].axis('off')

    axes[1].imshow(noisy_cue.reshape(10, 10), cmap='gray')
    axes[1].set_title("Noisy Cue Input")
    axes[1].axis('off')

    axes[2].imshow(retrieved_pattern.reshape(10, 10), cmap='gray')
    axes[2].set_title(f"Retrieved Output\n({accuracy}% Match)")
    axes[2].axis('off')

    axes[3].plot(energy_hist, marker='o')
    axes[3].set_title("Network Energy over Time")
    axes[3].set_xlabel("Update Steps")
    axes[3].set_ylabel("Energy (Lower = Stable)")

    plt.tight_layout()
    plt.savefig('hopfield_results.png')
    print("\nVisualization saved to 'hopfield_results.png'")

if __name__ == "__main__":
    main()
