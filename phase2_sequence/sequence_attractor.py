import numpy as np
import matplotlib.pyplot as plt

class SequenceAttractorNetwork:
    """
    A simple Asymmetric Hopfield Network.
    Uses symmetric weights to hold a pattern and asymmetric weights to transition to the next.
    """
    def __init__(self, size, transition_strength=1.2):
        self.size = size
        self.W_sym = np.zeros((size, size)) # Hold current state
        self.W_asym = np.zeros((size, size)) # Drive to next state
        self.transition_strength = transition_strength

    def train_sequence(self, patterns):
        """
        Train the network on a sequence of patterns: P1 -> P2 -> P3 -> P4 -> P1
        """
        num_patterns = len(patterns)
        print(f"Encoding sequence of {num_patterns} patterns...")
        
        # 1. Symmetric weights (Auto-association to stabilize the patterns)
        for p in patterns:
            self.W_sym += np.outer(p, p)
        np.fill_diagonal(self.W_sym, 0)
        self.W_sym /= self.size

        # 2. Asymmetric weights (Hetero-association to move the sequence forward)
        for i in range(num_patterns - 1):
            p_current = patterns[i]
            p_next = patterns[i+1]
            self.W_asym += np.outer(p_next, p_current)
        
        # Loop the sequence back to the start
        self.W_asym += np.outer(patterns[0], patterns[-1])
        
        np.fill_diagonal(self.W_asym, 0)
        self.W_asym /= self.size

    def predict(self, input_state, steps=10):
        """
        Run the network dynamics to observe sequence generation.
        """
        state = np.copy(input_state)
        history = [np.copy(state)]

        W_total = self.W_sym + (self.transition_strength * self.W_asym)

        print("Initiating sequence replay...")
        for step in range(steps):
             activation = np.dot(W_total, state)
             state = np.sign(activation)
             state[state == 0] = 1 
             
             history.append(np.copy(state))

        return history

# ==========================================
# Experiment 2: Sequence Replay
# ==========================================
def main():
    # 1. Setup the network
    size = 100 
    network = SequenceAttractorNetwork(size, transition_strength=1.5)

    # 2. Create 4 distinct patterns
    patterns = []
    # Pattern A: Top half active
    patterns.append(np.array([1]*50 + [-1]*50))
    # Pattern B: Left half active
    pB = np.array([[-1]*5 + [1]*5]*10).flatten()
    patterns.append(pB)
    # Pattern C: Bottom half active
    patterns.append(np.array([-1]*50 + [1]*50))
    # Pattern D: Right half active
    pD = np.array([[1]*5 + [-1]*5]*10).flatten()
    patterns.append(pD)

    # 3. Train the sequence A -> B -> C -> D -> A
    network.train_sequence(patterns)

    # 4. Cue the network with just Pattern A
    print("\nCueing with Pattern A...")
    cue = patterns[0]
    states_history = network.predict(cue, steps=10)

    # 5. Visualization
    fig, axes = plt.subplots(1, 6, figsize=(18, 3))
    
    axes[0].imshow(cue.reshape(10, 10), cmap='gray')
    axes[0].set_title("Initial Cue (t=0)")
    axes[0].axis('off')

    for i in range(1, 6):
        axes[i].imshow(states_history[i].reshape(10, 10), cmap='gray')
        axes[i].set_title(f"State at t={i}")
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig('/Users/atanass/Documents/ebm/phase2_sequence/sequence_results.png')
    print("\nVisualization saved to '/Users/atanass/Documents/ebm/phase2_sequence/sequence_results.png'")

if __name__ == "__main__":
    main()
