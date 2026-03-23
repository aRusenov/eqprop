import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

class ActiveInferenceHippocampus:
    """
    A simplified Active Inference model of the CA3-CA1 hippocampal circuit.
    
    In Active Inference, the brain minimizes "Variational Free Energy" (Surprise).
    It does this through two mechanisms:
    1. Perceptual Inference: Updating internal states (CA3) to better predict sensory input.
    2. Active Inference: Taking action (moving) to make sensory input match internal predictions.
    
    Here, CA3 acts as the Generative Sequence Model (Predictor).
    CA1 acts as the Comparator, calculating the Prediction Error between CA3's guess and 
    the actual sensory input coming from the Entorhinal Cortex (EC).
    """
    def __init__(self, n_states, n_obs):
        self.n_states = n_states # Internal CA3 states (Context)
        self.n_obs = n_obs       # Sensory EC states (Observation)
        
        # A matrix: Likelihood mapping from Internal States to Observations
        # "If I am in internal state i, what observation do I expect?"
        # Standard Active Inference terminology uses A for the observation model
        self.A = np.eye(self.n_obs, self.n_states)
        
        # B matrix: Transition mapping between Internal States over time
        # "If I am in state i and take action u, what state j will I end up in?"
        # For simplicity, we assume a deterministic 1D circular track with 1 action ("move forward")
        self.B = np.zeros((self.n_states, self.n_states))
        for i in range(self.n_states - 1):
            self.B[i+1, i] = 1.0
        self.B[0, self.n_states - 1] = 1.0 # Loop back
        
        # We add some uncertainty/blur to the transition to make inference necessary
        self.B = self.B * 0.9 + 0.1 / self.n_states
        self.B = self.B / self.B.sum(axis=0) # Normalize columns to be probabilities
        
    def infer_state(self, observation, prior_state, num_iterations=20, lr=0.1):
        """
        Perceptual Inference (Minimizing Free Energy / Prediction Error).
        Given a prior belief (from the previous time step) and a new observation,
        update the current belief state.
        """
        # Our prior belief of where we are now, based purely on where we WERE
        predicted_state = self.B.dot(prior_state)
        
        # Initialize our current belief as the prior
        # Log space is often used in Active Inference to compute Free Energy gradients easily
        log_belief = np.log(predicted_state + 1e-8)
        
        free_energy_history = []
        
        # Gradient descent on Variational Free Energy
        for _ in range(num_iterations):
            belief = np.exp(log_belief)
            belief /= np.sum(belief) # Softmax to ensure it's a probability distribution
            
            # 1. How well does our belief predict the observation? (Likelihood Error)
            # This is analogous to the error signal computed in CA1
            predicted_obs = self.A.dot(belief)
            obs_error = observation - predicted_obs
            
            # 2. How far is our belief from our prior prediction? (Complexity Error)
            prior_error = belief - predicted_state
            
            # The Free Energy gradient is a combination of these two errors.
            # We want to match the observation WITHOUT deviating too far from our sequence prior.
            dF = -self.A.T.dot(obs_error) + prior_error
            
            # Update log belief (Gradient Descent)
            log_belief -= lr * dF
            
            # Calculate total Free Energy for tracking:
            # F = Accuracy (Expected Log Likelihood) + Complexity (KL Divergence)
            accuracy = -np.sum(observation * np.log(predicted_obs + 1e-8))
            complexity = np.sum(belief * np.log((belief + 1e-8) / (predicted_state + 1e-8)))
            free_energy = accuracy + complexity
            free_energy_history.append(free_energy)
            
        final_belief = np.exp(log_belief)
        final_belief /= np.sum(final_belief)
        
        return final_belief, free_energy_history

# ==========================================
# Experiment 5: Navigation via Prediction Error Minimization
# ==========================================
def main():
    print("Initializing Active Inference Hippocampal Model...")
    
    # Let's model a rat on a circular track with 10 distinct locations
    n_locations = 10
    agent = ActiveInferenceHippocampus(n_states=n_locations, n_obs=n_locations)
    
    # 1. The True Environment (The track)
    true_states = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    
    # The agent's sensory perception of these states is noisy!
    # Sometimes the EC sends a blurry signal to CA1.
    def get_noisy_observation(true_state_idx):
        obs = np.zeros(n_locations)
        obs[true_state_idx] = 0.7
        # Leak some probability to adjacent states
        obs[(true_state_idx - 1) % n_locations] = 0.15
        obs[(true_state_idx + 1) % n_locations] = 0.15
        return obs

    # 2. The Agent's Internal State
    # Start with a uniform distribution (completely lost)
    current_belief = np.ones(n_locations) / n_locations
    
    beliefs_over_time = []
    observations_over_time = []
    fe_over_time = []
    
    print("Rat begins navigating the circuit...")
    # Rat runs around the track for 15 time steps
    for t in range(15):
        # The rat physically moves to the next state
        physical_state = true_states[t % len(true_states)]
        
        # The Entorhinal Cortex provides a noisy sensory observation
        sensory_obs = get_noisy_observation(physical_state)
        observations_over_time.append(sensory_obs)
        
        # The Hippocampus performs inference to minimize Free Energy
        current_belief, fe_hist = agent.infer_state(sensory_obs, current_belief)
        
        beliefs_over_time.append(current_belief)
        fe_over_time.append(fe_hist[-1]) # Store the final optimized free energy
        
        guessed_location = np.argmax(current_belief)
        print(f"Time {t:02d} | True Loc: {physical_state} | Guessed Loc: {guessed_location} | Free Energy: {fe_hist[-1]:.3f}")

    # ==========================================
    # Visualization
    # ==========================================
    beliefs_matrix = np.array(beliefs_over_time).T
    obs_matrix = np.array(observations_over_time).T
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [2, 2, 1]})
    
    # Plot Noisy Sensory Observations (EC)
    im1 = axes[0].imshow(obs_matrix, aspect='auto', cmap='Reds', origin='lower')
    axes[0].set_title("Sensory Input from Entorhinal Cortex (Noisy Observations)")
    axes[0].set_ylabel("Spatial Location")
    fig.colorbar(im1, ax=axes[0])
    
    # Plot Internal Belief State (CA3)
    im2 = axes[1].imshow(beliefs_matrix, aspect='auto', cmap='Blues', origin='lower')
    axes[1].set_title("Hippocampal Belief State (Posterior Probability)")
    axes[1].set_ylabel("Spatial Location")
    fig.colorbar(im2, ax=axes[1])
    
    # Plot Free Energy Minimization
    axes[2].plot(fe_over_time, marker='o', color='purple')
    axes[2].set_title("Variational Free Energy (Surprise) over Time")
    axes[2].set_xlabel("Time Step")
    axes[2].set_ylabel("Free Energy")
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig('/Users/atanass/Documents/ebm/phase5_active_inference/active_inference_results.png')
    print("\nVisualization saved to '/Users/atanass/Documents/ebm/phase5_active_inference/active_inference_results.png'")

if __name__ == "__main__":
    main()
