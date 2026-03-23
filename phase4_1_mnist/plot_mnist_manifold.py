import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from matplotlib.colors import ListedColormap, BoundaryNorm

def main():
    data_path = '/Users/atanass/Documents/ebm/phase4_1_mnist/manifold_data.npy'
    if not os.path.exists(data_path):
        print(f"Error: Could not find manifold data at {data_path}. Please run eqprop_mnist_seq.py first.")
        return
        
    print("Loading Manifold Data...")
    # manifold_data is a list of tuples: (macro_step_index, micro_step_index, 300d_hidden_state)
    manifold_data = np.load(data_path, allow_pickle=True)
    
    # Extract components
    macro_steps = np.array([m[0] for m in manifold_data]) # Which digit transition we are on (0 to 7)
    hidden_states = np.array([m[2] for m in manifold_data])
    
    print(f"Loaded {len(hidden_states)} states from {macro_steps[-1]+1} sequence transitions.")
    
    # Define the true digits being targeted at each macro step.
    # The sequence target loop is: 2 -> 3 -> 4 -> 1 -> 2 -> 3 -> 4 -> 1
    # Step 0 is targeting 2, Step 1 targeting 3, etc.
    target_digits = np.array([(s % 4) + 2 for s in macro_steps])
    target_digits[target_digits == 5] = 1
    
    print("Computing PCA Projection (300D -> 3D)...")
    pca = PCA(n_components=3)
    states_3d = pca.fit_transform(hidden_states)
    
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=20, azim=45) # Set a nice viewing angle
    
    # Define specific colors for each digit to make the clusters clear
    digit_color_map = {
        1: 'blue',
        2: 'green',
        3: 'orange',
        4: 'purple'
    }
    
    print("Plotting Manifold Trajectories...")
    # First, draw faint lines connecting the trajectory
    ax.plot(states_3d[:, 0], states_3d[:, 1], states_3d[:, 2], color='gray', linewidth=0.5, alpha=0.3)
    
    # Then scatter plot the points, colored tightly by the digit they are currently targeting
    for digit in [1, 2, 3, 4]:
        mask = (target_digits == digit)
        ax.scatter(states_3d[mask, 0], states_3d[mask, 1], states_3d[mask, 2], 
                   color=digit_color_map[digit], label=f"Seeking Digit '{digit}'", s=15, alpha=0.6)
                   
    # Mark the start of each macro "kick" (t=0 of each macro step)
    for i in range(macro_steps[-1] + 1):
        start_idx = i * 100
        target_d = (i % 4) + 2
        if target_d == 5: target_d = 1
        
        ax.scatter(states_3d[start_idx, 0], states_3d[start_idx, 1], states_3d[start_idx, 2], 
                   color='red', s=80, edgecolor='black', zorder=5)
                   
        ax.text(states_3d[start_idx, 0], states_3d[start_idx, 1], states_3d[start_idx, 2] + 0.05, 
                f"Kick -> {target_d}", color='black', fontsize=12, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))
                
    ax.set_title("Neural Manifold of CA3 Hidden Layer across Episodic Replay\n(PCA of 300D EqProp Generative Sequence)", pad=20, fontsize=14)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_zlabel(f"PC3 ({pca.explained_variance_ratio_[2]*100:.1f}%)")
    
    # Adjust legend
    leg = ax.legend(loc='upper right', frameon=True, fontsize=11)
    leg.set_title("Network Dynamics", prop={'weight':'bold'})
    
    plt.tight_layout()
    save_path = '/Users/atanass/Documents/ebm/phase4_1_mnist/eqprop_mnist_manifold_colored.png'
    plt.savefig(save_path, dpi=150)
    print(f"Success! Colored manifold visualization saved to {save_path}")

if __name__ == "__main__":
    main()
