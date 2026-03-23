import os
import gzip
import numpy as np
import matplotlib.pyplot as plt

def rho(x):
    return 1.0 / (1.0 + np.exp(-x))

# Reuse the data dir from phase 4.1
DATA_DIR = "/Users/atanass/Documents/ebm/phase4_1_mnist/data/"

def load_mnist_images(filepath):
    with gzip.open(filepath, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    return data.reshape(-1, 784) / 255.0

def load_mnist_labels(filepath):
    with gzip.open(filepath, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=8)
    return data

class DentateGyrus:
    """
    Biological Dentate Gyrus: massive expansion & sparsification.
    Orthogonalizes dense sensory inputs + context into non-overlapping codes.
    """
    def __init__(self, n_img=784, n_context=6, n_dg=2000, sparsity=0.05):
        self.n_input = n_img + n_context
        self.n_dg = n_dg
        self.k = int(self.n_dg * sparsity) # 2000 * 0.05 = 100 active neurons
        # Random Gaussian expansion W (fixed/non-plastic in this toy model)
        limit = np.sqrt(3 / self.n_input)
        self.W = np.random.uniform(-limit, limit, (self.n_dg, self.n_input))
        
    def orthogonalize(self, x_img, x_context):
        # Concatenate image with top-down context (time + episode ID)
        x_in = np.concatenate([x_img.flatten(), x_context.flatten()])
        activation = self.W.dot(x_in)
        
        # k-WTA (k Winners Take All) keeps only the highest active neurons
        threshold = np.sort(activation)[-self.k]
        sparse_out = np.zeros(self.n_dg)
        sparse_out[activation >= threshold] = 1.0
        return sparse_out

class EqPropCA3:
    """
    EqProp network tracking sequences of DG transitions.
    n_in: Dentate Gyrus sparse code (2000D)
    n_out: Reconstructed image for next state (784D)
    n_hidden: CA3 Recurrent Collaterals (400D)
    """
    def __init__(self, n_in, n_out, n_hidden):
        self.n_in = n_in
        self.n_out = n_out
        self.n_hidden = n_hidden
        self.n_total = self.n_hidden + self.n_out
        
        limit = np.sqrt(6 / self.n_total)
        self.W = np.random.uniform(-limit, limit, (self.n_total, self.n_total))
        self.W = (self.W + self.W.T) / 2
        np.fill_diagonal(self.W, 0)
        
        self.W_in = np.random.uniform(-limit, limit, (self.n_total, self.n_in))
        self.b = np.zeros(self.n_total)
        
    def free_phase(self, x_current, s_init=None, steps=60, epsilon=0.5, record_manifold=False, manifold_data=None, step_info=None):
        if s_init is None:
            s = np.zeros(self.n_total)
        else:
            s = np.copy(s_init)
            
        for micro_step in range(steps):
            current = self.W.dot(rho(s)) + self.W_in.dot(x_current) + self.b
            s = s + epsilon * (-s + current)
            if record_manifold and manifold_data is not None:
                manifold_data.append((*step_info, micro_step, rho(s[:self.n_hidden])))
        return s
        
    def nudged_phase(self, x_current, s_free, x_next_target, beta=1.0, steps=60, epsilon=0.5):
        s_beta = np.copy(s_free)
        y_indices = slice(self.n_hidden, self.n_total)
        for _ in range(steps):
            current = self.W.dot(rho(s_beta)) + self.W_in.dot(x_current) + self.b
            error_signal = beta * (x_next_target - rho(s_beta[y_indices]))
            current[y_indices] += error_signal
            s_beta = s_beta + epsilon * (-s_beta + current)
        return s_beta
        
    def train_step(self, x_current, x_next_target, alpha=0.1, beta=1.0, s_init=None):
        s0 = self.free_phase(x_current, s_init=s_init)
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
        loss = 0.5 * np.mean((prediction - x_next_target)**2)
        return loss, s0

def get_context(seq_idx, step_idx):
    # 3 sequences total, 3 steps per sequence = 6D contextual vector
    # This represents high-level Entorhinal state (Episodic ID + Time Ticks)
    c_seq = np.zeros(3)
    c_seq[seq_idx] = 1.0   # Semantic/Episodic Context (Which sequence are we in?)
    
    c_time = np.zeros(3)
    c_time[step_idx] = 1.0 # Temporal Context (A ticking clock for duplicate digits)
    
    return np.concatenate([c_seq, c_time])

def main():
    print("Loading MNIST Data from local Phase 4.1 cache...")
    try:
        X_train = load_mnist_images(os.path.join(DATA_DIR, "train-images-idx3-ubyte.gz"))
        Y_train = load_mnist_labels(os.path.join(DATA_DIR, "train-labels-idx1-ubyte.gz"))
    except FileNotFoundError:
        print("Please run phase 4.1 first to download MNIST data cache.")
        return

    # Extract single digits for our sequences
    # Seq 0: 1 -> 2 -> 3  (Overlaps on 2)
    # Seq 1: 8 -> 2 -> 5  (Overlaps on 2)
    # Seq 2: 4 -> 4 -> 7  (Duplicate internal digit tests temporal stability)
    digits_needed = [1, 2, 3, 8, 5, 4, 7]
    digit_images = {}
    for d in digits_needed:
        idx = np.where(Y_train == d)[0][0]
        digit_images[d] = X_train[idx]

    sequences = [
        [digit_images[1], digit_images[2], digit_images[3]],
        [digit_images[8], digit_images[2], digit_images[5]],
        [digit_images[4], digit_images[4], digit_images[7]]
    ]
    
    n_dg = 2000
    n_context = 6
    
    print(f"Initializing Dentate Gyrus (784 + 6D Context) -> {n_dg}D Sparse...")
    dg = DentateGyrus(n_img=784, n_context=n_context, n_dg=n_dg, sparsity=0.05)
    
    print("Initializing CA3 EqProp Network...")
    net = EqPropCA3(n_in=n_dg, n_out=784, n_hidden=400)
    
    epochs = 200 # Training sparse populations takes slightly longer to settle
    lr = 0.5     # Heavier learning rate for 2000D input
    
    print("Training overlapping branch transitions WITH orthogonal context...")
    for epoch in range(epochs):
        epoch_loss = 0
        current_lr = lr * (1 - (epoch/epochs) * 0.9)
        
        # Batch transitions
        transitions = []
        for s_idx, seq in enumerate(sequences):
            # 3 items per sequence -> 2 directed transitions
            for t in range(2):
                img_curr = seq[t]
                img_next = seq[t+1]
                
                # Biologically, context comes from above and joins the sensory feed
                ctx_curr = get_context(s_idx, t)
                dg_curr_code = dg.orthogonalize(img_curr, ctx_curr)
                
                transitions.append((dg_curr_code, img_next))
                
        np.random.shuffle(transitions)
        
        for dg_x, img_y in transitions:
            loss, _ = net.train_step(dg_x, img_y, alpha=current_lr, beta=1.0)
            epoch_loss += loss
            
        if (epoch+1) % 25 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Avg Loss: {epoch_loss/len(transitions):.4f}")
            
    # ---------------------------------------------------------
    # Inference / Recall testing
    # ---------------------------------------------------------
    print("\n--- Testing EqProp Sequence Disambiguation ---")
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    titles = ["Seq 0: 1 -> 2 -> 3", "Seq 1: 8 -> 2 -> 5", "Seq 2: 4 -> 4 -> 7"]
    
    manifold_data = [] # stores (seq_idx, macro_step, micro_step, hidden_state)
    
    for s_idx, seq in enumerate(sequences):
        s_persistent = None
        img_curr = seq[0]
        
        # Plot Input cue (t=0)
        axes[s_idx, 0].imshow(img_curr.reshape(28,28), cmap='gray')
        axes[s_idx, 0].set_title(titles[s_idx] + "\nInput Cue")
        axes[s_idx, 0].axis('off')
        
        print(f"\nCueing Network with Sequence {s_idx} start state...")
        for t in range(2):
            ctx_curr = get_context(s_idx, t)
            dg_curr_code = dg.orthogonalize(img_curr, ctx_curr)
            
            # Predict Next State
            s_persistent = net.free_phase(dg_curr_code, s_init=s_persistent,
                                          record_manifold=True, manifold_data=manifold_data, step_info=(s_idx, t))
            img_next_pred = rho(s_persistent[net.n_hidden:])
            
            axes[s_idx, t+1].imshow(img_next_pred.reshape(28,28), cmap='Blues')
            axes[s_idx, t+1].set_title(f"Generated t={t+1}")
            axes[s_idx, t+1].axis('off')
            
            # Auto-regressive feedback: In a real system, the generated image 
            # would become the input for the next step.
            img_curr = img_next_pred
            
    plt.tight_layout()
    save_path = '/Users/atanass/Documents/ebm/phase4_2_dg_orthogonalization/dg_disambiguation.png'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    print(f"\nSuccess! Saved visual proof of orthogonalized inference to {save_path}")

    # ---------------------------------------------------------
    # Generate PCA Plot & Save Weights for Web App
    # ---------------------------------------------------------
    print("\n--- Generating Neural Manifold (PCA) ---")
    try:
        from sklearn.decomposition import PCA
        
        hidden_states = np.array([m[3] for m in manifold_data])
        pca = PCA(n_components=3)
        states_3d = pca.fit_transform(hidden_states)
        
        fig_m = plt.figure(figsize=(10, 8))
        ax_m = fig_m.add_subplot(111, projection='3d')
        
        colors = ['blue', 'green', 'orange']
        
        # Scatter & trace logic
        for s_idx in range(3):
            mask = np.array([m[0] == s_idx for m in manifold_data])
            ax_m.scatter(states_3d[mask, 0], states_3d[mask, 1], states_3d[mask, 2], 
                         c=colors[s_idx], s=10, alpha=0.6, label=f"Seq {s_idx}")
            ax_m.plot(states_3d[mask, 0], states_3d[mask, 1], states_3d[mask, 2], 
                      color=colors[s_idx], linewidth=1.0, alpha=0.5)
                      
        ax_m.set_title("CA3 Hidden Layer Neural Manifold with DG Orthogonalization")
        ax_m.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
        ax_m.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
        ax_m.set_zlabel(f"PC3 ({pca.explained_variance_ratio_[2]*100:.1f}%)")
        ax_m.legend()
        
        manifold_save_path = '/Users/atanass/Documents/ebm/phase4_2_dg_orthogonalization/dg_manifold.png'
        plt.tight_layout()
        plt.savefig(manifold_save_path)
        print(f"Saved Manifold to {manifold_save_path}")
    except ImportError:
        print("scikit-learn not found. Skipping PCA plot.")

    print("\n--- Saving Model Weights & Manifold Data for Web App ---")
    np.save('/Users/atanass/Documents/ebm/phase4_2_dg_orthogonalization/manifold_data.npy', 
            np.array(manifold_data, dtype=object), allow_pickle=True)
            
    np.savez('/Users/atanass/Documents/ebm/phase4_2_dg_orthogonalization/dg_eqprop_weights.npz',
             dg_W=dg.W, dg_n_input=dg.n_input, dg_n_dg=dg.n_dg, dg_k=dg.k,
             eq_W=net.W, eq_W_in=net.W_in, eq_b=net.b, 
             eq_n_in=net.n_in, eq_n_hidden=net.n_hidden)
    print("Saved weights and data successfully.")

if __name__ == '__main__':
    main()
