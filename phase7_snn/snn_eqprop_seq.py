"""
Phase 7: Spiking EqProp Sequence Learning on MNIST
====================================================
Converts the Phase 4.1 rate‑coded EqProp model into a Leaky Integrate‑and‑Fire
(LIF) SNN using the EqSpike framework (Martin-Salgado et al., 2021).

Translation table:
  rho(s_i)  ->  low-pass filtered spike rate  z_i
  energy settling steps  ->  LIF dynamics over T_settle milliseconds
  Contrastive Hebbian update  ->  STDP-equivalent: dW ~ (z_beta * z_beta^T - z0 * z0^T) / beta
"""

import os, gzip
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------
DATA_DIR        = "/Users/atanass/Documents/ebm/phase4_1_mnist/data/"
OUT_DIR         = "/Users/atanass/Documents/ebm/phase7_snn/"
os.makedirs(OUT_DIR, exist_ok=True)

DT              = 1.0          # ms per simulation tick
TAU_M           = 20.0         # membrane time constant (ms)
V_REST          = 0.0          # resting potential
V_THRESH        = 1.0          # spike threshold
V_RESET         = 0.0          # reset after spike
T_REF           = 2            # refractory ticks (shorter = more spikes allowed)
TAU_Z           = 5.0          # fast rate-filter keeps signal from vanishing
T_FREE          = 80           # ticks per free phase
T_NUDGE         = 80           # ticks per nudged phase
BETA            = 0.5          # nudge strength
ALPHA_W         = 0.5          # recurrent weight LR
ALPHA_WIN       = 0.5          # input weight LR
ALPHA_B         = 0.5          # bias LR
N_HIDDEN        = 200          # hidden neurons
N_OUT           = 784          # raw MNIST pixel space
N_IN_RATE       = 784          # Poisson input neurons
EPOCHS          = 100
POISSON_SCALE   = 0.8          # high spike probability ensures non-trivial rates
CURRENT_GAIN    = 5.0          # scale recurrent current so V reaches threshold easily

# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------
def load_mnist_images(path):
    with gzip.open(path, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    return data.reshape(-1, 784) / 255.0

def load_mnist_labels(path):
    with gzip.open(path, 'rb') as f:
        return np.frombuffer(f.read(), np.uint8, offset=8)

# ---------------------------------------------------------------------------
# POISSON ENCODER
# ---------------------------------------------------------------------------
def poisson_encode(image, T, scale=POISSON_SCALE):
    """Convert a [0,1] image to a T x N binary spike matrix."""
    probs = image * scale          # max firing prob per tick
    return (np.random.rand(T, len(image)) < probs).astype(float)

# ---------------------------------------------------------------------------
# LIF NEURON LAYER (vectorised)
# ---------------------------------------------------------------------------
class LIFLayer:
    """
    A vectorised population of LIF neurons.
    Maintains:
      V (N,)       – membrane potential
      z (N,)       – low‑pass filtered (rate estimate)
      ref (N,)     – refractory countdown
    """
    def __init__(self, N):
        self.N   = N
        self.V   = np.zeros(N)
        self.z   = np.zeros(N)           # smoothed rate variable
        self.ref = np.zeros(N, dtype=int)

    def reset(self):
        self.V   = np.zeros(self.N)
        self.z   = np.zeros(self.N)
        self.ref = np.zeros(self.N, dtype=int)

    def step(self, I_ext):
        """
        One dt tick.
        I_ext : (N,) external current
        Returns spike vector (N,) ∈ {0,1}
        """
        # Refractory mask: neurons in refractory period can't integrate
        active = (self.ref == 0).astype(float)

        # LIF dynamics:  tau_m dV/dt = -V + I
        dV = DT / TAU_M * (-self.V + I_ext)
        self.V += dV * active

        # Spike detection
        spk = (self.V >= V_THRESH).astype(float) * active

        # Reset spiked neurons
        self.V[spk == 1] = V_RESET

        # Set / decrement refractory
        self.ref[spk == 1] = T_REF
        self.ref = np.maximum(0, self.ref - 1)

        # Low‑pass filter: τ dz/dt = -z + spk
        self.z += DT / TAU_Z * (-self.z + spk)

        return spk

# ---------------------------------------------------------------------------
# SNN EqProp Network
# ---------------------------------------------------------------------------
class SNNEqProp:
    """
    A one‑hidden‑layer spiking EqProp network:
      Input (784D Poisson) -> Hidden (N_HIDDEN LIF) <-> Output (N_OUT LIF)
    Recurrent weights W among {hidden + output}.
    Input weights W_in project Poisson spikes into the hidden+output pool.
    """
    def __init__(self, n_in=N_IN_RATE, n_hidden=N_HIDDEN, n_out=N_OUT):
        self.n_in     = n_in
        self.n_hidden = n_hidden
        self.n_out    = n_out
        self.n_total  = n_hidden + n_out

        # Scale init so neurons are near threshold given typical Poisson input
        # W_in has n_in=784 inputs; a neuron needs ~1/n_in current per spike
        self.W    = np.random.normal(0, 0.02, (self.n_total, self.n_total))
        self.W    = (self.W + self.W.T) / 2     # symmetric init
        np.fill_diagonal(self.W, 0)
        self.W_in = np.random.normal(0, 1.0 / np.sqrt(n_in), (self.n_total, n_in))
        self.b    = np.zeros(self.n_total)

        self.layer = LIFLayer(self.n_total)

    # ------------------------------------------------------------------
    # One simulation phase
    # ------------------------------------------------------------------
    def _run_phase(self, spk_input_T, T, nudge_target=None):
        """
        Run the network for T ticks.
        spk_input_T : (T, n_in) binary spike matrix  — pre-computed for whole window
        nudge_target: (n_out,) rate target for nudged phase, or None for free
        Returns mean rate vector z_mean (n_total,)
        """
        self.layer.reset()
        y_idx = slice(self.n_hidden, self.n_total)
        z_accum = np.zeros(self.n_total)

        # Pre-compute input contributions across the whole window to avoid re-matmul
        # For W_in: shape (n_total, n_in) x (T, n_in).T -> (n_total, T)
        W_in_contrib = self.W_in.dot(spk_input_T.T)  # (n_total, T)

        for t in range(T):
            # Recurrent + precomputed input current, scaled up to ensure spikes
            I = CURRENT_GAIN * (self.W.dot(self.layer.z) + W_in_contrib[:, t]) + self.b

            # Nudge: inject proportional current into output neurons
            if nudge_target is not None:
                I[y_idx] += BETA * (nudge_target - self.layer.z[y_idx])

            self.layer.step(I)
            z_accum += self.layer.z

        return z_accum / T   # time-average spike rate

    # ------------------------------------------------------------------
    # Training step (EqSpike contrastive update)
    # ------------------------------------------------------------------
    def train_step(self, img_current, img_next_target):
        """
        img_current : (784,) float image used as Poisson cue for current step
        img_next_target : (784,) float image = target for next time step
        Returns: prediction MSE loss
        """
        spk_free  = poisson_encode(img_current, T_FREE)

        # Free phase – settle with current input
        z0 = self._run_phase(spk_free, T_FREE, nudge_target=None)

        # Nudged phase – gently pull output toward target
        spk_nudge = poisson_encode(img_current, T_NUDGE)
        zb = self._run_phase(spk_nudge, T_NUDGE, nudge_target=img_next_target)

        # EqSpike / Contrastive Hebbian update
        dW   = (np.outer(zb, zb) - np.outer(z0, z0)) / BETA
        dWin = (np.outer(zb, spk_nudge.mean(0)) - np.outer(z0, spk_free.mean(0))) / BETA
        db   = (zb - z0) / BETA

        self.W   += ALPHA_W   * dW
        self.W    = (self.W + self.W.T) / 2    # maintain symmetry
        np.fill_diagonal(self.W, 0)
        self.W_in += ALPHA_WIN * dWin
        self.b    += ALPHA_B   * db

        # Prediction = output firing rates in free phase
        pred = z0[self.n_hidden:]
        loss = 0.5 * np.mean((pred - img_next_target) ** 2)
        return loss, z0

    # ------------------------------------------------------------------
    # Inference (free‑running generation)
    # ------------------------------------------------------------------
    def generate(self, img_cue, n_steps=3, record_raster=True):
        """
        Starting from img_cue, auto‑regressively generate n_steps images.
        Returns:
          images (list of (784,))
          raster (list of (T, n_total) spike matrices)
        """
        self.layer.reset()
        images  = [img_cue]
        rasters = []
        img     = img_cue

        for _ in range(n_steps):
            spk_in = poisson_encode(img, T_FREE)
            raster_t = []

            y_idx = slice(self.n_hidden, self.n_total)
            self.layer.reset()
            for t in range(T_FREE):
                I = self.W.dot(self.layer.z) + self.W_in.dot(spk_in[t]) + self.b
                spk = self.layer.step(I)
                if record_raster:
                    raster_t.append(spk.copy())

            pred_img = np.clip(self.layer.z[y_idx] / POISSON_SCALE, 0, 1)
            images.append(pred_img)
            rasters.append(np.array(raster_t))
            img = pred_img

        return images, rasters


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    print("Loading MNIST …")
    X = load_mnist_images(os.path.join(DATA_DIR, "train-images-idx3-ubyte.gz"))
    Y = load_mnist_labels(os.path.join(DATA_DIR, "train-labels-idx1-ubyte.gz"))

    # Sequence 1 → 2 → 3 → 4 (same as Phase 4.1)
    seq_digits = [1, 2, 3, 4]
    digit_imgs = {}
    for d in seq_digits:
        digit_imgs[d] = X[np.where(Y == d)[0][0]]
    sequence = [digit_imgs[d] for d in seq_digits]

    print(f"Initialising SNN (hidden={N_HIDDEN}, out={N_OUT}) …")
    net = SNNEqProp(n_in=N_IN_RATE, n_hidden=N_HIDDEN, n_out=N_OUT)

    # Diagnostic: verify neurons are spiking before training starts
    test_spk = poisson_encode(sequence[0], T_FREE)
    test_z = net._run_phase(test_spk, T_FREE)
    print(f"Pre-training check: mean spike rate = {test_z.mean():.4f} (should be > 0.01)")
    if test_z.mean() < 0.005:
        print("WARNING: spike rates too low — increase POISSON_SCALE or CURRENT_GAIN")

    print(f"Training for {EPOCHS} epochs …")
    loss_curve = []
    for epoch in range(EPOCHS):
        epoch_loss = 0
        transitions = [(sequence[i], sequence[i+1]) for i in range(len(sequence)-1)]
        np.random.shuffle(transitions)
        for img_c, img_n in transitions:
            l, _ = net.train_step(img_c, img_n)
            epoch_loss += l
        avg = epoch_loss / len(transitions)
        loss_curve.append(avg)
        if (epoch+1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{EPOCHS} | Loss: {avg:.5f}")

    # ------------------------------------------------------------------
    # Inference / Recall
    # ------------------------------------------------------------------
    print("\nGenerating sequence from cue digit '1' …")
    gen_imgs, rasters = net.generate(sequence[0], n_steps=3, record_raster=True)

    # ---- Plot 1: Sequence comparison
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for i, (img, digit) in enumerate(zip(sequence, seq_digits)):
        axes[0, i].imshow(img.reshape(28, 28), cmap='gray')
        axes[0, i].set_title(f"Target: {digit}")
        axes[0, i].axis('off')
    axes[1, 0].imshow(sequence[0].reshape(28, 28), cmap='gray')
    axes[1, 0].set_title("Input Cue: 1")
    axes[1, 0].axis('off')
    for i, img in enumerate(gen_imgs[1:]):
        axes[1, i+1].imshow(img.reshape(28, 28), cmap='Blues')
        axes[1, i+1].set_title(f"SNN Gen t={i+1}")
        axes[1, i+1].axis('off')
    plt.suptitle("Phase 7 SNN EqProp: Rate Decoded Sequence", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "snn_sequence.png"), dpi=120)
    print(f"Saved sequence plot → {OUT_DIR}snn_sequence.png")

    # ---- Plot 2: Raster (hidden neurons only, first step)
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for step_i, raster in enumerate(rasters):
        ax = axes2[step_i]
        spk_times, nids = np.where(raster[:, :N_HIDDEN] > 0)
        ax.scatter(spk_times, nids, s=0.5, c='royalblue', alpha=0.6)
        ax.set_xlim(0, T_FREE)
        ax.set_ylim(0, N_HIDDEN)
        ax.set_xlabel("Time (ms)")
        ax.set_title(f"Step {step_i+1} → digit {seq_digits[step_i+1]}")
        if step_i == 0:
            ax.set_ylabel("Hidden Neuron ID")
    plt.suptitle("Phase 7: Hidden Layer Raster (Sharp-Wave Ripple analog)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "snn_raster.png"), dpi=120)
    print(f"Saved raster plot  → {OUT_DIR}snn_raster.png")

    # ---- Plot 3: Loss curve
    fig3, ax3 = plt.subplots(figsize=(7, 4))
    ax3.plot(loss_curve, color='crimson')
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("MSE Loss")
    ax3.set_title("SNN EqProp Training Loss")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "snn_loss.png"), dpi=120)
    print(f"Saved loss curve   → {OUT_DIR}snn_loss.png")
    print("\nDone.")

if __name__ == "__main__":
    main()
