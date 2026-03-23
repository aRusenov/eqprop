from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import os
import sys
from sklearn.decomposition import PCA

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dg_eqprop_seq import DentateGyrus, EqPropCA3, get_context, rho

app = Flask(__name__)
CORS(app)

dg_model = None
eq_model = None
pca_reference_manifold_3d = None
trained_pca = None

def load_models():
    global dg_model, eq_model, pca_reference_manifold_3d, trained_pca
    weights_path = '/Users/atanass/Documents/ebm/phase4_2_dg_orthogonalization/dg_eqprop_weights.npz'
    manifold_path = '/Users/atanass/Documents/ebm/phase4_2_dg_orthogonalization/manifold_data.npy'
    
    if not os.path.exists(weights_path) or not os.path.exists(manifold_path):
        print(f"Error: {weights_path} or {manifold_path} not found.")
        return False
        
    print("Loading pre-trained DG + EqProp weights...")
    data = np.load(weights_path)
    
    # Reconstruct DG
    # dg_W=dg.W, dg_n_input=dg.n_input, dg_n_dg=dg.n_dg, dg_k=dg.k
    dg_model = DentateGyrus(n_img=784, n_context=6, n_dg=int(data['dg_n_dg']), sparsity=float(data['dg_k'])/float(data['dg_n_dg']))
    dg_model.W = data['dg_W']
    
    # Reconstruct EqPropCA3
    # eq_W=net.W, eq_W_in=net.W_in, eq_b=net.b, eq_n_in=net.n_in, eq_n_hidden=net.n_hidden
    n_in = int(data['eq_n_in'])
    n_hidden = int(data['eq_n_hidden'])
    eq_model = EqPropCA3(n_in=n_in, n_out=784, n_hidden=n_hidden)
    eq_model.W = data['eq_W']
    eq_model.W_in = data['eq_W_in']
    eq_model.b = data['eq_b']
    
    print("Loading background manifold data for PCA reference...")
    manifold_data = np.load(manifold_path, allow_pickle=True)
    # manifold_data contains tuples: (seq_idx, macro_step, micro_step, hidden_state)
    hidden_states = np.array([m[3] for m in manifold_data])
    seq_labels = np.array([m[0] for m in manifold_data])
    
    print("Fitting PCA model...")
    trained_pca = PCA(n_components=3)
    coords_3d = trained_pca.fit_transform(hidden_states)
    
    # Pack PCA reference with seq_idx colors for the frontend
    pca_reference_manifold_3d = []
    for i in range(len(coords_3d)):
        pca_reference_manifold_3d.append({
            "x": float(coords_3d[i][0]),
            "y": float(coords_3d[i][1]),
            "z": float(coords_3d[i][2]),
            "seq_idx": int(seq_labels[i])
        })
    
    print("Models and PCA initialized successfully.")
    return True

@app.route('/api/predict', methods=['POST'])
def predict_sequence():
    if eq_model is None or dg_model is None:
        return jsonify({"error": "Model not loaded"}), 500
        
    data = request.json
    if 'image' not in data or 'seq_idx' not in data:
        return jsonify({"error": "Missing image or seq_idx"}), 400
        
    input_image = np.array(data['image'], dtype=float)
    seq_idx = int(data['seq_idx'])
    
    print(f"DEBUG: Predicted sequence requested for seq_idx={seq_idx}", flush=True)
    
    if input_image.shape != (784,):
        return jsonify({"error": "Image must be flat array of 784"}), 400
        
    # Run the generator, tracking both macro sequence and micro-step manifold
    try:
        sequence_images = [input_image]
        new_manifold_trace = []
        s_persistent = None
        img_curr = input_image
        
        # Predict 2 steps into the future (total sequence length of 3)
        for t in range(2):
            ctx_curr = get_context(seq_idx, t)
            print(f"  Step t={t} | Context: {ctx_curr}", flush=True)
            dg_curr_code = dg_model.orthogonalize(img_curr, ctx_curr)
            
            # Predict Next State with manifold tracking
            step_manifold = []
            s_persistent = eq_model.free_phase(dg_curr_code, s_init=None, 
                                               record_manifold=True, manifold_data=step_manifold, step_info=(seq_idx, t))
            new_manifold_trace.extend(step_manifold)
            
            img_next_pred = rho(s_persistent[eq_model.n_hidden:])
            print(f"    -> Generated Image Mean: {np.mean(img_next_pred):.4f}", flush=True)
            sequence_images.append(img_next_pred)
            img_curr = img_next_pred
            
    except Exception as e:
        print(f"  ERROR: {str(e)}", flush=True)
        return jsonify({"error": str(e)}), 500
        
    generated_sequence = [img.tolist() for img in sequence_images[1:]]
    
    # Project new manifold trace into 3D via PCA
    hidden_states = np.array([m[3] for m in new_manifold_trace])
    hidden_states_3d = trained_pca.transform(hidden_states)
    
    return jsonify({
        "sequence": generated_sequence,
        "manifold_trace": hidden_states_3d.tolist(),
        "pca_reference": pca_reference_manifold_3d
    })

@app.route('/api/status', methods=['GET'])
def get_status():
    return jsonify({"status": "ready" if eq_model is not None else "uninitialized"})

if __name__ == '__main__':
    if load_models():
        print("Starting DG EqProp Server on port 5001...")
        app.run(host='0.0.0.0', port=5001, debug=False)
    else:
        print("Failed to start server.")
