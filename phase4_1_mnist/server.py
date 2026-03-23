from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import os
import sys
from sklearn.decomposition import PCA

# Add the directory to the path so we can import the network class
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from eqprop_mnist_seq import EqPropMNISTSequenceNetwork, rho

app = Flask(__name__)
CORS(app)  # Allow frontend to access API

# Global variables to hold the loaded model and reference data
model = None
pca_reference_manifold_3d = None
trained_pca = None

def load_model():
    global model, pca_reference_manifold_3d, trained_pca
    weights_path = '/Users/atanass/Documents/ebm/phase4_1_mnist/eqprop_weights.npz'
    manifold_path = '/Users/atanass/Documents/ebm/phase4_1_mnist/manifold_data.npy'
    
    if not os.path.exists(weights_path) or not os.path.exists(manifold_path):
        print(f"Error: Required files not found. Ensure eqprop_mnist_seq.py has run successfully.")
        return False
        
    print("Loading pre-trained EqProp weights...")
    data = np.load(weights_path)
    
    # Reconstruct the network architecture
    model = EqPropMNISTSequenceNetwork(int(data['n_visible']), int(data['n_hidden']))
    model.W = data['W']
    model.W_in = data['W_in']
    model.b = data['b']
    
    print("Loading background manifold data for PCA reference...")
    manifold_data = np.load(manifold_path, allow_pickle=True)
    pca_reference_manifold = np.array([m[2] for m in manifold_data])
    
    print("Fitting PCA model...")
    trained_pca = PCA(n_components=3)
    pca_reference_manifold_3d = trained_pca.fit_transform(pca_reference_manifold)
    
    print("Model initialized successfully.")
    return True

@app.route('/api/predict', methods=['POST'])
def predict_sequence():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500
        
    data = request.json
    if 'image' not in data:
        return jsonify({"error": "No image data provided"}), 400
        
    # User drawing should be a flat array of 784 normalized floats [0, 1]
    input_image = np.array(data['image'], dtype=float)
    if input_image.shape != (784,):
        return jsonify({"error": "Image must be a flat array of length 784"}), 400
        
    print("Received custom sequence cue. Generating sequence...")
    
    # Run the generator, tracking both the macro sequence and the micro-step manifold
    try:
        sequence_images, new_manifold_trace = model.generate_sequence(input_image, steps=4, record_manifold=True)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
        
    # Format the data for JSON transmission
    # sequence_images[0] is the input cue, [1:5] are the generated steps.
    generated_sequence = [img.tolist() for img in sequence_images[1:]]
    
    # The new_manifold_trace is a list of tuples: (step_idx, micro_step, hidden_state)
    hidden_states = np.array([m[2] for m in new_manifold_trace])
    
    # Project the 300D hidden states down to 3D using the exact same PCA
    # scaling rules learned from the background manifold
    hidden_states_3d = trained_pca.transform(hidden_states)
    
    # Send both the newly generated hidden states AND the original reference manifold
    # to the frontend so it can plot the new trace *on top* of the existing scatter plot.
    
    return jsonify({
        "sequence": generated_sequence,
        "manifold_trace": hidden_states_3d.tolist(),
        "pca_reference": pca_reference_manifold_3d.tolist()
    })

@app.route('/api/status', methods=['GET'])
def get_status():
    return jsonify({"status": "ready" if model is not None else "uninitialized"})

if __name__ == '__main__':
    if load_model():
        print("Starting EqProp Server on port 5000...")
        app.run(host='0.0.0.0', port=5000, debug=False)
    else:
        print("Failed to start server.")
