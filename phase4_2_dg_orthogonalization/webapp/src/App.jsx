import React, { useRef, useState, useEffect } from 'react';
import { ReactSketchCanvas } from 'react-sketch-canvas';
import axios from 'axios';
import Plot from 'react-plotly.js';
import './App.css';

const SERVER_URL = 'http://localhost:5001/api';

function App() {
  const canvasRef = useRef(null);
  const [serverStatus, setServerStatus] = useState('offline');
  const [isProcessing, setIsProcessing] = useState(false);
  const [sequence, setSequence] = useState([]);
  const [manifoldTrace, setManifoldTrace] = useState([]);
  const [pcaReference, setPcaReference] = useState([]);
  const [seqMode, setSeqMode] = useState(0);
  
  // Check API status on mount
  useEffect(() => {
    checkServer();
    const interval = setInterval(checkServer, 5000);
    return () => clearInterval(interval);
  }, []);

  const checkServer = async () => {
    try {
      const res = await axios.get(`${SERVER_URL}/status`);
      setServerStatus(res.data.status === 'ready' ? 'online' : 'offline');
    } catch (err) {
      setServerStatus('offline');
    }
  };

  // Process the canvas drawing into a 28x28 normalized MNIST array
  const handleInfer = async () => {
    if (!canvasRef.current) return;
    
    setIsProcessing(true);
    try {
      // Get paths from the canvas
      const paths = await canvasRef.current.exportPaths();
      
      // Render the paths to an invisible canvas to extract raw pixel data
      const canvas = document.createElement('canvas');
      canvas.width = 28;
      canvas.height = 28;
      const ctx = canvas.getContext('2d');
      
      // Fill black background (MNIST format)
      ctx.fillStyle = 'black';
      ctx.fillRect(0, 0, 28, 28);
      
      // Draw white strokes
      ctx.strokeStyle = 'white';
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.lineWidth = 2.5;
      
      paths.forEach(path => {
        if (path.paths.length === 0) return;
        ctx.beginPath();
        ctx.moveTo(path.paths[0].x, path.paths[0].y);
        path.paths.forEach(point => ctx.lineTo(point.x, point.y));
        ctx.stroke();
      });
      
      // Extract imageData and convert to normalized flat array
      const imgData = ctx.getImageData(0, 0, 28, 28).data;
      const flatArray = [];
      for (let i = 0; i < imgData.length; i += 4) {
        flatArray.push(imgData[i] / 255.0); // take Red channel, normalize
      }
      
      // Send to Flask API
      const res = await axios.post(`${SERVER_URL}/predict`, { 
          image: flatArray,
          seq_idx: seqMode
      });
      
      setSequence(res.data.sequence);
      setManifoldTrace(res.data.manifold_trace);
      setPcaReference(res.data.pca_reference);
      
    } catch (err) {
      console.error("Inference Error:", err);
      alert("Failed to connect to EqProp Model Server.");
    } finally {
      setIsProcessing(false);
    }
  };

  const clearCanvas = () => {
    canvasRef.current?.clearCanvas();
    setSequence([]);
    setManifoldTrace([]);
  };

  // Convert raw 784 arrays into base64 images for display
  const renderDigit = (flatArray) => {
    const canvas = document.createElement('canvas');
    canvas.width = 28;
    canvas.height = 28;
    const ctx = canvas.getContext('2d');
    const imgData = ctx.createImageData(28, 28);
    
    for (let i = 0; i < flatArray.length; i++) {
        const val = flatArray[i] * 255;
        const idx = i * 4;
        imgData.data[idx] = 0;     // R
        imgData.data[idx+1] = 100; // G (tinted blue-green for generated)
        imgData.data[idx+2] = val; // B
        imgData.data[idx+3] = 255; // Alpha
    }
    ctx.putImageData(imgData, 0, 0);
    return canvas.toDataURL();
  };

  // Construct Plotly Data
  const getPlotlyData = () => {
    const data = [];
    const colors = ['rgba(0, 0, 255, 0.2)', 'rgba(0, 255, 0, 0.2)', 'rgba(255, 165, 0, 0.2)'];
    const activeColors = ['blue', 'green', 'orange'];
    
    // Background Reference Manifold (Faintly plotted by sequence)
    if (pcaReference.length > 0) {
        for (let i=0; i<3; i++) {
            const seqData = pcaReference.filter(p => p.seq_idx === i);
            data.push({
                x: seqData.map(p => p.x),
                y: seqData.map(p => p.y),
                z: seqData.map(p => p.z),
                mode: 'markers',
                type: 'scatter3d',
                marker: { size: 2, color: colors[i] },
                name: `Learned Seq ${i}`
            });
        }
    }

    // New Generated Trajectory (Bright Line)
    if (manifoldTrace.length > 0) {
        data.push({
            x: manifoldTrace.map(p => p[0]), 
            y: manifoldTrace.map(p => p[1]), 
            z: manifoldTrace.map(p => p[2]),
            mode: 'lines+markers',
            type: 'scatter3d',
            line: { width: 5, color: '#fff' },
            marker: { size: 6, color: activeColors[seqMode] },
            name: `Active Trace (Seq ${seqMode})`
        });
    }

    return data;
  };

  return (
    <div className="main-container">
      {/* LEFT SIDEBAR: Controls and Drawn Input */}
      <div className="sidebar">
        <div>
          <h2>Input Cue</h2>
          <p className="instructions">Select an <strong>Episodic Context</strong> and draw the first digit of the sequence to watch the Dentate Gyrus guide the continuous attractor to the correct path.</p>
        </div>
        
        <div style={{marginBottom: '10px'}}>
            <label style={{fontSize: '14px', marginRight: '10px', color: '#ccc'}}>Select Context:</label>
            <select 
                value={seqMode} 
                onChange={(e) => setSeqMode(parseInt(e.target.value))}
                style={{padding: '5px', borderRadius: '4px', background: '#333', color: '#fff', border: '1px solid #555', width: '100%'}}
            >
                <option value={0}>Seq 0 (1 {'->'} 2 {'->'} 3)</option>
                <option value={1}>Seq 1 (8 {'->'} 2 {'->'} 5)</option>
                <option value={2}>Seq 2 (4 {'->'} 4 {'->'} 7)</option>
            </select>
        </div>

        <div className="canvas-container">
          <ReactSketchCanvas
            ref={canvasRef}
            strokeWidth={14}
            strokeColor="white"
            canvasColor="black"
            width="100%"
            height="280px"
          />
        </div>
        
        <div className="btn-group">
          <button className="btn" onClick={handleInfer} disabled={isProcessing || serverStatus === 'offline'}>
            {isProcessing ? 'Simulating...' : 'Inject Cue'}
          </button>
          <button className="btn btn-clear" onClick={clearCanvas}>Clear</button>
        </div>

        <div className="sequence-container">
          <h3>Generated Sequence</h3>
          <div className="sequence-grid">
            {sequence.map((imgArray, i) => (
              <div key={i} className="digit-card">
                  <img src={renderDigit(imgArray)} alt={`Step ${i+1}`} />
                  <div className="digit-label">t = {i+1}</div>
              </div>
            ))}
          </div>
          {sequence.length === 0 && <p style={{color: '#666', fontSize: '12px'}}>Awaiting input...</p>}
        </div>
      </div>

      {/* CENTER PANEL: 3D Visualization */}
      <div className="center-panel">
        <div className="header">
          <h1>Episodic Replay Manifold</h1>
          <div className={`status-badge ${serverStatus}`}>
            API: {serverStatus.toUpperCase()}
          </div>
        </div>
        
        <div className="plotly-container">
            <Plot
                data={getPlotlyData()}
                layout={{
                    autosize: true,
                    margin: { l: 0, r: 0, b: 0, t: 0 },
                    paper_bgcolor: 'transparent',
                    plot_bgcolor: 'transparent',
                    scene: {
                        xaxis: { showbackground: false, gridcolor: '#333' },
                        yaxis: { showbackground: false, gridcolor: '#333' },
                        zaxis: { showbackground: false, gridcolor: '#333' },
                        camera: { eye: { x: 1.5, y: 1.5, z: 1.2 } }
                    },
                    showlegend: false
                }}
                useResizeHandler={true}
                style={{ width: '100%', height: 'calc(100vh - 61px)' }}
            />
        </div>
        
        {sequence.length > 0 && (
          <div className="overlay-metrics">
            <h3>Dynamics Live Feed</h3>
            <div className="metric-row">
              <span className="metric-label">Trajectory State:</span>
              <span className="metric-val" style={{color: '#4caf50'}}>Settled</span>
            </div>
            <div className="metric-row">
              <span className="metric-label">Macro Steps:</span>
              <span className="metric-val">{sequence.length}</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
