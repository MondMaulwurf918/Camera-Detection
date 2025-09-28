// Global variables
let isRunning = false;
let startTime = null;
let uptimeInterval = null;
let detectionStats = {
    total: 0,
    confidenceSum: 0,
    uniqueClasses: new Set()
};

// DOM elements
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const confidenceSlider = document.getElementById('confidenceSlider');
const confidenceValue = document.getElementById('confidenceValue');
const statusIndicator = document.getElementById('statusIndicator');
const statusText = document.getElementById('statusText');
const detectionCount = document.getElementById('countValue');
const detectionsList = document.getElementById('detectionsList');
const videoFeed = document.getElementById('videoFeed');
const videoOverlay = document.getElementById('videoOverlay');
const footerConfidence = document.getElementById('footerConfidence');

// New UI elements
const modelSelect = document.getElementById('modelSelect');
const modelSize = document.getElementById('modelSize');
const refreshModels = document.getElementById('refreshModels');
const clearDetections = document.getElementById('clearDetections');
const systemInfo = document.getElementById('systemInfo');
const currentModel = document.getElementById('currentModel');
const deviceInfo = document.getElementById('deviceInfo');
const fpsValue = document.getElementById('fpsValue');
const performanceOverlay = document.getElementById('performanceOverlay');
const liveFPS = document.getElementById('liveFPS');
const liveObjects = document.getElementById('liveObjects');
const presetBtns = document.querySelectorAll('.preset-btn');
const fullscreenBtn = document.getElementById('fullscreenBtn');
const screenshotBtn = document.getElementById('screenshotBtn');

// Statistics elements
const totalDetections = document.getElementById('totalDetections');
const avgConfidence = document.getElementById('avgConfidence');
const uniqueClasses = document.getElementById('uniqueClasses');
const uptime = document.getElementById('uptime');

// Initialize Socket.IO
const socket = io();

// Event listeners
document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
});

startBtn.addEventListener('click', startDetection);
stopBtn.addEventListener('click', stopDetection);
confidenceSlider.addEventListener('input', updateConfidence);

// New event listeners
refreshModels.addEventListener('click', loadModels);
clearDetections.addEventListener('click', clearDetectionHistory);
modelSelect.addEventListener('change', handleModelChange);
fullscreenBtn.addEventListener('click', toggleFullscreen);
screenshotBtn.addEventListener('click', takeScreenshot);

// Confidence preset buttons
presetBtns.forEach(btn => {
    btn.addEventListener('click', (e) => {
        const value = parseInt(e.target.dataset.value);
        confidenceSlider.value = value;
        updateConfidence();
        updatePresetButtons(value);
    });
});

// Socket.IO event handlers
socket.on('connect', function() {
    console.log('Connected to server');
    updateStatus('Connected to server', 'info');
});

socket.on('disconnect', function() {
    console.log('Disconnected from server');
    updateStatus('Disconnected from server', 'error');
});

socket.on('status', function(data) {
    console.log('Status:', data.message);
});

// Initialize the application
function initializeApp() {
    updateConfidenceDisplay();
    updateStats();
    loadModels();
    loadSystemInfo();
    updatePresetButtons(75); // Default confidence
    
    // Start polling for detections when running
    setInterval(pollDetections, 500);
    
    // Update performance overlay
    setInterval(updatePerformanceOverlay, 1000);
}

// Load available models
async function loadModels() {
    try {
        showLoading(refreshModels, '⏳');
        
        const response = await fetch('/get_models');
        const data = await response.json();
        
        modelSelect.innerHTML = '';
        
        if (data.models && data.models.length > 0) {
            data.models.forEach(([filename, size]) => {
                const option = document.createElement('option');
                option.value = filename;
                option.textContent = `${filename.replace('.pt', '')} (${size})`;
                modelSelect.appendChild(option);
            });
            
            // Set current model info
            const selectedModel = modelSelect.value;
            const selectedSize = data.models.find(([name]) => name === selectedModel)?.[1] || 'Unknown';
            modelSize.textContent = `Size: ${selectedSize}`;
            currentModel.textContent = selectedModel.replace('.pt', '');
        } else {
            const option = document.createElement('option');
            option.value = '';
            option.textContent = 'No models found';
            modelSelect.appendChild(option);
            modelSize.textContent = 'No models available';
        }
    } catch (error) {
        console.error('Error loading models:', error);
        modelSelect.innerHTML = '<option value="">Error loading models</option>';
        modelSize.textContent = 'Error loading models';
    } finally {
        hideLoading(refreshModels, '🔄');
    }
}

// Load system information
async function loadSystemInfo() {
    try {
        const response = await fetch('/get_system_info');
        const data = await response.json();
        
        if (data.error) {
            systemInfo.innerHTML = `<div class="system-error">Error: ${data.error}</div>`;
            return;
        }
        
        systemInfo.innerHTML = `
            <div class="system-item">
                <span class="system-label">GPU:</span>
                <span class="system-value">${data.gpu}</span>
            </div>
            <div class="system-item">
                <span class="system-label">CPU Usage:</span>
                <span class="system-value">${data.cpu_usage}%</span>
            </div>
            <div class="system-item">
                <span class="system-label">Memory Usage:</span>
                <span class="system-value">${data.memory_usage}%</span>
            </div>
            <div class="system-item">
                <span class="system-label">Available Memory:</span>
                <span class="system-value">${data.available_memory}</span>
            </div>
        `;
        
        // Update device info
        deviceInfo.textContent = data.gpu.includes('CUDA') ? 'GPU' : 'CPU';
        
    } catch (error) {
        console.error('Error loading system info:', error);
        systemInfo.innerHTML = '<div class="system-error">Failed to load system information</div>';
    }
}

// Handle model change
async function handleModelChange() {
    const selectedModel = modelSelect.value;
    if (!selectedModel) return;
    
    try {
        showLoading(modelSelect, 'Switching...');
        
        const response = await fetch('/switch_model', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ model_name: selectedModel })
        });
        
        const data = await response.json();
        
        if (data.status === 'success') {
            // Update UI
            const models = Array.from(modelSelect.options).map(opt => [opt.value, opt.textContent]);
            const selectedData = models.find(([name]) => name === selectedModel);
            if (selectedData) {
                const size = selectedData[1].match(/\(([^)]+)\)/)?.[1] || 'Unknown';
                modelSize.textContent = `Size: ${size}`;
                currentModel.textContent = selectedModel.replace('.pt', '');
            }
            
            showNotification(data.message, 'success');
        } else {
            showNotification(data.message, 'error');
        }
    } catch (error) {
        console.error('Error switching model:', error);
        showNotification('Failed to switch model', 'error');
    } finally {
        hideLoading(modelSelect, selectedModel);
    }
}

// Update confidence preset buttons
function updatePresetButtons(currentValue) {
    presetBtns.forEach(btn => {
        const btnValue = parseInt(btn.dataset.value);
        if (btnValue === currentValue) {
            btn.classList.add('active');
        } else {
            btn.classList.remove('active');
        }
    });
}

// Clear detection history
function clearDetectionHistory() {
    clearDetections();
    showNotification('Detection history cleared', 'info');
}

// Toggle fullscreen
function toggleFullscreen() {
    const videoContainer = document.querySelector('.video-container');
    
    if (!document.fullscreenElement) {
        videoContainer.requestFullscreen().catch(err => {
            showNotification('Fullscreen not supported', 'error');
        });
        fullscreenBtn.textContent = '⛶';
    } else {
        document.exitFullscreen();
        fullscreenBtn.textContent = '⛶';
    }
}

// Take screenshot
function takeScreenshot() {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    
    canvas.width = videoFeed.naturalWidth || videoFeed.width;
    canvas.height = videoFeed.naturalHeight || videoFeed.height;
    
    ctx.drawImage(videoFeed, 0, 0, canvas.width, canvas.height);
    
    // Download screenshot
    const link = document.createElement('a');
    link.download = `detection_screenshot_${new Date().toISOString().slice(0, 19).replace(/:/g, '-')}.png`;
    link.href = canvas.toDataURL();
    link.click();
    
    showNotification('Screenshot saved!', 'success');
}

// Update performance overlay
function updatePerformanceOverlay() {
    if (isRunning) {
        performanceOverlay.classList.remove('hidden');
        
        // Calculate FPS (simplified)
        const currentTime = Date.now();
        if (window.lastFrameTime) {
            const fps = Math.round(1000 / (currentTime - window.lastFrameTime));
            liveFPS.textContent = Math.min(fps, 30); // Cap at 30 FPS
        }
        window.lastFrameTime = currentTime;
        
        // Update object count
        liveObjects.textContent = detectionStats.total > 0 ? 
            Math.min(current_detections?.length || 0, 50) : 0;
    } else {
        performanceOverlay.classList.add('hidden');
    }
}

// Start detection
async function startDetection() {
    try {
        showLoading(startBtn, 'Starting...');
        
        const response = await fetch('/start_detection', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });
        
        const data = await response.json();
        
        if (data.status === 'success') {
            isRunning = true;
            startTime = new Date();
            
            // Update UI
            startBtn.disabled = true;
            stopBtn.disabled = false;
            updateStatus('Detection Running', 'running');
            
            // Start video feed
            videoFeed.src = '/video_feed?' + new Date().getTime();
            videoFeed.classList.add('active');
            videoOverlay.classList.add('hidden');
            
            // Start uptime counter
            startUptimeCounter();
            
            showNotification('Detection started successfully!', 'success');
        } else {
            showNotification(data.message, 'error');
        }
    } catch (error) {
        console.error('Error starting detection:', error);
        showNotification('Failed to start detection', 'error');
    } finally {
        hideLoading(startBtn, '▶️ Start Detection');
    }
}

// Stop detection
async function stopDetection() {
    try {
        showLoading(stopBtn, 'Stopping...');
        
        const response = await fetch('/stop_detection', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });
        
        const data = await response.json();
        
        if (data.status === 'success') {
            isRunning = false;
            
            // Update UI
            startBtn.disabled = false;
            stopBtn.disabled = true;
            updateStatus('Detection Stopped', 'stopped');
            
            // Stop video feed
            videoFeed.src = '';
            videoFeed.classList.remove('active');
            videoOverlay.classList.remove('hidden');
            
            // Stop uptime counter
            stopUptimeCounter();
            
            // Clear detections
            clearDetections();
            
            showNotification('Detection stopped', 'info');
        } else {
            showNotification(data.message, 'error');
        }
    } catch (error) {
        console.error('Error stopping detection:', error);
        showNotification('Failed to stop detection', 'error');
    } finally {
        hideLoading(stopBtn, '⏹️ Stop Detection');
    }
}

// Update confidence threshold
async function updateConfidence() {
    const confidence = parseFloat(confidenceSlider.value) / 100;
    
    try {
        const response = await fetch('/set_confidence', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ confidence: confidence })
        });
        
        const data = await response.json();
        
        if (data.status === 'success') {
            updateConfidenceDisplay();
            showNotification(`Confidence threshold set to ${(confidence * 100).toFixed(0)}%`, 'info');
        }
    } catch (error) {
        console.error('Error updating confidence:', error);
    }
}

// Update confidence display
function updateConfidenceDisplay() {
    const confidence = parseFloat(confidenceSlider.value) / 100;
    confidenceValue.textContent = confidence.toFixed(2);
    footerConfidence.textContent = `${Math.round(confidence * 100)}%`;
    updatePresetButtons(parseInt(confidenceSlider.value));
}

// Poll for current detections
async function pollDetections() {
    if (!isRunning) return;
    
    try {
        const response = await fetch('/get_detections');
        const data = await response.json();
        
        if (data.detections) {
            updateDetections(data.detections);
            updateDetectionStats(data.detections);
        }
    } catch (error) {
        console.error('Error polling detections:', error);
    }
}

// Update detections display
function updateDetections(detections) {
    detectionCount.textContent = detections.length;
    
    if (detections.length === 0) {
        detectionsList.innerHTML = '<p class="no-detections">No detections</p>';
        return;
    }
    
    const detectionsHTML = detections.map(detection => `
        <div class="detection-item">
            <span class="detection-class">${detection.class}</span>
            <span class="detection-confidence">${(detection.confidence * 100).toFixed(1)}%</span>
        </div>
    `).join('');
    
    detectionsList.innerHTML = detectionsHTML;
}

// Update detection statistics
function updateDetectionStats(detections) {
    // Update total detections
    detectionStats.total += detections.length;
    
    // Update confidence sum and unique classes
    detections.forEach(detection => {
        detectionStats.confidenceSum += detection.confidence;
        detectionStats.uniqueClasses.add(detection.class);
    });
    
    updateStats();
}

// Update statistics display
function updateStats() {
    totalDetections.textContent = detectionStats.total;
    
    const avgConf = detectionStats.total > 0 
        ? (detectionStats.confidenceSum / detectionStats.total) 
        : 0;
    avgConfidence.textContent = avgConf.toFixed(2);
    
    uniqueClasses.textContent = detectionStats.uniqueClasses.size;
}

// Clear detections and stats
function clearDetections() {
    detectionsList.innerHTML = '<p class="no-detections">No detections yet</p>';
    detectionCount.textContent = '0';
    
    // Reset stats
    detectionStats = {
        total: 0,
        confidenceSum: 0,
        uniqueClasses: new Set()
    };
    updateStats();
}

// Update status indicator
function updateStatus(message, type) {
    statusText.textContent = message;
    statusIndicator.className = `status-indicator ${type}`;
}

// Start uptime counter
function startUptimeCounter() {
    uptimeInterval = setInterval(() => {
        if (startTime) {
            const now = new Date();
            const diff = now - startTime;
            const minutes = Math.floor(diff / 60000);
            const seconds = Math.floor((diff % 60000) / 1000);
            uptime.textContent = `${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
        }
    }, 1000);
}

// Stop uptime counter
function stopUptimeCounter() {
    if (uptimeInterval) {
        clearInterval(uptimeInterval);
        uptimeInterval = null;
    }
    uptime.textContent = '00:00';
}

// Show loading state
function showLoading(button, text) {
    button.disabled = true;
    button.innerHTML = `<span class="loading-spinner"></span> ${text}`;
}

// Hide loading state
function hideLoading(button, originalText) {
    button.disabled = false;
    button.innerHTML = originalText;
}

// Show notification
function showNotification(message, type) {
    // Create notification element
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.innerHTML = `
        <span>${message}</span>
        <button onclick="this.parentElement.remove()">&times;</button>
    `;
    
    // Add to page
    document.body.appendChild(notification);
    
    // Auto-remove after 5 seconds
    setTimeout(() => {
        if (notification.parentElement) {
            notification.remove();
        }
    }, 5000);
}

// Add notification styles dynamically
const notificationStyles = `
    .notification {
        position: fixed;
        top: 20px;
        right: 20px;
        padding: 15px 20px;
        border-radius: 8px;
        color: white;
        font-weight: 500;
        z-index: 1000;
        display: flex;
        align-items: center;
        gap: 15px;
        min-width: 300px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
        animation: slideIn 0.3s ease-out;
    }
    
    .notification-success {
        background: var(--success);
    }
    
    .notification-error {
        background: var(--danger-color);
    }
    
    .notification-info {
        background: var(--primary-color);
    }
    
    .notification button {
        background: none;
        border: none;
        color: white;
        font-size: 1.2rem;
        cursor: pointer;
        padding: 0;
        width: 20px;
        height: 20px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    
    @keyframes slideIn {
        from {
            transform: translateX(100%);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
    
    .loading-spinner {
        display: inline-block;
        width: 12px;
        height: 12px;
        border: 2px solid rgba(255, 255, 255, 0.3);
        border-radius: 50%;
        border-top-color: white;
        animation: spin 1s ease-in-out infinite;
    }
    
    @keyframes spin {
        to { transform: rotate(360deg); }
    }
`;

// Inject notification styles
const styleSheet = document.createElement('style');
styleSheet.textContent = notificationStyles;
document.head.appendChild(styleSheet);
