// OCTAVIA Voice AI Dashboard - Core JavaScript
// WebSocket management and base functionality

class VoiceDashboard {
    constructor() {
        this.ws = null;
        this.isMonitoring = false;
        this.reconnectAttempts = 0;
        this.maxReconnectAttempts = 5;
        this.wsUrl = `ws://${window.location.hostname}:4007`;
        
        // Initialize dashboard
        this.init();
    }

    init() {
        console.log('Initializing Voice Dashboard...');
        this.connectWebSocket();
        this.initializeComponents();
        this.setupEventHandlers();
        this.startPeriodicUpdates();
    }

    // WebSocket Management
    connectWebSocket() {
        try {
            this.ws = new WebSocket(this.wsUrl);
            
            this.ws.onopen = () => {
                console.log('WebSocket connected');
                this.reconnectAttempts = 0;
                this.updateConnectionStatus(true);
                this.addLog('WebSocket connected successfully', 'success');
            };
            
            this.ws.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    this.handleMessage(data);
                } catch (e) {
                    console.error('Error parsing WebSocket message:', e);
                }
            };
            
            this.ws.onclose = () => {
                console.log('WebSocket disconnected');
                this.updateConnectionStatus(false);
                this.addLog('WebSocket disconnected', 'warning');
                this.attemptReconnect();
            };
            
            this.ws.onerror = (error) => {
                console.error('WebSocket error:', error);
                this.addLog('WebSocket connection error', 'error');
            };
            
        } catch (e) {
            console.error('Failed to create WebSocket:', e);
            this.addLog('Failed to create WebSocket connection', 'error');
        }
    }

    attemptReconnect() {
        if (this.reconnectAttempts < this.maxReconnectAttempts) {
            this.reconnectAttempts++;
            this.addLog(`Reconnection attempt ${this.reconnectAttempts}/${this.maxReconnectAttempts}`, 'info');
            setTimeout(() => this.connectWebSocket(), 3000);
        } else {
            this.addLog('Max reconnection attempts reached', 'error');
        }
    }

    // Message Handling
    handleMessage(data) {
        switch (data.type) {
            case 'initial_status':
                this.handleInitialStatus(data);
                break;
            case 'audio_visualization':
                this.handleAudioVisualization(data.data);
                break;
            case 'pipeline_status':
                this.handlePipelineStatus(data.data);
                break;
            case 'system_health':
                this.handleSystemHealth(data.data);
                break;
            case 'monitoring_started':
                this.handleMonitoringStarted();
                break;
            case 'monitoring_stopped':
                this.handleMonitoringStopped();
                break;
            case 'test_result':
                this.handleTestResult(data);
                break;
            case 'emergency_stop_complete':
                this.handleEmergencyStop();
                break;
            case 'audio_state_change':
                this.handleAudioStateChange(data);
                break;
            default:
                console.log('Unknown message type:', data.type);
        }
    }

    // Status Updates
    handleInitialStatus(data) {
        this.addLog('Received initial status from server', 'info');
        
        if (data.pipeline_status) {
            this.handlePipelineStatus(data.pipeline_status);
        }
        
        if (data.audio_status) {
            this.updateElement('audio-device', data.audio_status.device_name || 'Unknown');
        }
        
        if (data.system_health) {
            this.handleSystemHealth(data.system_health);
        }
    }

    handlePipelineStatus(data) {
        this.updateElement('pipeline-state', data.state || 'Unknown');
        
        if (data.success_rate !== undefined) {
            this.updateElement('success-rate', Math.round(data.success_rate * 100) + '%');
        }
        
        if (data.total_interactions !== undefined) {
            this.updateElement('total-interactions', data.total_interactions);
        }
        
        if (data.average_time !== undefined) {
            this.updateElement('avg-response-time', Math.round(data.average_time * 1000) + 'ms');
        }
        
        this.updatePipelineStates(data.state);
    }

    handleSystemHealth(data) {
        if (data.uptime !== undefined) {
            const uptimeText = data.uptime < 3600 ? 
                Math.round(data.uptime) + 's' : 
                Math.round(data.uptime / 3600) + 'h';
            this.updateElement('uptime', uptimeText);
        }
        
        if (data.connected_clients !== undefined) {
            this.updateElement('connected-clients', data.connected_clients);
        }
    }

    handleMonitoringStarted() {
        this.isMonitoring = true;
        this.updateMonitoringButtons();
        this.addLog('Real-time monitoring started', 'success');
    }

    handleMonitoringStopped() {
        this.isMonitoring = false;
        this.updateMonitoringButtons();
        this.addLog('Real-time monitoring stopped', 'info');
    }

    handleTestResult(data) {
        this.addLog(`Test result: ${data.message}`, data.success ? 'success' : 'error');
    }

    handleEmergencyStop() {
        this.addLog('Emergency stop completed', 'warning');
    }

    handleAudioStateChange(data) {
        this.addLog(`Audio state: ${data.old_state} → ${data.new_state}`, 'info');
    }

    // UI Updates
    updateConnectionStatus(connected) {
        const statusEl = document.getElementById('connection-status');
        if (statusEl) {
            if (connected) {
                statusEl.textContent = 'Connected';
                statusEl.className = 'connection-status status-connected';
            } else {
                statusEl.textContent = 'Disconnected';
                statusEl.className = 'connection-status status-disconnected';
            }
        }
    }

    updateElement(id, value) {
        const element = document.getElementById(id);
        if (element) {
            element.textContent = value;
        }
    }

    updatePipelineStates(currentState) {
        // Remove active class from all states
        const stateElements = document.querySelectorAll('.state-item');
        stateElements.forEach(el => el.classList.remove('state-active'));
        
        // Add active class to current state
        if (currentState) {
            const currentStateId = `state-${currentState.toLowerCase().replace(/_/g, '-')}`;
            const currentStateEl = document.getElementById(currentStateId);
            if (currentStateEl) {
                currentStateEl.classList.add('state-active');
            }
        }
    }

    updateMonitoringButtons() {
        const startBtn = document.getElementById('btn-start');
        const stopBtn = document.getElementById('btn-stop');
        
        if (startBtn) startBtn.disabled = this.isMonitoring;
        if (stopBtn) stopBtn.disabled = !this.isMonitoring;
    }

    // Component Initialization
    initializeComponents() {
        this.initSpectrumDisplay();
        this.updateMonitoringButtons();
    }

    initSpectrumDisplay() {
        const spectrumDisplay = document.getElementById('spectrum-display');
        if (spectrumDisplay) {
            spectrumDisplay.innerHTML = '';
            
            for (let i = 0; i < 20; i++) {
                const bar = document.createElement('div');
                bar.className = 'spectrum-bar';
                bar.style.height = '2px';
                spectrumDisplay.appendChild(bar);
            }
        }
    }

    setupEventHandlers() {
        // Set up control button handlers
        window.startMonitoring = () => this.startMonitoring();
        window.stopMonitoring = () => this.stopMonitoring();
        window.testWakeWord = () => this.testWakeWord();
        window.emergencyStop = () => this.emergencyStop();
    }

    startPeriodicUpdates() {
        // Request status every 10 seconds
        setInterval(() => {
            if (this.ws && this.ws.readyState === WebSocket.OPEN) {
                this.sendMessage({ type: 'get_status' });
            }
        }, 10000);
    }

    // Control Functions
    startMonitoring() {
        if (this.isWebSocketReady()) {
            this.sendMessage({ type: 'start_monitoring' });
        } else {
            this.addLog('WebSocket not connected', 'error');
        }
    }

    stopMonitoring() {
        if (this.isWebSocketReady()) {
            this.sendMessage({ type: 'stop_monitoring' });
        }
    }

    testWakeWord() {
        if (this.isWebSocketReady()) {
            this.sendMessage({ type: 'test_wake_word' });
            this.addLog('Wake word test triggered', 'info');
        } else {
            this.addLog('WebSocket not connected', 'error');
        }
    }

    emergencyStop() {
        if (confirm('Are you sure you want to emergency stop all voice services?')) {
            if (this.isWebSocketReady()) {
                this.sendMessage({ type: 'emergency_stop' });
                this.addLog('Emergency stop triggered', 'warning');
            } else {
                this.addLog('WebSocket not connected', 'error');
            }
        }
    }

    // Utility Functions
    isWebSocketReady() {
        return this.ws && this.ws.readyState === WebSocket.OPEN;
    }

    sendMessage(message) {
        if (this.isWebSocketReady()) {
            this.ws.send(JSON.stringify(message));
        }
    }

    addLog(message, type = 'info') {
        const logDisplay = document.getElementById('log-display');
        if (!logDisplay) return;
        
        const logEntry = document.createElement('div');
        logEntry.className = `log-entry log-${type}`;
        
        const timestamp = new Date().toLocaleTimeString();
        logEntry.textContent = `[${timestamp}] ${message}`;
        
        logDisplay.appendChild(logEntry);
        logDisplay.scrollTop = logDisplay.scrollHeight;
        
        // Keep only last 100 entries
        while (logDisplay.children.length > 100) {
            logDisplay.removeChild(logDisplay.firstChild);
        }
    }

    // Audio Visualization (to be extended by dashboard-audio.js)
    handleAudioVisualization(data) {
        // Volume meter
        const volumePercent = Math.min(100, (data.volume_level / 1000) * 100);
        this.updateVolumeBar('volume-bar', volumePercent);
        this.updateElement('volume-text', Math.round(volumePercent) + '%');
        
        // VAD confidence
        const vadPercent = Math.round(data.vad_confidence * 100);
        this.updateVolumeBar('vad-bar', vadPercent);
        this.updateElement('vad-text', vadPercent + '%');
        
        // Spectrum display
        this.updateSpectrumDisplay(data.frequency_spectrum);
    }

    updateVolumeBar(id, percent) {
        const bar = document.getElementById(id);
        if (bar) {
            bar.style.width = percent + '%';
        }
    }

    updateSpectrumDisplay(spectrum) {
        const spectrumBars = document.querySelectorAll('.spectrum-bar');
        if (spectrum && spectrum.length > 0) {
            spectrum.forEach((value, index) => {
                if (index < spectrumBars.length) {
                    const height = Math.max(2, Math.min(100, value * 100));
                    spectrumBars[index].style.height = height + '%';
                }
            });
        }
    }
}

// Initialize dashboard when page loads
window.addEventListener('load', () => {
    window.voiceDashboard = new VoiceDashboard();
});