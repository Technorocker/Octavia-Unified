#!/usr/bin/env python3
"""
Real-time Visual Beamforming Test for Kinect
Shows directional audio detection with live visual indicators
Perfect for tuning beamforming in your actual living room environment
"""

import os
import sys
import time
import threading
import tkinter as tk
from tkinter import ttk, Canvas
import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.animation import FuncAnimation
import queue
import logging
from typing import Optional, List, Tuple

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RealTimeBeamformingVisualizer:
    """Real-time visual beamforming detector with live audio analysis"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("OCTAVIA - Live Beamforming Visualizer")
        self.root.geometry("1200x800")
        self.root.configure(bg='black')
        
        # Audio configuration
        self.sample_rate = 16000
        self.chunk_size = 480
        self.num_channels = 4  # Kinect has 4 mics
        self.buffer_duration = 2.0
        
        # Audio data
        self.audio_queue = queue.Queue(maxsize=100)
        self.audio_buffer = np.zeros((int(self.sample_rate * self.buffer_duration), self.num_channels))
        self.buffer_index = 0
        
        # Beamforming data
        self.mic_positions = np.array([
            [-0.11, 0.0, 0.0],  # Left mic
            [-0.037, 0.0, 0.0], # Center-left mic
            [0.037, 0.0, 0.0],  # Center-right mic
            [0.11, 0.0, 0.0]    # Right mic
        ])
        
        # Direction analysis
        self.direction_angles = np.linspace(-90, 90, 19)  # -90 to +90 degrees in 10-degree steps
        self.direction_strengths = np.zeros(len(self.direction_angles))
        self.dominant_direction = 0.0
        self.confidence = 0.0
        
        # Audio device detection
        self.kinect_device = None
        self.find_kinect_device()
        
        # UI setup
        self.setup_ui()
        
        # Audio stream
        self.audio_stream = None
        self.running = False
        
        # Animation
        self.animation = None
        
    def find_kinect_device(self):
        """Find Kinect audio device"""
        devices = sd.query_devices()
        for i, device in enumerate(devices):
            device_name = device["name"].lower()
            if "xbox nui sensor" in device_name or "kinect" in device_name:
                if device["max_input_channels"] >= 4:
                    self.kinect_device = {
                        "index": i,
                        "name": device["name"],
                        "channels": device["max_input_channels"]
                    }
                    logger.info(f"Found Kinect: {device['name']} with {device['max_input_channels']} channels")
                    return
        
        logger.warning("Kinect device not found, using default input device")
    
    def setup_ui(self):
        """Setup the user interface"""
        # Main title
        title_frame = tk.Frame(self.root, bg='black')
        title_frame.pack(pady=10)
        
        title_label = tk.Label(title_frame, text="OCTAVIA LIVE BEAMFORMING VISUALIZER", 
                              font=('Arial', 20, 'bold'), fg='cyan', bg='black')
        title_label.pack()
        
        subtitle_label = tk.Label(title_frame, text="Real-time directional audio detection in your living room", 
                                 font=('Arial', 12), fg='white', bg='black')
        subtitle_label.pack()
        
        # Device info
        device_frame = tk.Frame(self.root, bg='black')
        device_frame.pack(pady=5)
        
        device_text = f"Audio Device: {self.kinect_device['name'] if self.kinect_device else 'Default'}"
        if self.kinect_device:
            device_text += f" ({self.kinect_device['channels']} channels)"
        
        device_label = tk.Label(device_frame, text=device_text, 
                               font=('Arial', 10), fg='yellow', bg='black')
        device_label.pack()
        
        # Main content frame
        content_frame = tk.Frame(self.root, bg='black')
        content_frame.pack(expand=True, fill='both', padx=20, pady=10)
        
        # Left side - Directional compass
        left_frame = tk.Frame(content_frame, bg='black')
        left_frame.pack(side='left', fill='both', expand=True)
        
        compass_label = tk.Label(left_frame, text="DIRECTIONAL DETECTION", 
                                font=('Arial', 14, 'bold'), fg='cyan', bg='black')
        compass_label.pack(pady=(0, 10))
        
        # Compass canvas
        self.compass_canvas = Canvas(left_frame, width=400, height=400, bg='black', highlightthickness=0)
        self.compass_canvas.pack()
        
        # Right side - Controls and info
        right_frame = tk.Frame(content_frame, bg='black', width=300)
        right_frame.pack(side='right', fill='y', padx=(20, 0))
        right_frame.pack_propagate(False)
        
        # Controls
        controls_label = tk.Label(right_frame, text="CONTROLS", 
                                 font=('Arial', 14, 'bold'), fg='cyan', bg='black')
        controls_label.pack(pady=(0, 10))
        
        # Start/Stop button
        self.start_button = tk.Button(right_frame, text="START DETECTION", 
                                     command=self.toggle_detection,
                                     font=('Arial', 12, 'bold'),
                                     bg='green', fg='white', width=15)
        self.start_button.pack(pady=5)
        
        # Sensitivity slider
        sens_label = tk.Label(right_frame, text="Detection Sensitivity", 
                             font=('Arial', 10), fg='white', bg='black')
        sens_label.pack(pady=(20, 5))
        
        self.sensitivity_var = tk.DoubleVar(value=1.0)
        self.sensitivity_slider = tk.Scale(right_frame, from_=0.1, to=3.0, resolution=0.1,
                                          orient='horizontal', variable=self.sensitivity_var,
                                          bg='black', fg='white', highlightthickness=0)
        self.sensitivity_slider.pack(pady=5)
        
        # Audio level indicators
        levels_label = tk.Label(right_frame, text="MICROPHONE LEVELS", 
                               font=('Arial', 12, 'bold'), fg='cyan', bg='black')
        levels_label.pack(pady=(30, 10))
        
        self.mic_level_vars = []
        self.mic_level_bars = []
        
        for i in range(4):
            mic_frame = tk.Frame(right_frame, bg='black')
            mic_frame.pack(fill='x', pady=2)
            
            mic_label = tk.Label(mic_frame, text=f"Mic {i+1}:", 
                                font=('Arial', 9), fg='white', bg='black', width=6)
            mic_label.pack(side='left')
            
            level_var = tk.DoubleVar()
            self.mic_level_vars.append(level_var)
            
            level_bar = ttk.Progressbar(mic_frame, variable=level_var, maximum=100, length=150)
            level_bar.pack(side='left', padx=5)
            self.mic_level_bars.append(level_bar)
        
        # Detection info
        info_label = tk.Label(right_frame, text="DETECTION INFO", 
                             font=('Arial', 12, 'bold'), fg='cyan', bg='black')
        info_label.pack(pady=(30, 10))
        
        self.direction_var = tk.StringVar(value="Direction: --")
        self.confidence_var = tk.StringVar(value="Confidence: --")
        self.audio_level_var = tk.StringVar(value="Audio Level: --")
        
        direction_label = tk.Label(right_frame, textvariable=self.direction_var, 
                                  font=('Arial', 11), fg='lime', bg='black')
        direction_label.pack(pady=2)
        
        confidence_label = tk.Label(right_frame, textvariable=self.confidence_var, 
                                   font=('Arial', 11), fg='lime', bg='black')
        confidence_label.pack(pady=2)
        
        audio_label = tk.Label(right_frame, textvariable=self.audio_level_var, 
                              font=('Arial', 11), fg='lime', bg='black')
        audio_label.pack(pady=2)
        
        # Instructions
        instructions_label = tk.Label(right_frame, text="INSTRUCTIONS", 
                                     font=('Arial', 12, 'bold'), fg='cyan', bg='black')
        instructions_label.pack(pady=(30, 10))
        
        instructions_text = (
            "1. Click START to begin detection\n"
            "2. Speak from different positions\n"
            "3. Watch the compass for direction\n"
            "4. Green = strong signal\n"
            "5. Red = weak/background\n"
            "6. Adjust sensitivity as needed"
        )
        
        instructions = tk.Label(right_frame, text=instructions_text, 
                               font=('Arial', 9), fg='white', bg='black', 
                               justify='left', wraplength=250)
        instructions.pack(pady=5)
        
        # Draw initial compass
        self.draw_compass()
    
    def draw_compass(self):
        """Draw the directional compass"""
        self.compass_canvas.delete("all")
        
        # Canvas dimensions
        cx, cy = 200, 200  # Center
        radius = 150
        
        # Background circle
        self.compass_canvas.create_oval(cx-radius, cy-radius, cx+radius, cy+radius, 
                                       outline='white', width=2)
        
        # Direction lines and labels
        for angle_deg in range(-90, 91, 30):
            angle_rad = np.radians(angle_deg)
            
            # Line from center to edge
            x1 = cx
            y1 = cy
            x2 = cx + radius * 0.9 * np.sin(angle_rad)
            y2 = cy - radius * 0.9 * np.cos(angle_rad)  # Negative because canvas Y is flipped
            
            color = 'white' if angle_deg % 90 == 0 else 'gray'
            width = 2 if angle_deg % 90 == 0 else 1
            
            self.compass_canvas.create_line(x1, y1, x2, y2, fill=color, width=width)
            
            # Labels
            label_x = cx + radius * 1.1 * np.sin(angle_rad)
            label_y = cy - radius * 1.1 * np.cos(angle_rad)
            
            if angle_deg == -90:
                label = "L"
            elif angle_deg == 0:
                label = "C"
            elif angle_deg == 90:
                label = "R"
            else:
                label = f"{angle_deg}°"
            
            self.compass_canvas.create_text(label_x, label_y, text=label, 
                                           fill='cyan', font=('Arial', 10, 'bold'))
        
        # Center dot
        self.compass_canvas.create_oval(cx-5, cy-5, cx+5, cy+5, fill='cyan', outline='cyan')
        
        # Labels
        self.compass_canvas.create_text(cx, 30, text="TV/FRONT", 
                                       fill='yellow', font=('Arial', 12, 'bold'))
        self.compass_canvas.create_text(30, cy, text="LEFT\nSPEAKER", 
                                       fill='orange', font=('Arial', 10))
        self.compass_canvas.create_text(370, cy, text="RIGHT\nSPEAKER", 
                                       fill='orange', font=('Arial', 10))
        self.compass_canvas.create_text(cx, 370, text="USER POSITION", 
                                       fill='lime', font=('Arial', 12, 'bold'))
    
    def update_compass(self):
        """Update compass with current detection data"""
        self.draw_compass()
        
        cx, cy = 200, 200
        radius = 150
        
        # Draw direction strengths as colored arcs
        for i, angle_deg in enumerate(self.direction_angles):
            strength = self.direction_strengths[i]
            if strength > 0.1:  # Only show significant detections
                
                angle_rad = np.radians(angle_deg)
                
                # Color based on strength
                if strength > 0.7:
                    color = 'lime'  # Strong signal
                elif strength > 0.4:
                    color = 'yellow'  # Medium signal
                else:
                    color = 'orange'  # Weak signal
                
                # Draw strength indicator
                strength_radius = radius * 0.8 * strength
                x = cx + strength_radius * np.sin(angle_rad)
                y = cy - strength_radius * np.cos(angle_rad)
                
                self.compass_canvas.create_oval(x-5, y-5, x+5, y+5, 
                                               fill=color, outline=color)
        
        # Draw dominant direction arrow
        if self.confidence > 0.3:
            angle_rad = np.radians(self.dominant_direction)
            
            # Arrow line
            x1 = cx
            y1 = cy
            x2 = cx + radius * 0.7 * np.sin(angle_rad)
            y2 = cy - radius * 0.7 * np.cos(angle_rad)
            
            # Color based on confidence
            if self.confidence > 0.8:
                arrow_color = 'lime'
                width = 4
            elif self.confidence > 0.5:
                arrow_color = 'yellow'
                width = 3
            else:
                arrow_color = 'orange'
                width = 2
            
            self.compass_canvas.create_line(x1, y1, x2, y2, 
                                           fill=arrow_color, width=width, 
                                           arrow=tk.LAST, arrowshape=(16, 20, 6))
    
    def audio_callback(self, indata, frames, time, status):
        """Audio input callback"""
        if status:
            logger.warning(f"Audio status: {status}")
        
        try:
            # Add to queue for processing
            if not self.audio_queue.full():
                # Convert buffer to numpy array properly
                audio_data = np.array(indata, copy=True)
                self.audio_queue.put_nowait(audio_data)
        except queue.Full:
            pass  # Drop frames if queue is full
    
    def process_audio(self):
        """Process audio data for beamforming analysis"""
        while self.running:
            try:
                # Get audio data
                audio_chunk = self.audio_queue.get(timeout=0.1)
                
                # Add to circular buffer
                chunk_size = min(audio_chunk.shape[0], 
                                self.audio_buffer.shape[0] - self.buffer_index)
                
                if chunk_size > 0:
                    self.audio_buffer[self.buffer_index:self.buffer_index + chunk_size] = audio_chunk[:chunk_size]
                    self.buffer_index = (self.buffer_index + chunk_size) % self.audio_buffer.shape[0]
                
                # Calculate microphone levels
                if audio_chunk.shape[1] >= 4:
                    for i in range(4):
                        rms = np.sqrt(np.mean(audio_chunk[:, i] ** 2))
                        level_percent = min(100, rms * 10000)  # Scale for display
                        self.mic_level_vars[i].set(level_percent)
                
                # Perform direction analysis
                self.analyze_direction(audio_chunk)
                
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Audio processing error: {e}")
    
    def analyze_direction(self, audio_chunk):
        """Analyze audio direction using simple delay-and-sum beamforming"""
        if audio_chunk.shape[1] < 4:
            return
        
        # Calculate overall audio level
        overall_rms = np.sqrt(np.mean(audio_chunk ** 2))
        self.audio_level_var.set(f"Audio Level: {overall_rms*1000:.1f}")
        
        # Only analyze if there's significant audio
        if overall_rms < 0.001:
            self.direction_strengths.fill(0)
            self.confidence = 0
            return
        
        # Simple direction analysis using cross-correlation delays
        c = 343  # Speed of sound in m/s
        
        # Reset direction strengths
        self.direction_strengths.fill(0)
        
        for i, angle_deg in enumerate(self.direction_angles):
            angle_rad = np.radians(angle_deg)
            direction = np.array([np.sin(angle_rad), np.cos(angle_rad), 0])
            
            # Calculate expected delays for this direction
            delays = []
            for mic_pos in self.mic_positions:
                delay_distance = np.dot(mic_pos, direction)
                delay_samples = int(delay_distance / c * self.sample_rate)
                delays.append(delay_samples)
            
            # Align and sum signals
            min_delay = min(delays)
            max_delay = max(delays)
            
            if max_delay - min_delay < audio_chunk.shape[0]:
                aligned_signals = []
                
                for j in range(4):
                    delay = delays[j] - min_delay
                    if delay >= 0 and delay < audio_chunk.shape[0]:
                        if delay == 0:
                            aligned_signals.append(audio_chunk[:, j])
                        else:
                            padded = np.pad(audio_chunk[:, j], (delay, 0), mode='constant')[:-delay]
                            aligned_signals.append(padded)
                
                if len(aligned_signals) >= 3:
                    # Sum aligned signals
                    beamformed = np.mean(aligned_signals, axis=0)
                    
                    # Calculate strength (energy in beamformed signal)
                    strength = np.sqrt(np.mean(beamformed ** 2))
                    self.direction_strengths[i] = strength * self.sensitivity_var.get()
        
        # Find dominant direction
        if np.max(self.direction_strengths) > 0:
            max_idx = np.argmax(self.direction_strengths)
            self.dominant_direction = self.direction_angles[max_idx]
            self.confidence = self.direction_strengths[max_idx] / (np.mean(self.direction_strengths) + 1e-6)
            self.confidence = min(1.0, self.confidence)
        else:
            self.confidence = 0
        
        # Update UI
        self.direction_var.set(f"Direction: {self.dominant_direction:.0f}°")
        self.confidence_var.set(f"Confidence: {self.confidence:.2f}")
    
    def update_display(self):
        """Update the visual display"""
        if self.running:
            self.update_compass()
        
        # Schedule next update
        self.root.after(100, self.update_display)  # Update at 10 FPS
    
    def toggle_detection(self):
        """Start or stop audio detection"""
        if not self.running:
            self.start_detection()
        else:
            self.stop_detection()
    
    def start_detection(self):
        """Start audio detection"""
        try:
            # Configure audio stream
            device_index = self.kinect_device["index"] if self.kinect_device else None
            channels = min(4, self.kinect_device["channels"]) if self.kinect_device else 1
            
            logger.info(f"Starting audio stream: device={device_index}, channels={channels}")
            
            self.audio_stream = sd.RawInputStream(
                device=device_index,
                samplerate=self.sample_rate,
                blocksize=self.chunk_size,
                channels=channels,
                dtype=np.float32,
                callback=self.audio_callback
            )
            
            self.audio_stream.start()
            self.running = True
            
            # Start processing thread
            self.processing_thread = threading.Thread(target=self.process_audio, daemon=True)
            self.processing_thread.start()
            
            # Update UI
            self.start_button.config(text="STOP DETECTION", bg='red')
            logger.info("Audio detection started")
            
        except Exception as e:
            logger.error(f"Failed to start audio detection: {e}")
            tk.messagebox.showerror("Error", f"Failed to start audio detection:\n{e}")
    
    def stop_detection(self):
        """Stop audio detection"""
        self.running = False
        
        if self.audio_stream:
            self.audio_stream.stop()
            self.audio_stream.close()
            self.audio_stream = None
        
        # Reset displays
        self.direction_strengths.fill(0)
        self.confidence = 0
        for var in self.mic_level_vars:
            var.set(0)
        
        # Update UI
        self.start_button.config(text="START DETECTION", bg='green')
        self.draw_compass()
        logger.info("Audio detection stopped")
    
    def run(self):
        """Run the visualizer"""
        # Start display updates
        self.update_display()
        
        # Handle window close
        def on_closing():
            self.stop_detection()
            self.root.destroy()
        
        self.root.protocol("WM_DELETE_WINDOW", on_closing)
        
        logger.info("Visual beamforming test started")
        logger.info("Speak from different positions to see directional detection")
        
        self.root.mainloop()


if __name__ == "__main__":
    try:
        visualizer = RealTimeBeamformingVisualizer()
        visualizer.run()
    except KeyboardInterrupt:
        print("\nVisualizer stopped by user")
    except Exception as e:
        print(f"Error running visualizer: {e}")
        import traceback
        traceback.print_exc()