#!/usr/bin/env python3
"""
Enhanced Interactive StyleTTS2 CLI with Proper Voice Cloning
Fixed to use LibriTTS model for better voice cloning
"""

import torch
from pathlib import Path
import numpy as np
import sounddevice as sd
import soundfile as sf

# Patch torch.load first
original_torch_load = torch.load


def patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return original_torch_load(*args, **kwargs)


torch.load = patched_torch_load

# Import StyleTTS2 library after patching
from styletts2 import tts


class InteractiveTTS:
    def __init__(self):
        self.tts_engine = None
        self.speaker_file = None
        self.use_voice_cloning = False
        self.sample_rate = 24000

        # Voice cloning parameters
        self.alpha = 0.3  # Controls timbre similarity to reference
        self.beta = 0.7  # Controls prosody similarity to reference

    def initialize(self):
        """Initialize StyleTTS2 with LibriTTS model for voice cloning"""
        print("Initializing StyleTTS2...")

        # Try LibriTTS first (best for voice cloning), then fallback to LJSpeech
        model_configs = [
            {
                "name": "LibriTTS (Voice Cloning)",
                "model_dir": Path("models/StyleTTS2/Models/LibriTTS"),
                "checkpoint": "epochs_2nd_00020.pth",
                "config": "config.yml",
            },
            {
                "name": "LJSpeech",
                "model_dir": Path("models/StyleTTS2/Models/LJSpeech"),
                "checkpoint": "epoch_2nd_00100.pth",
                "config": "config.yml",
            },
        ]

        for model_config in model_configs:
            model_dir = model_config["model_dir"]
            checkpoint_path = model_dir / model_config["checkpoint"]
            config_path = model_dir / model_config["config"]

            if checkpoint_path.exists() and config_path.exists():
                print(f"Using {model_config['name']} model: {checkpoint_path.name}")
                try:
                    self.tts_engine = tts.StyleTTS2(
                        model_checkpoint_path=str(checkpoint_path),
                        config_path=str(config_path),
                    )
                    print(f"[OK] {model_config['name']} model loaded successfully")
                    break
                except Exception as e:
                    print(f"[ERROR] Failed to load {model_config['name']}: {e}")
                    continue

        if not self.tts_engine:
            print("[ERROR] No valid StyleTTS2 model found")
            return False

        # Check for speaker files
        speakers_dir = Path("./models/StyleTTS2/speakers")
        if speakers_dir.exists():
            speaker_files = list(speakers_dir.glob("*.wav"))
            if speaker_files:
                self.speaker_file = str(speaker_files[0])
                print(f"Found speaker: {speaker_files[0].name}")
            else:
                print(f"No speaker files found in {speakers_dir}")

        print("[OK] StyleTTS2 Ready!")
        return True

    def generate_tts(self, text):
        """Generate TTS audio with proper voice cloning"""
        try:
            if not text.strip():
                print("No text provided")
                return

            print(f"Generating: '{text}'")

            if self.use_voice_cloning and self.speaker_file:
                print(f"Using voice cloning (alpha={self.alpha}, beta={self.beta})...")
                print(f"Reference audio: {Path(self.speaker_file).name}")

                # Generate with voice cloning parameters
                audio = self.tts_engine.inference(
                    text=text,
                    target_voice_path=self.speaker_file,
                    alpha=self.alpha,
                    beta=self.beta,
                    diffusion_steps=5,
                    embedding_scale=1.0,
                    output_wav_file=None,
                )
            else:
                print("Using default voice...")
                audio = self.tts_engine.inference(
                    text=text,
                    diffusion_steps=5,
                    embedding_scale=1.0,
                    output_wav_file=None,
                )

            if audio is None:
                print("[ERROR] Error: No audio generated")
                return

            # Convert to numpy if it's a tensor
            if isinstance(audio, torch.Tensor):
                audio = audio.cpu().numpy()

            # Ensure it's a 1D array
            if audio.ndim > 1:
                audio = audio.squeeze()

            # Normalize audio to prevent clipping
            audio = self.normalize_audio(audio)

            # Play audio directly
            self.play_audio(audio)

        except Exception as e:
            print(f"[ERROR] Error during generation: {e}")
            import traceback

            traceback.print_exc()

    def normalize_audio(self, audio):
        """Normalize audio to safe levels"""
        if len(audio) == 0:
            return audio

        peak = np.max(np.abs(audio))
        if peak > 0.9:  # Too loud
            audio = audio * (0.9 / peak)
        elif peak < 0.1:  # Too quiet
            audio = audio * (0.3 / peak)
        return audio

    def play_audio(self, audio):
        """Play audio using sounddevice"""
        try:
            print("Playing audio...")
            sd.play(audio, self.sample_rate)
            sd.wait()
            print("[OK] Playback complete")
        except Exception as e:
            print(f"[ERROR] Playback error: {e}")
            # Fallback to saving file
            output_file = "tts_output.wav"
            try:
                sf.write(output_file, audio, self.sample_rate)
                print(f"  Audio saved to {output_file}")
            except Exception as save_error:
                print(f"[ERROR] Could not save audio: {save_error}")

    def run(self):
        """Run interactive loop"""
        print("=" * 60)
        print("Interactive StyleTTS2 with Voice Cloning")
        print("=" * 60)

        if not self.initialize():
            return

        print("\\nCommands:")
        print("  [text] - Speak the text")
        print("  clone on - Enable voice cloning")
        print("  clone off - Disable voice cloning")
        print("  alpha [0.0-1.0] - Set timbre similarity (default: 0.3)")
        print("  beta [0.0-1.0] - Set prosody similarity (default: 0.7)")
        print("  status - Show current settings")
        print("  test - Run a quick test")
        print("  quit - Exit")
        print()

        while True:
            try:
                user_input = input("TTS> ").strip()

                if not user_input:
                    continue

                if user_input.lower() == "quit":
                    break

                elif user_input.lower() == "clone on":
                    if self.speaker_file:
                        self.use_voice_cloning = True
                        print("[OK] Voice cloning ENABLED")
                    else:
                        print("[ERROR] No speaker file available for cloning")
                    continue

                elif user_input.lower() == "clone off":
                    self.use_voice_cloning = False
                    print("[OK] Voice cloning DISABLED")
                    continue

                elif user_input.lower().startswith("alpha "):
                    try:
                        alpha_val = float(user_input.split()[1])
                        if 0.0 <= alpha_val <= 1.0:
                            self.alpha = alpha_val
                            print(f"[OK] Alpha set to {self.alpha} (timbre similarity)")
                        else:
                            print("[ERROR] Alpha must be between 0.0 and 1.0")
                    except (IndexError, ValueError):
                        print("[ERROR] Usage: alpha [0.0-1.0]")
                    continue

                elif user_input.lower().startswith("beta "):
                    try:
                        beta_val = float(user_input.split()[1])
                        if 0.0 <= beta_val <= 1.0:
                            self.beta = beta_val
                            print(f"[OK] Beta set to {self.beta} (prosody similarity)")
                        else:
                            print("[ERROR] Beta must be between 0.0 and 1.0")
                    except (IndexError, ValueError):
                        print("[ERROR] Usage: beta [0.0-1.0]")
                    continue

                elif user_input.lower() == "status":
                    print("\\nCurrent Status:")
                    print(
                        f"Voice cloning: {'ON' if self.use_voice_cloning else '🔇 OFF'}"
                    )
                    print(
                        f"Speaker file: {Path(self.speaker_file).name if self.speaker_file else '[ERROR] None'}"
                    )
                    print(f"Alpha (timbre): {self.alpha}")
                    print(f"Beta (prosody): {self.beta}")
                    print(f"Sample rate: {self.sample_rate}Hz")
                    print(
                        f"Model ready: {'[OK] Yes' if self.tts_engine else '[ERROR] No'}"
                    )
                    continue

                elif user_input.lower() == "test":
                    print("Running quick test...")
                    test_text = "Hello, this is a test of the voice cloning system."
                    self.generate_tts(test_text)
                    continue

                # Generate TTS for any other input
                self.generate_tts(user_input)

            except KeyboardInterrupt:
                break
            except EOFError:
                break
            except Exception as e:
                print(f"[ERROR] Error: {e}")

        print("\\nGoodbye!")


if __name__ == "__main__":
    cli = InteractiveTTS()
    cli.run()
