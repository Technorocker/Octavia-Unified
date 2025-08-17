"""
OCTAVIA Hybrid Interface
Provides both voice and CLI interaction modes
"""

import asyncio
import threading
import logging
from datetime import datetime


class HybridInterface:
    """
    Hybrid interface supporting both voice and CLI interaction
    Perfect for development, testing, and RDP environments
    """

    def __init__(self, voice_system):
        self.voice_system = voice_system
        self.logger = logging.getLogger(__name__)

        # Interface state
        self.running = False
        self.cli_enabled = True
        self.voice_enabled = True

        # CLI thread
        self.cli_thread = None

        # Command history
        self.command_history = []

    def set_voice_enabled(self, enabled: bool):
        """Enable or disable voice processing"""
        self.voice_enabled = enabled
        self.logger.info(f"Voice processing {'enabled' if enabled else 'disabled'}")

    def set_cli_enabled(self, enabled: bool):
        """Enable or disable CLI input"""
        self.cli_enabled = enabled
        self.logger.info(f"CLI input {'enabled' if enabled else 'disabled'}")

    async def start_hybrid_mode(self):
        """Start hybrid interface with both voice and CLI"""
        self.running = True

        print("\n" + "=" * 60)
        print("OCTAVIA HYBRID INTERFACE")
        print("=" * 60)
        print("Voice: ENABLED  |  CLI: ENABLED")
        print("")
        print("Commands:")
        print("  Type your message and press Enter")
        print("  ':voice on/off' - Toggle voice processing")
        print("  ':status' - Show system status")
        print("  ':history' - Show command history")
        print("  ':help' - Show help")
        print("  ':quit' - Exit system")
        print("")

        if self.voice_enabled:
            print("Voice wake words: 'octavia', 'hey octavia'")
            print("Voice is listening in background...")
        else:
            print("Voice processing disabled (RDP mode)")

        print("\nReady for input...")
        print("-" * 60)

        # Start CLI input thread
        if self.cli_enabled:
            self.cli_thread = threading.Thread(
                target=self._cli_input_loop, daemon=True, name="cli_input"
            )
            self.cli_thread.start()

        # Keep the async loop running
        try:
            while self.running:
                await asyncio.sleep(0.1)
        except KeyboardInterrupt:
            await self.shutdown()

    async def start_cli_only_mode(self):
        """Start CLI-only interface (no voice)"""
        self.voice_enabled = False
        self.cli_enabled = True
        self.running = True

        print("\n" + "=" * 60)
        print("OCTAVIA CLI INTERFACE")
        print("=" * 60)
        print("Voice: DISABLED  |  CLI: ENABLED")
        print("")
        print("Perfect for RDP, testing, and development!")
        print("")
        print("Commands:")
        print("  Type your message and press Enter")
        print("  ':status' - Show system status")
        print("  ':history' - Show command history")
        print("  ':help' - Show help")
        print("  ':quit' - Exit system")
        print("")
        print("Ready for input...")
        print("-" * 60)

        # Simple synchronous CLI loop (no threading issues)
        try:
            while self.running:
                try:
                    user_input = input(">>> ").strip()

                    if not user_input:
                        continue

                    # Handle special commands
                    if user_input.startswith(":"):
                        self._handle_cli_command(user_input)
                        continue

                    # Process regular message
                    await self._process_cli_message(user_input)

                except EOFError:
                    print("\nShutdown requested")
                    break
                except KeyboardInterrupt:
                    print("\nShutdown requested")
                    break

        except Exception as e:
            self.logger.error(f"CLI error: {e}")
            print(f"CLI error: {e}")
        finally:
            await self.shutdown()

    def _cli_input_loop(self):
        """CLI input loop (runs in separate thread)"""
        try:
            while self.running:
                try:
                    # Get user input
                    user_input = input(">>> ").strip()

                    if not user_input:
                        continue

                    # Handle special commands
                    if user_input.startswith(":"):
                        self._handle_cli_command(user_input)
                        continue

                    # Process as regular message
                    # Schedule the processing in the main event loop
                    loop = asyncio.get_event_loop()
                    future = asyncio.run_coroutine_threadsafe(
                        self._process_cli_message(user_input), loop
                    )
                    # Wait for completion with timeout
                    try:
                        future.result(timeout=60.0)  # 60 second timeout
                    except Exception as e:
                        print(f"\n[ERROR] Message processing failed: {e}")
                        print("-" * 40)

                except EOFError:
                    # Handle Ctrl+D
                    print("\nShutdown requested")
                    self.running = False
                    break
                except KeyboardInterrupt:
                    # Handle Ctrl+C
                    print("\nShutdown requested")
                    self.running = False
                    break

        except Exception as e:
            self.logger.error(f"CLI input loop error: {e}")

    def _handle_cli_command(self, command: str):
        """Handle special CLI commands"""
        command = command.lower()

        if command == ":quit" or command == ":exit":
            print("Shutting down OCTAVIA...")
            self.running = False

        elif command == ":voice on":
            self.set_voice_enabled(True)
            print("[OK] Voice processing enabled")

        elif command == ":voice off":
            self.set_voice_enabled(False)
            print("[OK] Voice processing disabled")

        elif command == ":status":
            self._show_status()

        elif command == ":history":
            self._show_history()

        elif command == ":help":
            self._show_help()

        elif command == ":clear":
            # Clear screen (works on Windows and Linux)
            import os

            os.system("cls" if os.name == "nt" else "clear")
            print("Screen cleared!")

        elif command == ":clean":
            print("\n" + "=" * 60)
            print("OCTAVIA CLI INTERFACE - CLEANED")
            print("=" * 60)
            print("Ready for clean conversation...")
            print("-" * 60)

        else:
            print(f"Unknown command: {command}")
            print("Type ':help' for available commands")

    async def _process_cli_message(self, message: str):
        """Process a CLI message through the AI system"""
        try:
            # Add to history
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.command_history.append(
                {"timestamp": timestamp, "input": message, "source": "CLI"}
            )

            print(f"\n[{timestamp}] Processing: {message}")
            print("Please wait...")

            # Suppress ALL console debug output during CLI processing
            import logging
            import sys
            from io import StringIO

            # Store original loggers and levels
            loggers_to_suppress = [
                "src.core.supervisor",
                "src.services.voice.unified_voice_system",
                "httpx",
                "faster_whisper",
                "urllib3",
            ]

            original_levels = {}
            for logger_name in loggers_to_suppress:
                logger = logging.getLogger(logger_name)
                original_levels[logger_name] = logger.level
                logger.setLevel(logging.CRITICAL)  # Only show critical errors

            # Temporarily redirect stdout to capture and suppress debug prints
            original_stdout = sys.stdout
            captured_output = StringIO()

            # Process through AI supervisor
            if (
                hasattr(self.voice_system, "ai_supervisor")
                and self.voice_system.ai_supervisor
            ):
                try:
                    # Redirect stdout during processing to suppress debug prints
                    sys.stdout = captured_output

                    result = await self.voice_system.ai_supervisor.voice_optimized_run(
                        message
                    )

                    # Restore stdout
                    sys.stdout = original_stdout

                    if result and "messages" in result:
                        # Get the last AI response
                        response_found = False
                        for msg in reversed(result["messages"]):
                            if (
                                hasattr(msg, "content")
                                and msg.content
                                and msg.content.strip()
                            ):
                                response = msg.content.strip()
                                print(f"\n[OCTAVIA] {response}")

                                # Add response to history
                                self.command_history[-1]["response"] = response
                                self.command_history[-1]["processing_time"] = (
                                    result.get("processing_time", 0)
                                )
                                response_found = True
                                break

                        if not response_found:
                            print("\n[WARNING] AI provided empty response")
                    else:
                        print("\n[ERROR] No response from AI supervisor")
                        print(f"Result: {result}")

                except Exception as ai_error:
                    # Restore stdout if error occurred
                    sys.stdout = original_stdout
                    print(f"\n[ERROR] AI processing failed: {ai_error}")
                    self.logger.error(f"AI processing error: {ai_error}")
            else:
                print("\n[ERROR] AI supervisor not available")

        except Exception as e:
            self.logger.error(f"CLI message processing error: {e}")
            print(f"\n[ERROR] Processing failed: {e}")

        finally:
            # Always restore stdout and log levels
            try:
                sys.stdout = original_stdout
                # Restore all logger levels
                for logger_name, level in original_levels.items():
                    logging.getLogger(logger_name).setLevel(level)
            except:
                pass
            print("-" * 50)

    def _show_status(self):
        """Show system status"""
        print("\n" + "=" * 40)
        print("OCTAVIA SYSTEM STATUS")
        print("=" * 40)

        if hasattr(self.voice_system, "get_system_status"):
            try:
                status = self.voice_system.get_system_status()

                print(
                    f"System Running: {'YES' if status['system']['running'] else 'NO'}"
                )
                print(f"Uptime: {status['system'].get('uptime_hours', 0):.2f} hours")
                print(f"Boot Time: {status['system'].get('boot_time_seconds', 0):.2f}s")

                print(f"\nComponents ({len(status['components'])} total):")
                for name, comp in status["components"].items():
                    health = "OK" if comp["healthy"] else "FAIL"
                    print(f"  {name.title()}: {health}")

                if "performance" in status:
                    perf = status["performance"]
                    print(f"\nPerformance:")
                    print(f"  Total Interactions: {perf.get('total_interactions', 0)}")
                    print(f"  Success Rate: {perf.get('success_rate', 0)*100:.1f}%")

            except Exception as e:
                print(f"Error getting status: {e}")
        else:
            print("Status not available")

        print(f"\nInterface Mode:")
        print(f"  Voice: {'ENABLED' if self.voice_enabled else 'DISABLED'}")
        print(f"  CLI: {'ENABLED' if self.cli_enabled else 'DISABLED'}")
        print(f"  Commands Processed: {len(self.command_history)}")

    def _show_history(self):
        """Show command history"""
        print("\n" + "=" * 50)
        print("COMMAND HISTORY")
        print("=" * 50)

        if not self.command_history:
            print("No commands in history")
            return

        for i, cmd in enumerate(self.command_history[-10:], 1):  # Show last 10
            print(f"\n{i}. [{cmd['timestamp']}] ({cmd['source']})")
            print(f"   Input: {cmd['input']}")
            if "response" in cmd:
                response = (
                    cmd["response"][:100] + "..."
                    if len(cmd["response"]) > 100
                    else cmd["response"]
                )
                print(f"   Response: {response}")
                if "processing_time" in cmd:
                    print(f"   Time: {cmd['processing_time']:.2f}s")

    def _show_help(self):
        """Show help information"""
        print("\n" + "=" * 55)
        print("OCTAVIA CLI HELP")
        print("=" * 55)

        print("\nRegular Conversation:")
        print("  Type any message and press Enter")
        print("  Examples:")
        print("    - What time is it?")
        print("    - Tell me a joke")
        print("    - What's the weather today?")
        print("    - How can you help me?")

        print("\nSpecial Commands:")
        print("  :help      - Show this help")
        print("  :status    - Show system status")
        print("  :history   - Show recent conversations")
        print("  :clear     - Clear screen")
        print("  :clean     - Reset interface")
        print("  :quit      - Exit OCTAVIA")

        if self.voice_enabled:
            print("\nVoice Mode:")
            print("  Wake words: 'octavia', 'hey octavia'")
            print("  Voice processing enabled alongside CLI")
        else:
            print("\nVoice Mode: DISABLED")
            print("  Perfect for RDP and development")

        print("\nTips:")
        print("  - All conversations are logged for your reference")
        print("  - Use natural language - OCTAVIA understands context")
        print("  - Check :status to see system performance")

        print("\n" + "=" * 55)

    async def shutdown(self):
        """Shutdown hybrid interface"""
        self.running = False
        self.logger.debug("Hybrid interface shutting down")

        if self.cli_thread and self.cli_thread.is_alive():
            print("\nShutting down CLI...")

        print("Hybrid interface shutdown complete")
