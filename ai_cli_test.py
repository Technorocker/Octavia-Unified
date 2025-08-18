#!/usr/bin/env python3
"""
OCTAVIA AI CLI Test Interface
Transparent CLI for testing AI supervisor functionality with detailed logging
Shows command interpretation, tool routing, task creation, and execution flow
"""

import asyncio
import logging
import sys
import os
import time
import json
from typing import Dict, Any, Optional
from datetime import datetime
import traceback
from dataclasses import dataclass
from enum import Enum

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.supervisor import AISupervisor


class LogLevel(Enum):
    MINIMAL = "minimal"
    STANDARD = "standard"
    VERBOSE = "verbose"
    DEBUG = "debug"


@dataclass
class ProcessingStep:
    """Track individual processing steps"""
    step_name: str
    start_time: float
    end_time: Optional[float] = None
    status: str = "running"
    details: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.details is None:
            self.details = {}
    
    @property
    def duration(self) -> float:
        if self.end_time:
            return self.end_time - self.start_time
        return time.time() - self.start_time


class AITestCLI:
    """Transparent AI CLI for testing and debugging"""
    
    def __init__(self, log_level: LogLevel = LogLevel.STANDARD):
        self.log_level = log_level
        self.ai_supervisor = None
        self.processing_steps = []
        self.session_stats = {
            "commands_processed": 0,
            "successful_commands": 0,
            "failed_commands": 0,
            "tools_used": set(),
            "agents_used": set(),
            "session_start": time.time()
        }
        
        # Setup logging
        self._setup_logging()
        
        print("=" * 80)
        print("OCTAVIA AI CLI TEST INTERFACE")
        print("=" * 80)
        print("Transparent AI testing with detailed process visualization")
        print(f"Log Level: {log_level.value.upper()}")
        print(f"Session started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
    
    def _setup_logging(self):
        """Setup detailed logging based on log level"""
        # Configure root logger
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        
        if self.log_level == LogLevel.DEBUG:
            level = logging.DEBUG
        elif self.log_level == LogLevel.VERBOSE:
            level = logging.INFO
        else:
            level = logging.WARNING
            
        logging.basicConfig(
            level=level,
            format=log_format,
            handlers=[
                logging.StreamHandler(sys.stdout)
            ]
        )
        
        # Create our logger
        self.logger = logging.getLogger(__name__)
    
    async def initialize(self):
        """Initialize the AI supervisor"""
        self._start_step("AI Supervisor Initialization")
        
        try:
            print("\nInitializing AI Supervisor...")
            self.ai_supervisor = AISupervisor()
            
            # Check if supervisor needs initialization
            if hasattr(self.ai_supervisor, 'initialize'):
                await self.ai_supervisor.initialize()
            
            self._complete_step("AI Supervisor Initialization", status="success", 
                              details={"supervisor_ready": True})
            
            print("[OK] AI Supervisor initialized successfully")
            return True
            
        except Exception as e:
            self._complete_step("AI Supervisor Initialization", status="failed",
                              details={"error": str(e), "traceback": traceback.format_exc()})
            print(f"[ERROR] Failed to initialize AI Supervisor: {e}")
            if self.log_level in [LogLevel.VERBOSE, LogLevel.DEBUG]:
                print(f"Traceback: {traceback.format_exc()}")
            return False
    
    def _start_step(self, step_name: str, details: Dict[str, Any] = None):
        """Start tracking a processing step"""
        step = ProcessingStep(
            step_name=step_name,
            start_time=time.time(),
            details=details or {}
        )
        self.processing_steps.append(step)
        
        if self.log_level in [LogLevel.VERBOSE, LogLevel.DEBUG]:
            print(f"[Starting] {step_name}")
    
    def _complete_step(self, step_name: str, status: str = "completed", 
                      details: Dict[str, Any] = None):
        """Complete a processing step"""
        for step in reversed(self.processing_steps):
            if step.step_name == step_name and step.end_time is None:
                step.end_time = time.time()
                step.status = status
                if details:
                    step.details.update(details)
                
                if self.log_level in [LogLevel.VERBOSE, LogLevel.DEBUG]:
                    duration = step.duration
                    print(f"[Completed] {step_name} ({duration:.3f}s) - {status}")
                
                break
    
    def _display_thinking_process(self, command: str):
        """Display AI thinking process simulation"""
        print(f"\n[AI THINKING PROCESS]")
        print(f"   Command: '{command}'")
        print(f"   -> Analyzing intent...")
        print(f"   -> Checking available tools...")
        print(f"   -> Planning response...")
        
    def _display_processing_summary(self):
        """Display summary of processing steps"""
        if not self.processing_steps:
            return
            
        if self.log_level in [LogLevel.STANDARD, LogLevel.VERBOSE, LogLevel.DEBUG]:
            print(f"\n[PROCESSING SUMMARY]")
            print(f"   Total steps: {len(self.processing_steps)}")
            
            for step in self.processing_steps:
                status_icon = "[OK]" if step.status == "success" else "[FAIL]" if step.status == "failed" else "[RUN]"
                duration = f"{step.duration:.3f}s" if step.end_time else "ongoing"
                print(f"   {status_icon} {step.step_name}: {duration}")
                
                if self.log_level == LogLevel.DEBUG and step.details:
                    for key, value in step.details.items():
                        if key != "traceback":  # Skip long tracebacks in summary
                            print(f"      {key}: {value}")
    
    def _display_result_analysis(self, result: Dict[str, Any]):
        """Analyze and display AI result"""
        print(f"\n[RESULT ANALYSIS]")
        
        # Extract key information
        if "messages" in result:
            messages = result["messages"]
            if messages:
                last_message = messages[-1]
                if hasattr(last_message, 'content'):
                    response_text = last_message.content
                elif isinstance(last_message, dict):
                    response_text = last_message.get('content', 'No content')
                else:
                    response_text = str(last_message)
                
                print(f"   Response: {response_text}")
        
        # Show tools used
        if "tools_used" in result:
            tools = result["tools_used"]
            if tools:
                print(f"   Tools Used: {', '.join(tools)}")
                self.session_stats["tools_used"].update(tools)
        
        # Show agents used
        if "agents_used" in result:
            agents = result["agents_used"]
            if agents:
                print(f"   Agents Used: {', '.join(agents)}")
                self.session_stats["agents_used"].update(agents)
        
        # Show processing time
        if "processing_time" in result:
            print(f"   Processing Time: {result['processing_time']:.3f}s")
        
        # Show confidence/routing info
        if "routing_confidence" in result:
            print(f"   Routing Confidence: {result['routing_confidence']:.2f}")
        
        # Show any errors
        if "error" in result:
            print(f"   [ERROR] {result['error']}")
        
        if self.log_level == LogLevel.DEBUG:
            print(f"   [FULL RESULT] {json.dumps(result, indent=2, default=str)}")
    
    async def process_command(self, command: str) -> Dict[str, Any]:
        """Process a command through the AI supervisor with detailed logging"""
        print(f"\n{'='*60}")
        print(f"PROCESSING COMMAND: '{command}'")
        print(f"{'='*60}")
        
        # Clear previous steps
        self.processing_steps = []
        
        # Display thinking process
        self._display_thinking_process(command)
        
        # Start command processing
        self._start_step("Command Processing", {"command": command})
        
        try:
            # Process with AI supervisor
            self._start_step("AI Supervisor Processing")
            
            start_time = time.time()
            result = await self.ai_supervisor.voice_optimized_run(
                command, 
                timeout=30.0, 
                retries=1
            )
            processing_time = time.time() - start_time
            
            self._complete_step("AI Supervisor Processing", status="success",
                              details={"processing_time": processing_time})
            
            # Update stats
            self.session_stats["commands_processed"] += 1
            self.session_stats["successful_commands"] += 1
            
            # Display results
            self._display_result_analysis(result)
            self._display_processing_summary()
            
            self._complete_step("Command Processing", status="success")
            
            return result
            
        except Exception as e:
            # Handle errors
            error_details = {
                "error": str(e),
                "error_type": type(e).__name__
            }
            
            if self.log_level in [LogLevel.VERBOSE, LogLevel.DEBUG]:
                error_details["traceback"] = traceback.format_exc()
            
            self._complete_step("AI Supervisor Processing", status="failed", 
                              details=error_details)
            self._complete_step("Command Processing", status="failed", 
                              details=error_details)
            
            # Update stats
            self.session_stats["commands_processed"] += 1
            self.session_stats["failed_commands"] += 1
            
            print(f"\n[COMMAND FAILED] {e}")
            if self.log_level in [LogLevel.VERBOSE, LogLevel.DEBUG]:
                print(f"Traceback: {traceback.format_exc()}")
            
            self._display_processing_summary()
            
            return {"success": False, "error": str(e), "error_type": type(e).__name__}
    
    def display_session_stats(self):
        """Display session statistics"""
        runtime = time.time() - self.session_stats["session_start"]
        success_rate = (
            self.session_stats["successful_commands"] / 
            max(self.session_stats["commands_processed"], 1) * 100
        )
        
        print(f"\n{'='*60}")
        print(f"SESSION STATISTICS")
        print(f"{'='*60}")
        print(f"Session Runtime: {runtime:.1f}s")
        print(f"Commands Processed: {self.session_stats['commands_processed']}")
        print(f"Successful Commands: {self.session_stats['successful_commands']}")
        print(f"Failed Commands: {self.session_stats['failed_commands']}")
        print(f"Success Rate: {success_rate:.1f}%")
        
        if self.session_stats["tools_used"]:
            print(f"Tools Used: {', '.join(self.session_stats['tools_used'])}")
        
        if self.session_stats["agents_used"]:
            print(f"Agents Used: {', '.join(self.session_stats['agents_used'])}")
    
    def display_help(self):
        """Display help information"""
        print(f"\n{'='*60}")
        print(f"AI CLI COMMANDS")
        print(f"{'='*60}")
        print("Type any natural language command to test AI processing:")
        print("")
        print("Example Commands:")
        print("  • 'what time is it'")
        print("  • 'turn on the living room lights'")
        print("  • 'play some music'")
        print("  • 'search for pizza places near me'")
        print("  • 'set up movie night in the living room'")
        print("")
        print("Special Commands:")
        print("  • 'help' - Show this help")
        print("  • 'stats' - Show session statistics")
        print("  • 'log minimal|standard|verbose|debug' - Change log level")
        print("  • 'exit' or 'quit' - Exit the CLI")
        print("")
    
    async def run_interactive(self):
        """Run interactive CLI loop"""
        # Initialize
        if not await self.initialize():
            print("[ERROR] Failed to initialize AI system. Exiting.")
            return
        
        print(f"\nAI CLI Ready! Type 'help' for commands or start testing.")
        print(f"   Type any natural language command to see AI processing...")
        
        while True:
            try:
                # Get user input
                print(f"\n" + "-" * 60)
                user_input = input("Command: ").strip()
                
                if not user_input:
                    continue
                
                # Handle special commands
                if user_input.lower() in ['exit', 'quit']:
                    self.display_session_stats()
                    print("\nGoodbye!")
                    break
                
                elif user_input.lower() == 'help':
                    self.display_help()
                    continue
                
                elif user_input.lower() == 'stats':
                    self.display_session_stats()
                    continue
                
                elif user_input.lower().startswith('log '):
                    # Change log level
                    try:
                        level_str = user_input[4:].strip()
                        self.log_level = LogLevel(level_str)
                        self._setup_logging()
                        print(f"[OK] Log level changed to: {level_str.upper()}")
                    except ValueError:
                        print("[ERROR] Invalid log level. Use: minimal, standard, verbose, or debug")
                    continue
                
                # Process AI command
                result = await self.process_command(user_input)
                
            except KeyboardInterrupt:
                self.display_session_stats()
                print("\n\nInterrupted by user. Goodbye!")
                break
            except Exception as e:
                print(f"\n[ERROR] Unexpected error: {e}")
                if self.log_level in [LogLevel.VERBOSE, LogLevel.DEBUG]:
                    print(f"Traceback: {traceback.format_exc()}")


async def main():
    """Main CLI entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="OCTAVIA AI CLI Test Interface")
    parser.add_argument("--log-level", choices=["minimal", "standard", "verbose", "debug"],
                       default="standard", help="Set logging verbosity")
    parser.add_argument("--command", help="Run single command and exit")
    
    args = parser.parse_args()
    
    # Create CLI
    log_level = LogLevel(args.log_level)
    cli = AITestCLI(log_level=log_level)
    
    if args.command:
        # Single command mode
        if not await cli.initialize():
            sys.exit(1)
        
        result = await cli.process_command(args.command)
        cli.display_session_stats()
        
        # Exit with appropriate code
        success = result.get("success", True) if isinstance(result, dict) else False
        sys.exit(0 if success else 1)
    else:
        # Interactive mode
        await cli.run_interactive()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
    except Exception as e:
        print(f"\n[FATAL ERROR] {e}")
        sys.exit(1)