import asyncio
import cmd
import time
import logging
import os
import aiohttp
import traceback
from concurrent.futures import ThreadPoolExecutor
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.tree import Tree

from plexapi.server import PlexServer
from pymongo import MongoClient
from langchain_core.messages import HumanMessage

# Load environment variables from .env file with proper cache clearing
try:
    from dotenv import load_dotenv
    
    # Clear problematic cached environment variables
    if 'HOME_ASSISTANT_URL' in os.environ and os.environ['HOME_ASSISTANT_URL'].startswith('http://'):
        del os.environ['HOME_ASSISTANT_URL']
    load_dotenv()

except ImportError:
    pass  # dotenv not available, use system environment variables

from src.core.supervisor import AISupervisor
from src.agents.registry.agent_registry import agent_registry


class AISupervisorCLI(cmd.Cmd):
    """Interactive CLI for monitoring and debugging the AI Supervisor system."""

    intro = "OCTAVIA AI Supervisor CLI - Type 'help' for commands\n"
    prompt = "(ai-supervisor) "

    def __init__(self, supervisor):
        super().__init__()
        self.supervisor = supervisor
        self.console = Console()
        self.last_response = None
        self.session_start = time.time()
        self.executor = ThreadPoolExecutor(max_workers=1)

    def default(self, line):
        """Handle all input - treat as query unless starts with /"""
        if line.startswith("/"):
            # Handle as command
            cmd, *args = line[1:].split(maxsplit=1)
            if hasattr(self, f"do_{cmd}"):
                return getattr(self, f"do_{cmd}")(args[0] if args else None)
            self.console.print(f"[red]Unknown command: {cmd}[/red]")
        else:
            # Handle as query
            self.do_run(line)

    def do_run(self, arg):
        """Execute a query through the supervisor: run <query> or just <query>"""
        if not arg:
            self.console.print("[red]Error: Please provide a query[/red]")
            return

        async def execute_query():
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                transient=True,
            ) as progress:
                task = progress.add_task(f"Processing: '{arg}'", total=1)
                try:
                    # Use longer timeout for CLI testing and add more detailed progress
                    progress.update(
                        task, description="Processing through supervisor..."
                    )

                    # Use supervisor for LangGraph agent routing with longer timeout for HA operations
                    result = await self.supervisor.run(arg, timeout=30.0)
                    self.last_response = result
                    progress.update(task, advance=1, description="[green]Done![/green]")

                    # Handle response formatting
                    self.console.print("\n[bold]Results:[/bold]")

                    # Extract response content
                    if result and "response" in result:
                        content = result["response"]
                    elif result and "messages" in result:
                        last_msg = result["messages"][-1]
                        content = getattr(last_msg, "content", str(last_msg))
                    else:
                        content = str(result)

                    self.console.print(
                        Panel(content, title="Response", border_style="blue")
                    )

                    # Show metadata
                    meta_table = Table(title="Metadata", show_header=False)
                    meta_table.add_column("Key")
                    meta_table.add_column("Value")

                    if result and "sender" in result:
                        meta_table.add_row("Sender", result["sender"])
                    if result and "total_processing_time" in result:
                        meta_table.add_row(
                            "Processing Time", f"{result['total_processing_time']:.2f}s"
                        )

                    self.console.print(meta_table)

                except Exception as e:
                    progress.update(task, description=f"[red]Error: {str(e)}[/red]")
                    self.console.print_exception()

        # Run the async query directly in a way that doesn't block the CLI
        try:
            # Always create a new event loop for CLI to avoid conflicts
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            # Run the query
            loop.run_until_complete(execute_query())
        except Exception as e:
            self.console.print(f"[red]Error executing query: {str(e)}[/red]")
        finally:
            # Clean up loop
            try:
                loop.close()
            except:
                pass

    def do_status(self, arg):
        """Display system status and health"""
        try:
            health = self.supervisor.check_health()
            stats = self.supervisor.get_performance_stats()

            health_text = "HEALTHY" if health else "UNHEALTHY"
            health_style = "green" if health else "red"
            self.console.print(
                Panel(health_text, title="System Health", border_style=health_style)
            )

            # Show model status
            model_table = Table(title="Model Status")
            model_table.add_column("Model Type")
            model_table.add_column("Status")
            if hasattr(self.supervisor, "_model_cache"):
                for model_type in self.supervisor._model_cache:
                    model_table.add_row(model_type, "Connected")
            self.console.print(model_table)

            # Show agent status
            agent_table = Table(title="Agent Status")
            agent_table.add_column("Agent")
            agent_table.add_column("Load")
            agent_table.add_column("Avg Time")

            # Legacy agents
            for agent_name, agent_data in stats.get("legacy_agents", {}).items():
                agent_table.add_row(
                    agent_name,
                    f"{agent_data.get('current_load', 0) * 100:.1f}%",
                    f"{agent_data.get('performance', {}).get('average_response_time', 0):.2f}s",
                )

            # New LangGraph agents
            for agent_name, agent_data in stats.get("new_agents", {}).items():
                agent_table.add_row(
                    agent_name,
                    "0.0%",  # LangGraph agents don't use load metric
                    f"{agent_data.get('average_processing_time', 0):.2f}s",
                )

            self.console.print(agent_table)
        except Exception as e:
            self.console.print(f"[red]Status check failed: {e}[/red]")

    def do_agents(self, arg):
        """List all available agents and their capabilities"""
        stats = self.supervisor.get_performance_stats()

        table = Table(title="Agents")
        table.add_column("Name")
        table.add_column("Capabilities")
        table.add_column("Status")

        for agent_name, agent_data in stats.get("legacy_agents", {}).items():
            caps = ", ".join(agent_data.get("capabilities", {}).keys())
            status = "Active" if agent_data.get("current_load", 0) < 0.8 else "Busy"
            table.add_row(agent_name, caps, status)
        self.console.print(table)

    def do_tools(self, arg):
        """List all available tools"""
        if not hasattr(self.supervisor, "loaded_tools"):
            self.console.print("[yellow]Tools not initialized yet[/yellow]")
            return

        table = Table(title="Available Tools")
        table.add_column("Tool")
        table.add_column("Capabilities")

        for tool_name, tool in self.supervisor.loaded_tools.items():
            caps = getattr(tool, "capabilities", "Unknown")
            table.add_row(tool_name, str(caps))
        self.console.print(table)

    def do_last(self, arg):
        """Show details of the last response"""
        if not self.last_response:
            self.console.print("[yellow]No previous response available[/yellow]")
            return

        try:
            content = self.last_response
            if "messages" in self.last_response:
                content = (
                    self.last_response["messages"][-1].content
                    if hasattr(self.last_response["messages"][-1], "content")
                    else str(self.last_response["messages"][-1])
                )

            self.console.print(
                Panel(content, title="Last Response", border_style="blue")
            )
        except Exception as e:
            self.console.print(f"[red]Error displaying last response: {str(e)}[/red]")

    def do_config(self, arg):
        """Show current configuration"""
        config = {
            "Supervisor Model": getattr(
                self.supervisor, "supervisor_model", "qwq:32b-preview-q2_K"
            ),
            "Worker Model": getattr(
                self.supervisor, "worker_model", "mattw/spicyboros-7b:q3_K_M"
            ),
            "Max Workers": getattr(self.supervisor, "max_workers", 4),
            "Routing Threshold": getattr(self.supervisor, "routing_threshold", 0.7),
        }

        table = Table(title="Configuration")
        table.add_column("Parameter")
        table.add_column("Value")
        for key, value in config.items():
            table.add_row(key, str(value))
        self.console.print(table)

    def do_exit(self, arg):
        """Exit the CLI"""
        self.executor.shutdown(wait=False)
        session_duration = time.time() - self.session_start
        self.console.print(
            f"[green]Session duration: {session_duration:.1f} seconds[/green]"
        )
        return True

    def do_quit(self, arg):
        """Exit the CLI"""
        return self.do_exit(arg)

    def do_debug(self, arg):
        """Enhanced debugging commands: debug [routing|tools|agents|prompts]"""
        if not arg:
            self.console.print(
                "[yellow]Usage: debug [routing|tools|agents|prompts|env][/yellow]"
            )
            return

        if arg == "routing":
            self._debug_routing()
        elif arg == "tools":
            self._debug_tools()
        elif arg == "agents":
            self._debug_agents()
        elif arg == "prompts":
            self._debug_prompts()
        elif arg == "env":
            self._debug_environment()
        else:
            self.console.print(f"[red]Unknown debug target: {arg}[/red]")

    def _debug_routing(self):
        """Debug routing cache and decisions"""
        if hasattr(self.supervisor, "_routing_cache"):
            cache = self.supervisor._routing_cache
            table = Table(title="Routing Cache")
            table.add_column("Intent Hash", width=20)
            table.add_column("Target Agent", width=15)
            table.add_column("Timestamp", width=20)

            for cache_key, (agent, timestamp) in cache.items():
                table.add_row(
                    cache_key[:20] + "..." if len(cache_key) > 20 else cache_key,
                    agent,
                    time.strftime("%H:%M:%S", time.localtime(timestamp)),
                )
            self.console.print(table)
        else:
            self.console.print("[yellow]No routing cache available[/yellow]")

    def _debug_tools(self):
        """Debug tool registry and status"""
        if hasattr(self.supervisor, "tool_registry"):
            tools = self.supervisor.tool_registry.tools
            table = Table(title="Tool Registry Debug")
            table.add_column("Tool Name")
            table.add_column("Category")
            table.add_column("Priority")
            table.add_column("Enabled")
            table.add_column("Usage Count")
            table.add_column("Error Rate")

            for name, tool in tools.items():
                health = tool.get_health_status()
                table.add_row(
                    name,
                    (
                        getattr(tool, "category", "Unknown").value
                        if hasattr(getattr(tool, "category", None), "value")
                        else str(getattr(tool, "category", "Unknown"))
                    ),
                    str(getattr(tool, "priority", "Unknown")),
                    "ENABLED" if getattr(tool, "enabled", False) else "DISABLED",
                    str(health.get("usage_count", 0)),
                    f"{health.get('error_rate', 0):.1%}",
                )
            self.console.print(table)
        else:
            self.console.print("[yellow]Tool registry not available[/yellow]")

    def _debug_agents(self):
        """Debug agent registry and performance"""
        if hasattr(self.supervisor, "agent_registry"):
            agents = self.supervisor.agent_registry.agents
            table = Table(title="Agent Registry Debug")
            table.add_column("Agent Name")
            table.add_column("Version")
            table.add_column("Executions")
            table.add_column("Success Rate")
            table.add_column("Avg Time")
            table.add_column("Last Execution")

            for name, agent in agents.items():
                try:
                    metrics = (
                        agent.get_metrics() if hasattr(agent, "get_metrics") else {}
                    )
                    last_exec = metrics.get("last_execution")
                    last_exec_str = (
                        time.strftime("%H:%M:%S", time.localtime(last_exec))
                        if last_exec
                        else "Never"
                    )

                    table.add_row(
                        name,
                        getattr(agent, "version", "Unknown"),
                        str(metrics.get("executions", 0)),
                        f"{metrics.get('success_rate_percent', 0):.1f}%",
                        f"{metrics.get('average_execution_time', 0):.2f}s",
                        last_exec_str,
                    )
                except Exception as e:
                    table.add_row(name, "Error", str(e), "0%", "0s", "Never")
            self.console.print(table)
        else:
            self.console.print("[yellow]Agent registry not available[/yellow]")

    def _debug_prompts(self):
        """Debug prompt templates and schemas"""
        if hasattr(self.supervisor, "prompt_manager"):
            pm = self.supervisor.prompt_manager

            tree = Tree("[bold]Prompt Management System[/bold]")

            prompts_node = tree.add("[cyan]Prompts[/cyan]")
            for name in pm._prompts.keys():
                prompts_node.add(f"[green]{name}[/green]")

            schemas_node = tree.add("[cyan]Schemas[/cyan]")
            for name in pm._schemas.keys():
                schemas_node.add(f"[blue]{name}[/blue]")

            self.console.print(tree)
        else:
            self.console.print("[yellow]Prompt manager not available[/yellow]")

    def _debug_environment(self):
        """Debug environment variables and configuration"""
        table = Table(title="Environment Configuration")
        table.add_column("Variable")
        table.add_column("Status")
        table.add_column("Value Preview")

        env_vars = [
            "HOME_ASSISTANT_URL",
            "HOME_ASSISTANT_TOKEN",
            "PLEX_SERVER_URL",
            "PLEX_TOKEN",
            "BRAVE_API_KEY",
            "WORK_PC",
        ]

        for var in env_vars:
            value = os.environ.get(var, "")
            if value:
                # Show first 10 chars for security
                preview = value[:10] + "..." if len(value) > 10 else value
                status = "Set"
            else:
                preview = "Not set"
                status = "Missing"

            table.add_row(var, status, preview)

        self.console.print(table)

    def do_models(self, arg):
        """Show model preload status and GPU allocation"""
        if hasattr(self.supervisor, "model_preloader"):
            status = self.supervisor.model_preloader.get_preload_status()

            # Tesla P40 Models
            tesla_table = Table(
                title="Tesla P40 (Port 4000) - Supervisor Models", border_style="blue"
            )
            tesla_table.add_column("Model")
            tesla_table.add_column("Size")
            tesla_table.add_column("Purpose")

            tesla_models = {
                "mixtral:latest": ("26GB", "Primary supervisor model"),
                "dolphin-mistral:latest": ("4GB", "Alternative uncensored supervisor"),
                "mattw/spicyboros-7b:q3_K_M": ("3.3GB", "Fast uncensored alternative"),
                "llama3.3:70b-instruct-q2_K": ("26GB", "Large reasoning model"),
            }

            for model in status.get("tesla_p40_models", []):
                size, purpose = tesla_models.get(model, ("Unknown", "Unknown"))
                tesla_table.add_row(model, size, purpose)

            self.console.print(tesla_table)

            # RTX 3060 Models
            rtx_table = Table(
                title="RTX 3060 (Port 4001) - Worker Models", border_style="green"
            )
            rtx_table.add_column("Model")
            rtx_table.add_column("Size")
            rtx_table.add_column("Purpose")

            rtx_models = {
                "mattw/spicyboros-7b:q3_K_M": ("3.3GB", "Primary worker/chat"),
                "mistral-nemo:12b-instruct-2407-q4_K_M": (
                    "7.5GB",
                    "Advanced reasoning",
                ),
                "dolphin-mistral:latest": ("4.1GB", "Fast responses"),
                "deepseek-coder-v2:16b-lite-instruct-q5_K_M": (
                    "11GB",
                    "Code generation",
                ),
                "all-minilm:latest": ("45MB", "Text embeddings"),
            }

            for model in status.get("rtx_3060_models", []):
                size, purpose = rtx_models.get(model, ("Unknown", "Unknown"))
                rtx_table.add_row(model, size, purpose)

            self.console.print(rtx_table)

            # Summary
            summary = Panel(
                f"Total Models: {status['total_models']}\n"
                f"Tesla P40: {len(status['tesla_p40_models'])} supervisor models\n"
                f"RTX 3060: {len(status['rtx_3060_models'])} worker models\n"
                f"System Ready: {'Yes' if status['system_ready'] else 'No'}",
                title="GPU Model Allocation",
                border_style="cyan",
            )
            self.console.print(summary)
        else:
            self.console.print("[yellow]Model preloader not available[/yellow]")

    def do_ping(self, arg):
        """Test connectivity to services: ping [ollama|ha|plex|qdrant|mongo]"""
        if not arg:
            self.console.print(
                "[yellow]Usage: ping [ollama|ha|plex|qdrant|mongo|all][/yellow]"
            )
            return

        async def test_service(service_name):
            if service_name == "ollama" or arg == "all":
                try:
                    # Test Ollama connection
                    client = self.supervisor._get_model("supervisor", "supervisor")
                    models = client.list()
                    self.console.print(
                        f"[green]SUCCESS: Ollama Connected, {len(models.get('models', []))} models available[/green]"
                    )
                except Exception as e:
                    self.console.print(f"[red]ERROR: Ollama: {str(e)}[/red]"

            if service_name == "ha" or arg == "all":
                try:

                    ha_url = os.environ.get("HOME_ASSISTANT_URL")
                    ha_token = os.environ.get("HOME_ASSISTANT_TOKEN")
                    if ha_url and ha_token:
                        async with aiohttp.ClientSession() as session:
                            headers = {"Authorization": f"Bearer {ha_token}"}
                            async with session.get(
                                f"{ha_url}/api/", headers=headers, timeout=5
                            ) as resp:
                                if resp.status == 200:
                                    self.console.print(
                                        f"[green]SUCCESS: Home Assistant Connected to {ha_url}[/green]"
                                    )
                                else:
                                    self.console.print(
                                        f"[red]ERROR: Home Assistant HTTP {resp.status}[/red]"
                                    )
                    else:
                        self.console.print(
                            "[yellow]WARNING: Home Assistant Not configured[/yellow]"
                        )
                except Exception as e:
                    self.console.print(f"[red]ERROR: Home Assistant {str(e)}[/red]")

            if service_name == "plex" or arg == "all":
                try:
                    plex_url = os.environ.get("PLEX_SERVER_URL")
                    plex_token = os.environ.get("PLEX_TOKEN")
                    if plex_url and plex_token:

                        server = PlexServer(plex_url, plex_token, timeout=5)
                        sections = server.library.sections()
                        self.console.print(
                            f"[green]SUCCESS: Plex Connected, {len(sections)} libraries[/green]"
                        )
                    else:
                        self.console.print("[yellow]WARNING: Plex Not configured[/yellow]")
                except Exception as e:
                    self.console.print(f"[red]ERROR: Plex {str(e)}[/red]")

            if service_name == "qdrant" or arg == "all":
                try:
                    qdrant_url = os.environ.get("QDRANT_URL", "http://10.10.10.10:6333")
                    async with aiohttp.ClientSession() as session:
                        async with session.get(
                            f"{qdrant_url}/collections", timeout=5
                        ) as resp:
                            if resp.status == 200:
                                data = await resp.json()
                                self.console.print(
                                    f"[green]SUCCESS: Qdrant Connected to {qdrant_url}[/green]"
                                )
                            else:
                                self.console.print(
                                    f"[red]ERROR: Qdrant HTTP {resp.status}[/red]"
                                )
                except Exception as e:
                    self.console.print(f"[red]ERROR: Qdrant {str(e)}[/red]")

            if service_name == "mongo" or arg == "all":
                try:
                    mongo_uri = os.environ.get(
                        "MONGODB_URI",
                        "mongodb://technorocker:mongodb1@10.10.10.10:27017/",
                    )
                    client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
                    # Test connection
                    client.server_info()
                    dbs = client.list_database_names()
                    self.console.print(
                        f"[green]SUCCESS: MongoDB Connected, {len(dbs)} databases[/green]"
                    )
                except Exception as e:
                    self.console.print(f"[red]ERROR: MongoDB {str(e)}[/red]")

        # Run connectivity tests
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(test_service(arg))
        except Exception as e:
            self.console.print(f"[red]Ping failed: {str(e)}[/red]")
        finally:
            try:
                loop.close()
            except:
                pass

    def do_test(self, arg):
        """Test basic AI response without tools: test <query>"""
        if not arg:
            self.console.print("[red]Usage: test <query>[/red]")
            return

        async def test_basic_ai():
            try:
                self.console.print(f"[yellow]Testing basic AI response: {arg}[/yellow]")

                # Create simple test state
                test_state = {
                    "messages": [HumanMessage(content=arg)],
                    "context": {},
                    "user_preferences": {},
                    "routing_history": [],
                }

                # Get supervisor agent directly
                supervisor_agent = self.supervisor.legacy_registry.get_agent(
                    "supervisor"
                )
                if supervisor_agent:
                    result = supervisor_agent["function"](test_state)

                    # Display result
                    if "messages" in result:
                        last_msg = result["messages"][-1]
                        content = getattr(last_msg, "content", str(last_msg))
                        self.console.print(
                            Panel(
                                content, title="Basic AI Response", border_style="green"
                            )
                        )
                    else:
                        self.console.print(f"[yellow]Raw result: {result}[/yellow]")
                else:
                    self.console.print("[red]Supervisor agent not found[/red]")

            except Exception as e:
                self.console.print(f"[red]Test failed: {str(e)}[/red]")

                self.console.print(traceback.format_exc())

        # Run test
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(test_basic_ai())
        except Exception as e:
            self.console.print(f"[red]Test execution failed: {str(e)}[/red]")
        finally:
            try:
                loop.close()
            except:
                pass

    def do_trace(self, arg):
        """Trace execution of a query with detailed logging: trace <query>"""
        if not arg:
            self.console.print("[red]Usage: trace <query>[/red]")
            return

        # Enable detailed logging temporarily
        original_level = logging.getLogger().level
        logging.getLogger().setLevel(logging.DEBUG)

        # Capture logs
        log_handler = logging.StreamHandler()
        log_handler.setLevel(logging.DEBUG)
        formatter = logging.Formatter("%(name)s - %(levelname)s - %(message)s")
        log_handler.setFormatter(formatter)

        root_logger = logging.getLogger()
        root_logger.addHandler(log_handler)

        try:
            self.console.print(f"[yellow]Tracing execution of: {arg}[/yellow]")
            self.do_run(arg)
        finally:
            # Restore logging
            root_logger.removeHandler(log_handler)
            logging.getLogger().setLevel(original_level)

    def do_benchmark(self, arg):
        """Run benchmark tests: benchmark [quick|full]"""
        test_type = arg or "quick"

        if test_type == "quick":
            queries = [
                "What time is it?",
                "Turn on living room lights",
                "Play some music",
            ]
        elif test_type == "full":
            queries = [
                "What time is it?",
                "Turn on living room lights",
                "Turn off all lights",
                "Play Guardians of the Galaxy",
                "Set temperature to 72 degrees",
                "What's the weather like?",
                "Pause all media",
                "Show me system status",
            ]
        else:
            self.console.print("[red]Usage: benchmark [quick|full][/red]")
            return

        async def run_benchmark():
            results = []
            self.console.print(
                f"[yellow]Running {test_type} benchmark with {len(queries)} queries...[/yellow]"
            )

            for i, query in enumerate(queries, 1):
                self.console.print(f"[cyan]Test {i}/{len(queries)}: {query}[/cyan]")

                start_time = time.time()
                try:
                    result = await self.supervisor.run(query, timeout=30.0)
                    execution_time = time.time() - start_time
                    success = not result.get("timeout", False)
                    results.append(
                        {
                            "query": query,
                            "success": success,
                            "time": execution_time,
                            "sender": result.get("sender", "unknown"),
                        }
                    )
                except Exception as e:
                    execution_time = time.time() - start_time
                    results.append(
                        {
                            "query": query,
                            "success": False,
                            "time": execution_time,
                            "error": str(e),
                        }
                    )

            # Display results
            table = Table(title="Benchmark Results")
            table.add_column("Query")
            table.add_column("Status")
            table.add_column("Time")
            table.add_column("Handler")

            total_time = 0
            success_count = 0

            for result in results:
                status = "SUCCESS" if result["success"] else "FAILED"
                status_style = "green" if result["success"] else "red"

                table.add_row(
                    (
                        result["query"][:30] + "..."
                        if len(result["query"]) > 30
                        else result["query"]
                    ),
                    f"[{status_style}]{status}[/{status_style}]",
                    f"{result['time']:.2f}s",
                    result.get("sender", result.get("error", "error"))[:15],
                )

                total_time += result["time"]
                if result["success"]:
                    success_count += 1

            self.console.print(table)

            # Summary
            summary = Panel(
                f"Success Rate: {success_count}/{len(queries)} ({success_count/len(queries)*100:.1f}%)\n"
                f"Total Time: {total_time:.2f}s\n"
                f"Average Time: {total_time/len(queries):.2f}s",
                title="Benchmark Summary",
                border_style="blue",
            )
            self.console.print(summary)

        # Run benchmark
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                task = loop.create_task(run_benchmark())
                task.add_done_callback(lambda t: None)
            else:
                loop.run_until_complete(run_benchmark())
        except Exception as e:
            self.console.print(f"[red]Benchmark failed: {str(e)}[/red]")

    def do_help(self, arg):
        """Show help for commands"""
        super().do_help(arg)
        self.console.print("\n[bold]Available Commands:[/bold]")
        commands = [
            ("/status", "Show system health and status"),
            ("/models", "Show GPU model allocation and preload status"),
            ("/ping <service>", "Test connectivity (ollama|ha|plex|qdrant|mongo|all)"),
            ("/agents", "List all available agents"),
            ("/tools", "List available tools"),
            ("/test <query>", "Test basic AI response (bypass tools)"),
            ("/debug <target>", "Debug routing|tools|agents|prompts|env"),
            ("/trace <query>", "Trace query execution with detailed logs"),
            ("/benchmark [type]", "Run benchmark tests (quick|full)"),
            ("/last", "Show last response details"),
            ("/config", "Show current configuration"),
            ("/exit or /quit", "Exit the CLI"),
            ("<query>", "Execute a query (no prefix needed)"),
        ]
        for cmd, desc in commands:
            self.console.print(f"  [cyan]{cmd.ljust(18)}[/cyan] {desc}")

    def emptyline(self):
        pass


async def initialize_supervisor(console):
    """Initialize the OCTAVIA Supervisor with LangGraph architecture"""
    try:
        console.print("Initializing OCTAVIA Supervisor...")

        # Create supervisor
        supervisor = AISupervisor()

        # Initialize agent registry
        console.print("Loading agents...")
        await agent_registry.initialize()

        console.print(
            f"[green]SUCCESS: Supervisor ready with {len(agent_registry.agents)} agents[/green]"
        )
        console.print("[green]READY: LangGraph system ready for operation[/green]")
        return supervisor

    except Exception as e:
        console.print(f"[red]ERROR: Error initializing Supervisor: {str(e)}[/red]")
        raise


def main():
    """Main entry point"""
    console = Console()

    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        supervisor = loop.run_until_complete(initialize_supervisor(console))

        console.print("[green]System ready[/green]")
        AISupervisorCLI(supervisor).cmdloop()

    except Exception as e:
        console.print(f"[red]Fatal error: {str(e)}[/red]")
        return 1
    finally:
        loop.close()


if __name__ == "__main__":
    main()
