import asyncio
import json
import uuid
import codecs

from ollama import AsyncClient
from microsandbox import (
    Sandbox,
    Network,
    Stdin,
    ExecEventType,
)


# ================= CONFIGURATION =================

MODEL = "bonsai-2"
# MODEL = "gemma4:e2b-nvfp4"
OLLAMA_HOST = "http://localhost:11434"

SANDBOX_NAME = f"bonsai-{uuid.uuid4().hex[:8]}"
SANDBOX_IMAGE = "python:3.12"
SANDBOX_MEMORY = 1024
SANDBOX_CPUS = 2

IDLE_TIMEOUT = 300
COMMAND_TIMEOUT = 60
TERMINAL_TIMEOUT = 600

MAX_TOOL_CALLS = 50
MAX_OUTPUT_LENGTH = 15000

TERMINAL_WAIT = 0.7
KEEP_ALIVE = "5m"

client = AsyncClient(host=OLLAMA_HOST)


# ================= SYSTEM PROMPT =================

SYSTEM_PROMPT = """
You are an autonomous AI coding agent with access
to an isolated Linux microVM.

You have five tools:

1. shell(command)
   Execute non-interactive shell commands.
   Use for creating files, reading files, editing,
   compilation, testing and computations.

2. terminal_start(command)
   Start an interactive terminal process.
   Returns initial output and process status.

3. terminal_send(text)
   Send keyboard input to the running process.
   Include a newline (\\n) to press Enter.
   Returns new terminal output and process status.

4. terminal_read()
   Read new terminal output without sending input.
   Use when a process is still producing output.

5. terminal_stop()
   Terminate the current interactive process.

IMPORTANT INSTRUCTIONS:

- You control the interactive terminal yourself.
- Do not ask the human to type into the terminal.
- Read terminal output and decide what input to send.
- For programs using input(), use terminal_start
  instead of shell.
- If a game asks for a guess, send a guess using
  terminal_send, then inspect the returned output.
- Continue interacting until the task is complete.
- To press Enter, include a newline in terminal_send.
- You can start /bin/sh -i for a persistent shell.
- A running terminal persists between tool calls
  and subsequent user queries.
- Only one interactive terminal can run at a time.
- If the terminal is already running, use
  terminal_send or terminal_read.
- If no output appears immediately, use terminal_read.
- Avoid repeatedly polling without making progress.
- Never fabricate command outputs or execution results.
- Verify your work before reporting success.
- Files persist while the sandbox exists.
- The sandbox may be removed after inactivity.
- Never attempt to escape the sandbox.
- Answer ordinary questions directly without tools.

All commands run inside the isolated microVM.
The environment has Python installed.
"""


# ================= SANDBOX =================

async def get_sandbox():

    return await Sandbox.connect_or_create(
        name=SANDBOX_NAME,
        image=SANDBOX_IMAGE,
        memory=SANDBOX_MEMORY,
        cpus=SANDBOX_CPUS,
        detached=True,
        ephemeral=True,
        idle_timeout=IDLE_TIMEOUT,
        network=Network.none(),
    )


def truncate(text):

    if len(text) > MAX_OUTPUT_LENGTH:
        return (
            text[:MAX_OUTPUT_LENGTH]
            + "\n[Output truncated]"
        )

    return text


def serialize(data):

    return json.dumps(
        data,
        ensure_ascii=False,
        default=str,
    )


# ================= NON-INTERACTIVE SHELL =================

async def shell(command: str):

    print(f"\n[Shell] $ {command}", flush=True)

    try:

        sandbox = await get_sandbox()

        result = await sandbox.exec(
            "/bin/sh",
            ["-c", command],
            timeout=COMMAND_TIMEOUT,
        )

        stdout = truncate(result.stdout_text)
        stderr = truncate(result.stderr_text)
        result_exit_code = result.exit_code

        if stdout:
            print(stdout, flush=True)

        if stderr:
            print(f"[stderr]\n{stderr}", flush=True)

        print(
            f"[Exit code: {result_exit_code}]",
            flush=True,
        )

        return {
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": result_exit_code,
        }

    except Exception as exc:

        return {
            "error": str(exc),
        }


# ================= INTERACTIVE TERMINAL =================

class InteractiveTerminal:

    def __init__(self):

        self.handle = None
        self.stdin = None
        self.sandbox = None
        self.reader_task = None

        self.output = ""
        self.running = False
        self.exit_code = None

        self.output_event = asyncio.Event()


    def _append_output(self, text):

        self.output += text

        # Prevent unlimited memory consumption.
        self.output = self.output[-MAX_OUTPUT_LENGTH:]

        self.output_event.set()


    async def _reader(self):

        decoder = codecs.getincrementaldecoder(
            "utf-8"
        )(errors="replace")

        try:

            async for event in self.handle:

                event_type = event.event_type

                if event_type in (
                    ExecEventType.STDOUT,
                    ExecEventType.STDERR,
                ):

                    data = decoder.decode(event.data)

                    self._append_output(data)

                elif event_type == ExecEventType.EXITED:

                    # Streaming exit events expose code.
                    # Normal exec results expose exit_code.
                    self.exit_code = event.code
                    break

                elif getattr(
                    event_type, "name", ""
                ) == "FAILED":

                    self._append_output(
                        f"\n[Process failed: {event}]"
                    )

                    break

                elif getattr(
                    event_type, "name", ""
                ) == "STDIN_ERROR":

                    self._append_output(
                        f"\n[Stdin error: {event}]"
                    )

        except asyncio.CancelledError:

            raise

        except Exception as exc:

            self._append_output(
                f"\n[Terminal error: {exc}]"
            )

        finally:

            remaining = decoder.decode(
                b"",
                final=True,
            )

            if remaining:
                self._append_output(remaining)

            self.running = False
            self.output_event.set()


    async def _wait_for_output(self):

        if not self.output and self.running:

            try:

                await asyncio.wait_for(
                    self.output_event.wait(),
                    timeout=TERMINAL_WAIT,
                )

            except asyncio.TimeoutError:

                pass

        # Allow additional output chunks to arrive.
        if self.running:
            await asyncio.sleep(0.2)


    async def start(self, command):

        if self.running:

            return {
                "error": (
                    "A terminal is already running. "
                    "Use terminal_send or terminal_stop."
                ),
                "running": True,
            }

        if self.reader_task is not None:

            await asyncio.gather(
                self.reader_task,
                return_exceptions=True,
            )

        self.output = ""
        self.exit_code = None
        self.output_event.clear()

        print(
            f"\n[Terminal Start] $ {command}",
            flush=True,
        )

        try:

            self.sandbox = await get_sandbox()

            self.handle = await self.sandbox.exec_stream(
                "/bin/sh",
                ["-c", command],
                stdin=Stdin.pipe(),
                tty=True,
                timeout=TERMINAL_TIMEOUT,
            )

            self.stdin = self.handle.take_stdin()

            if self.stdin is None:

                await self.handle.kill()

                return {
                    "error": "Could not open terminal stdin."
                }

            self.running = True

            self.reader_task = asyncio.create_task(
                self._reader()
            )

            return await self.read()

        except Exception as exc:

            self.running = False

            return {
                "error": str(exc),
                "running": False,
            }


    async def send(self, text):

        if not self.running or self.stdin is None:

            return {
                "error": "No interactive terminal is running.",
                "running": False,
            }

        print(
            f"\n[Terminal Send] {text!r}",
            flush=True,
        )

        try:

            await self.stdin.write(
                text.encode("utf-8")
            )

            return await self.read()

        except Exception as exc:

            return {
                "error": str(exc),
                "running": self.running,
            }


    async def read(self):

        await self._wait_for_output()

        output = self.output

        self.output = ""
        self.output_event.clear()

        if output:

            # repr prevents raw terminal escape sequences
            # from being executed by the host terminal.
            print(
                f"[Terminal Output] {output!r}",
                flush=True,
            )

        if not self.running:

            print(
                f"[Terminal exited: {self.exit_code}]",
                flush=True,
            )
        print({
            "output": output,
            "running": self.running,
            "exit_code": self.exit_code,
        })
        return {
            "output": output,
            "running": self.running,
            "exit_code": self.exit_code,
        }


    async def stop(self):

        print("\n[Terminal Stop]", flush=True)

        try:

            if self.running and self.handle:

                await self.handle.kill()

            if self.reader_task:

                try:

                    await asyncio.wait_for(
                        asyncio.shield(self.reader_task),
                        timeout=5,
                    )

                except asyncio.TimeoutError:

                    self.reader_task.cancel()

                    await asyncio.gather(
                        self.reader_task,
                        return_exceptions=True,
                    )

            self.running = False

            result = await self.read()

            self.stdin = None
            self.handle = None
            self.reader_task = None

            return result

        except Exception as exc:

            return {
                "error": str(exc),
                "running": self.running,
            }


# One persistent terminal for the entire conversation.
terminal = InteractiveTerminal()


# ================= TERMINAL TOOLS =================

async def terminal_start(command: str):

    return await terminal.start(command)


async def terminal_send(text: str):
    # Automatically press Enter.
    if not text.endswith("\n"):
        text += "\n"

    return await terminal.send(text)


async def terminal_read():

    return await terminal.read()


async def terminal_stop():

    return await terminal.stop()


# ================= OLLAMA TOOL SCHEMAS =================

def make_tool(name, description, properties=None):

    properties = properties or {}

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties.keys()),
            },
        },
    }


TOOLS = [

    make_tool(
        "shell",
        (
            "Execute a non-interactive Linux shell command. "
            "Use for files, scripts, testing and computation. "
            "Do not use for programs requiring live input."
        ),
        {
            "command": {
                "type": "string",
                "description": "Shell command to execute.",
            },
        },
    ),

    make_tool(
        "terminal_start",
        (
            "Start an interactive terminal process. "
            "The model controls its keyboard input. "
            "Use for interactive games, Python input(), "
            "REPLs and persistent shells. "
            "Returns initial output and running status."
        ),
        {
            "command": {
                "type": "string",
                "description": "Interactive command to start.",
            },
        },
    ),

    make_tool(
        "terminal_send",
        (
            "Send input to the running interactive terminal. "
            "Include a newline character to press Enter. "
            "Returns new output and running status."
        ),
        {
            "text": {
                "type": "string",
                "description": (
                    "Text to type into the terminal, "
                    "including newline when needed."
                ),
            },
        },
    ),

    make_tool(
        "terminal_read",
        (
            "Read newly available output from the "
            "interactive terminal without sending input."
        ),
    ),

    make_tool(
        "terminal_stop",
        "Terminate the currently running interactive terminal.",
    ),

]


TOOL_FUNCTIONS = {
    "shell": shell,
    "terminal_start": terminal_start,
    "terminal_send": terminal_send,
    "terminal_read": terminal_read,
    "terminal_stop": terminal_stop,
}


# ================= TOOL DISPATCHER =================

async def execute_tool(name, arguments):

    function = TOOL_FUNCTIONS.get(name)

    if function is None:

        return serialize({
            "error": f"Unknown tool: {name}"
        })

    try:

        result = await function(**arguments)

        return serialize(result)

    except Exception as exc:

        return serialize({
            "error": str(exc),
        })


# ================= AGENT LOOP =================


async def run_agent(messages):

    tool_count = 0

    while True:

        tools_available = tool_count < MAX_TOOL_CALLS

        stream = await client.chat(
            model=MODEL,
            messages=messages,
            tools=TOOLS if tools_available else [],
            keep_alive=KEEP_ALIVE,
            stream=True,
            options={
                "temperature": 0.2,
            },
        )

        content = ""
        thinking = ""
        tool_calls = []
        display_section = None
        final_chunk = None

        async for chunk in stream:

            message = chunk.message

            # Stream thinking, if supported by the model.
            if message.thinking:

                if display_section != "thinking":
                    print("\n[Thinking] ", end="", flush=True)
                    display_section = "thinking"

                thinking += message.thinking

                print(
                    message.thinking,
                    end="",
                    flush=True,
                )

            # Stream normal text.
            if message.content:

                if display_section != "content":
                    print("\nBonsai: ", end="", flush=True)
                    display_section = "content"

                content += message.content

                print(
                    message.content,
                    end="",
                    flush=True,
                )

            # Stream structured tool calls.
            if message.tool_calls:

                for call in message.tool_calls:

                    tool_calls.append(call)

                    print(
                        f"\n[Incoming Tool: {call.function.name}]",
                        flush=True,
                    )

                    print(
                        serialize(call.function.arguments),
                        flush=True,
                    )

                display_section = None

            # Capture final token usage statistics.
            if chunk.done:
                final_chunk = chunk

        print(flush=True)

        if final_chunk is None:
            raise RuntimeError(
                "Ollama stream ended without a final chunk."
            )

        # Reconstruct the complete assistant message.
        assistant_message = {
            "role": "assistant",
            "content": content,
        }

        if thinking:
            assistant_message["thinking"] = thinking

        if tool_calls:
            assistant_message["tool_calls"] = tool_calls

        # Preserve conversation history.
        messages.append(assistant_message)

        # Display token usage.
        print(
            f"\nInput tokens: {final_chunk.prompt_eval_count}"
            f"\nOutput tokens: {final_chunk.eval_count}",
            flush=True,
        )

        # No tools requested.
        if not tool_calls:
            return

        # Execute tools after the stream finishes.
        for call in tool_calls:

            name = call.function.name
            arguments = call.function.arguments

            if tool_count >= MAX_TOOL_CALLS:

                result = serialize({
                    "error": "Tool call limit reached."
                })

            else:

                print(
                    f"\n[Tool Call: {name}]",
                    flush=True,
                )

                result = await execute_tool(
                    name,
                    arguments,
                )

                tool_count += 1

            # Feed tool results back into Ollama.
            messages.append({
                "role": "tool",
                "tool_name": name,
                "content": result,
            })

        if not tools_available:

            print(
                "\n[Maximum tool calls reached]",
                flush=True,
            )

            return



# ================= CLEANUP =================

async def cleanup():

    if terminal.running or terminal.reader_task:

        try:

            await terminal.stop()

        except Exception as exc:

            print(
                f"[Terminal cleanup error: {exc}]"
            )

    try:

        sandbox = await Sandbox.get(SANDBOX_NAME)

        await sandbox.stop()

        print("[Sandbox stopped]")

    except Exception as exc:

        print(
            "[Sandbox cleanup skipped or failed: "
            f"{exc}]"
        )


# ================= CLI HELP =================

def print_help():

    print("""
Available commands:

/help   - Show available commands
/status - Show interactive terminal status
/stop   - Stop the interactive terminal
/reset  - Clear conversation history
/exit   - Exit and clean up the sandbox

All other input is sent to Bonsai-2.

The model controls the sandbox terminal itself.
""")


# ================= MAIN CONVERSATION LOOP =================

async def main():

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]

    print("=" * 60)
    print("      BONSAI-2 AUTONOMOUS TERMINAL AGENT")
    print("=" * 60)

    print(f"Model           : {MODEL}")
    print(f"Sandbox         : {SANDBOX_NAME}")
    print(f"Image           : {SANDBOX_IMAGE}")
    print(f"Memory          : {SANDBOX_MEMORY} MB")
    print(f"CPUs            : {SANDBOX_CPUS}")
    print(f"Idle timeout    : {IDLE_TIMEOUT}s")
    print(f"Command timeout : {COMMAND_TIMEOUT}s")
    print(f"Terminal timeout: {TERMINAL_TIMEOUT}s")
    print(f"Max tool calls  : {MAX_TOOL_CALLS}")
    print("Network         : Disabled")
    print("Terminal control: Autonomous (LLM)")

    print("=" * 60)

    print_help()

    try:

        while True:

            user_input = (
                await asyncio.to_thread(
                    input,
                    "\nYou: ",
                )
            ).strip()

            if not user_input:

                continue

            command = user_input.lower()

            if command == "/exit":

                break

            if command == "/help":

                print_help()

                continue

            if command == "/status":

                print(
                    serialize({
                        "sandbox": SANDBOX_NAME,
                        "terminal_running": terminal.running,
                        "exit_code": terminal.exit_code,
                        "buffered_output": len(terminal.output),
                    })
                )

                continue

            if command == "/stop":

                result = await terminal.stop()

                print(serialize(result))

                messages.append({
                    "role": "user",
                    "content": (
                        "[The user manually stopped "
                        "the interactive terminal.]"
                    ),
                })

                continue

            if command == "/reset":

                if terminal.running:

                    await terminal.stop()

                messages = [
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    }
                ]

                print("[Conversation history cleared]")
                print("[Sandbox filesystem unchanged]")

                continue

            history_length = len(messages)

            messages.append({
                "role": "user",
                "content": user_input,
            })

            try:

                await run_agent(messages)

            except Exception as exc:

                print(f"\n[Agent error] {exc}")

                del messages[history_length:]

    except (KeyboardInterrupt, EOFError):

        print("\n[Interrupted]")

    finally:

        print("\nCleaning up...")

        await cleanup()

        print("Goodbye!")


if __name__ == "__main__":

    asyncio.run(main())
