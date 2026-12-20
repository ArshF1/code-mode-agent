
import streamlit as st
import requests
import json


st.set_page_config(
    page_title="AI Assistant",
    page_icon="🤖",
    layout="wide"
)


# ---------------- Session state ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------- Sidebar ----------------

with st.sidebar:
    st.title("⚙️ Settings")

    api_url = st.text_input(
        "API Endpoint",
        value="http://192.168.1.12:8000/chat"
    )

    stream_enabled = st.toggle(
        "Enable Streaming",
        value=True
    )

    st.caption(f"Stream: {stream_enabled}")

    extra_payload = st.text_area(
        "Additional JSON payload",
        value="{}",
        height=100
    )

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ---------------- Helper functions ----------------

def to_text(value):

    if value is None:
        return ""

    if isinstance(value, str):
        return value

    return json.dumps(
        value,
        ensure_ascii=False,
        default=str
    )


def normalize_events(data):
    """Convert API responses into events."""

    if isinstance(data, list):

        for item in data:
            yield from normalize_events(item)

    elif isinstance(data, dict):

        if "type" in data:
            yield data

        elif "events" in data:
            yield from normalize_events(data["events"])

        else:
            yield {
                "type": "token",
                "content": data.get(
                    "response",
                    data.get("content", data)
                )
            }

    else:

        yield {
            "type": "token",
            "content": data
        }


def get_event_content(event):
    """Extract content from an API event."""

    return event.get(
        "content",
        event.get(
            "data",
            event.get("message", event)
        )
    )


def get_tool_name(event, content, number):
    """Extract the actual tool name."""

    tool_name = event.get("name")

    if not tool_name and isinstance(content, dict):
        tool_name = content.get("name")

    return tool_name or f"Tool call {number}"


def render_content(content):
    """Render structured or plain-text content."""

    if isinstance(content, (dict, list)):
        st.json(content)
    else:
        st.markdown(to_text(content))


# ---------------- API client ----------------

def chat_api(prompt, stream, extra):

    payload = {
        **extra,
        "system_prompt": "Your name is Maya",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": stream
    }

    headers = {
        "Content-Type": "application/json",
        "Accept": (
            "application/x-ndjson"
            if stream
            else "application/json"
        )
    }

    with requests.post(
        api_url,
        json=payload,
        headers=headers,
        stream=stream,
        timeout=(10, 120)
    ) as response:

        response.raise_for_status()

        if stream:

            for line in response.iter_lines(
                chunk_size=1
            ):

                if not line:
                    continue

                event = json.loads(
                    line.decode("utf-8")
                )

                yield from normalize_events(event)

        else:

            data = response.json()
            yield from normalize_events(data)


# ---------------- Render history blocks ----------------

def render_block(block):

    block_type = block["type"]
    content = block.get("content")

    # -------- Thinking --------

    if block_type == "thinking":

        with st.expander(
            f"💭 Thinking {block['number']}",
            expanded=False
        ):
            st.markdown(to_text(content))

    # -------- Tool --------

    elif block_type == "tool":

        tool_name = get_tool_name(
            block,
            content,
            block.get("number", 1)
        )

        with st.expander(
            f"🔧 {tool_name}",
            expanded=False
        ):
            render_content(content)

    # -------- Token --------

    elif block_type == "token":

        st.markdown(to_text(content))

    # -------- Error --------

    elif block_type == "error":

        st.error(to_text(content))

    # -------- Done --------

    elif block_type == "done":

        if content:
            with st.expander(
                "Response metadata",
                expanded=False
            ):
                render_content(content)


# ---------------- Chat history ----------------

st.title("🤖 AI Assistant")

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(message["content"])

        elif "blocks" in message:

            for block in message["blocks"]:
                render_block(block)

        else:

            # Backward compatibility with old chat history

            if message.get("thinking"):
                with st.expander("💭 Thinking"):
                    st.markdown(message["thinking"])

            if message.get("tools"):

                for number, tool in enumerate(
                    message["tools"], start=1
                ):

                    tool_name = get_tool_name(
                        {},
                        tool,
                        number
                    )

                    with st.expander(
                        f"🔧 {tool_name}",
                        expanded=False
                    ):
                        render_content(tool)

            if message.get("content"):
                st.markdown(message["content"])

            if message.get("error"):
                st.error(message["error"])


# ---------------- Chat input ----------------

if prompt := st.chat_input("Ask anything..."):

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        # Ordered response blocks
        blocks = []

        # Currently active block
        active_block = None
        active_placeholder = None
        active_expander = None

        # Counters
        thinking_count = 0
        tool_count = 0

        # Stream state
        events = None
        error_message = None
        completed = False

        # -------- Finalize active block --------

        def finalize_active_block():

            if active_block is None:
                return

            # Remove streaming cursor
            if active_block["type"] == "token":

                if active_placeholder is not None:

                    active_placeholder.markdown(
                        active_block["content"]
                    )

            # Collapse completed thinking section
            elif active_block["type"] == "thinking":

                if active_expander is not None:

                    with active_expander.container():

                        with st.expander(
                            f"💭 Thinking "
                            f"{active_block['number']}",
                            expanded=False
                        ):

                            st.markdown(
                                active_block["content"]
                            )

        try:

            extra = json.loads(extra_payload)

            if not isinstance(extra, dict):

                raise ValueError(
                    "Additional payload must be a JSON object"
                )

            events = chat_api(
                prompt,
                stream_enabled,
                extra
            )

            for event in events:

                event_type = event.get("type")
                content = get_event_content(event)

                # -------- Thinking --------

                if event_type == "thinking":

                    # Create a new thinking phase when
                    # the previous block is not thinking.

                    if (
                        active_block is None
                        or active_block["type"] != "thinking"
                    ):

                        finalize_active_block()

                        thinking_count += 1

                        active_block = {
                            "type": "thinking",
                            "number": thinking_count,
                            "content": ""
                        }

                        blocks.append(active_block)

                        active_expander = st.empty()

                        with active_expander.container():

                            with st.expander(
                                f"💭 Thinking {thinking_count}",
                                expanded=False
                            ):

                                active_placeholder = st.empty()

                    # Append incremental thinking chunks

                    active_block["content"] += to_text(content)

                    active_placeholder.markdown(
                        active_block["content"]
                    )

                # -------- Tool --------

                elif event_type == "tool":

                    finalize_active_block()

                    tool_count += 1

                    # Extract actual tool name

                    tool_name = get_tool_name(
                        event,
                        content,
                        tool_count
                    )

                    tool_block = {
                        "type": "tool",
                        "number": tool_count,
                        "name": tool_name,
                        "content": content
                    }

                    blocks.append(tool_block)

                    # Display tool name instead of number

                    with st.expander(
                        f"🔧 {tool_name}",
                        expanded=False
                    ):

                        render_content(content)

                    # Reset active block so the next
                    # thinking event creates a new phase.

                    active_block = None
                    active_placeholder = None
                    active_expander = None

                # -------- Token --------

                elif event_type == "token":

                    # Create a new response block if the
                    # previous block was thinking or tool.

                    if (
                        active_block is None
                        or active_block["type"] != "token"
                    ):

                        finalize_active_block()

                        active_block = {
                            "type": "token",
                            "content": ""
                        }

                        blocks.append(active_block)

                        active_placeholder = st.empty()
                        active_expander = None

                    # Append incremental response tokens

                    active_block["content"] += to_text(content)

                    active_placeholder.markdown(
                        active_block["content"]
                        + (" ▌" if stream_enabled else "")
                    )

                # -------- Error --------

                elif event_type == "error":

                    error_message = (
                        to_text(content)
                        or "An unknown API error occurred."
                    )

                    break

                # -------- Done --------

                elif event_type == "done":

                    finalize_active_block()

                    active_block = None
                    active_placeholder = None
                    active_expander = None

                    completed = True

                    # Extract optional metadata

                    metadata = event.get(
                        "metadata",
                        event.get(
                            "content",
                            event.get("data")
                        )
                    )

                    # Support top-level metadata fields

                    if metadata is None:

                        metadata = {
                            key: value
                            for key, value in event.items()
                            if key != "type"
                        }

                    if metadata:

                        metadata_block = {
                            "type": "done",
                            "content": metadata
                        }

                        blocks.append(metadata_block)

                        with st.expander(
                            "Response metadata",
                            expanded=False
                        ):

                            render_content(metadata)

                    break

                # -------- Unknown event --------

                else:

                    st.warning(
                        f"Unknown event: {event_type}"
                    )

            # Detect unexpected stream termination

            if (
                stream_enabled
                and not completed
                and error_message is None
            ):

                error_message = (
                    "Stream ended without a done event."
                )

        except requests.exceptions.Timeout:

            error_message = "Request timed out."

        except requests.exceptions.ConnectionError:

            error_message = "Unable to connect to the API."

        except requests.exceptions.HTTPError as e:

            error_message = f"HTTP error: {e}"

        except Exception as e:

            error_message = str(e)

        finally:

            # Close generator and HTTP connection

            if events is not None:
                events.close()

            # Remove cursor or collapse thinking

            finalize_active_block()

            # Display and store errors

            if error_message:

                st.error(error_message)

                blocks.append({
                    "type": "error",
                    "content": error_message
                })

            # Save assistant blocks in chronological order

            st.session_state.messages.append({
                "role": "assistant",
                "blocks": blocks
            })
