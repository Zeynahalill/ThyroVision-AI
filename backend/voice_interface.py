
import gradio as gr
from faster_whisper import WhisperModel
from pathlib import Path
import threading
import urllib.request
import json

# ==========================================
# Configuration
# ==========================================

MODEL_SIZE = "base"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"

whisper_model = None
model_lock = threading.Lock()


# ==========================================
# Load Whisper Model
# ==========================================

def get_whisper_model():
    global whisper_model

    with model_lock:
        if whisper_model is None:
            whisper_model = WhisperModel(
                MODEL_SIZE,
                device=DEVICE,
                compute_type=COMPUTE_TYPE,
            )

    return whisper_model


# ==========================================
# Voice Command Recognition
# ==========================================


import re
from difflib import SequenceMatcher


def detect_command(text):
    normalized = re.sub(
        r"[^a-z0-9\s]",
        "",
        text.lower()
    ).strip()

    commands = {
        "layer_explorer": [
            "layer explorer",
            "layer exploder",
            "show layers",
            "show me the layer explorer",
            "feature maps",
            "layers",
        ],
        "training_monitor": [
            "training monitor",
            "training history",
            "training metrics",
        ],
        "model_comparison": [
            "compare models",
            "model comparison",
            "comparison",
        ],
        "xai_explorer": [
            "xai",
            "explainability",
            "grad cam",
            "gradcam",
        ],
        "tensorboard": [
            "tensorboard",
            "training graphs",
            "event logs",
        ],
    }

    for command, keywords in commands.items():
        for keyword in keywords:
            if keyword in normalized:
                return command

            similarity = SequenceMatcher(
                None,
                normalized,
                keyword
            ).ratio()

            if similarity >= 0.82:
                return command

    return "unknown"



# ==========================================
# Speech To Text
# ==========================================

def process_audio(audio_path):
    if not audio_path:
        return (
            "No audio received.",
            "Please record your voice using the microphone.",
        )

    try:
        audio_file = Path(audio_path)

        if not audio_file.exists():
            return "Audio file not found.", "Please record again."

        model = get_whisper_model()

        segments, info = model.transcribe(
            str(audio_file),
            beam_size=5,
        )

        transcript = " ".join(
            segment.text.strip()
            for segment in segments
        ).strip()

        if not transcript:
            return (
                "No speech detected.",
                "Please try recording again.",
            )


        command = detect_command(transcript)

        if command == "unknown":
            response = (
                "Command not recognized. "
                "Try: Layer Explorer, Training Monitor, "
                "Model Comparison, XAI Explorer, or TensorBoard."
            )
        else:
            try:
                payload = json.dumps({
                    "command": command
                }).encode("utf-8")

                request = urllib.request.Request(
                    "http://127.0.0.1:8000/voice/command",
                    data=payload,
                    headers={
                        "Content-Type": "application/json"
                    },
                    method="POST",
                )

                with urllib.request.urlopen(
                    request, timeout=5
                ) as result:
                    api_result = json.loads(
                        result.read().decode("utf-8")
                    )

                if api_result.get("success"):
                    response = (
                        f"Recognized command: {command}\n"
                        "Command successfully sent to ThyroVision AI."
                    )
                else:
                    response = (
                        "The backend rejected this command."
                    )

            except Exception as error:
                response = (
                    f"Recognized command: {command}\n"
                    f"Could not connect to backend: {error}"
                )

        return transcript, response

    except Exception as error:
        return (
            "Speech recognition failed.",
            f"Error: {str(error)}",
        )



# ==========================================
# Gradio Interface
# ==========================================

with gr.Blocks(
    title="ThyroVision AI - Voice Interface",
    theme=gr.themes.Soft(),
) as demo:

    gr.Markdown(
        """
        # ThyroVision AI
        ## Voice Interface

        Use your microphone to interact with the research dashboard.
        """
    )

    with gr.Row():
        audio_input = gr.Audio(
            sources=["microphone"],
            type="filepath",
            label="Record Your Voice",
        )

    process_button = gr.Button(
        "Recognize Voice Command",
        variant="primary",
    )

    transcript_output = gr.Textbox(
        label="Speech-to-Text Result",
        lines=3,
    )

    command_output = gr.Textbox(
        label="Command Recognition",
        lines=4,
    )

    process_button.click(
        fn=process_audio,
        inputs=audio_input,
        outputs=[
            transcript_output,
            command_output,
        ],
    )

    gr.Markdown(
        """
        **Supported commands:**
        - Layer Explorer
        - Training Monitor
        - Model Comparison
        - XAI Explorer
        - TensorBoard

        *This is a research prototype. Voice commands are recognized
        and classified, but do not yet control dashboard navigation.*
        """
    )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
    )
