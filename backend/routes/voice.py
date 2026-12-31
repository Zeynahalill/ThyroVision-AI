
from fastapi import APIRouter
from pydantic import BaseModel
from threading import Lock

router = APIRouter(prefix="/voice", tags=["Voice Interface"])

command_lock = Lock()
pending_command = None


class VoiceCommand(BaseModel):
    command: str


SUPPORTED_COMMANDS = {
    "layer_explorer",
    "training_monitor",
    "model_comparison",
    "xai_explorer",
    "tensorboard",
}


@router.post("/command")
def receive_voice_command(payload: VoiceCommand):
    global pending_command

    if payload.command not in SUPPORTED_COMMANDS:
        return {
            "success": False,
            "message": "Unsupported voice command",
        }

    with command_lock:
        pending_command = payload.command

    return {
        "success": True,
        "command": payload.command,
        "message": "Voice command received",
    }


@router.get("/command/next")
def get_next_voice_command():
    global pending_command

    with command_lock:
        command = pending_command
        pending_command = None

    return {
        "command": command,
    }
