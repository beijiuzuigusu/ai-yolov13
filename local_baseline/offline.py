"""Local paths and offline settings for the COCO subset experiment."""
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".local-config"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".local-cache" / "matplotlib"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".local-cache" / "torch"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.path.insert(0, str(ROOT / "repos" / "yolov13"))


def configure_local_only():
    """Disable remote integrations before import and reject Python socket traffic."""
    config_dir = Path(os.environ["YOLO_CONFIG_DIR"])
    settings_file = config_dir / "settings.json"
    config_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(settings_file.read_text(encoding="utf-8")) if settings_file.exists() else {
        "settings_version": "0.0.6",
        "datasets_dir": str(ROOT / "datasets"),
        "weights_dir": str(ROOT / "weights"),
        "runs_dir": str(ROOT / "runs"),
        "uuid": "local-baseline-only", "api_key": "", "openai_api_key": "",
    }
    for key in ("sync", "clearml", "comet", "dvc", "hub", "mlflow", "neptune",
                "raytune", "tensorboard", "wandb", "vscode_msg"):
        config[key] = False
    settings_file.write_text(json.dumps(config, indent=2), encoding="utf-8")

    def reject_network(event, audit_args):
        if event in {"socket.connect", "socket.connect_ex", "socket.getaddrinfo",
                     "socket.gethostbyname", "socket.gethostbyaddr", "socket.sendto"}:
            raise OSError("Offline baseline: outbound Python networking is disabled")

    sys.addaudithook(reject_network)
