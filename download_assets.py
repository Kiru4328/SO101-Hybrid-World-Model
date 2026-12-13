from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "assets" / "so101-tabletop-mujoco"

path = snapshot_download(
    repo_id="lerobot/so101-tabletop-mujoco",
    repo_type="model",
    revision="4684f500b94d07194f2c860314c4e27cb9349e8c",
    local_dir=str(DEST),
)
print(f"SO-101 MuJoCo assets downloaded to: {path}")
print(f"Scene file exists: {(DEST / 'so101_tabletop.xml').is_file()}")
print(f"Robot model exists: {(DEST / 'robotstudio_so101' / 'so101.xml').is_file()}")
