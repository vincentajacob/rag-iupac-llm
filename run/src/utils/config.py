import yaml
from pathlib import Path

def load_config(config_path=None):
    """Load config file - defaults to main config if no path provided"""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
    else:
        # Handle both relative and absolute paths
        if not Path(config_path).is_absolute():
            # Go up from scripts/src/utils to scripts, then to the config path
            config_path = Path(__file__).parent.parent.parent / config_path
    
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def load_config_hpc():
    """Load the HPC config file"""
    config_path = Path(__file__).parent.parent.parent / "config" / "config_hpc.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

