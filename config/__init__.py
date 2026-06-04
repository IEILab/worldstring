import yaml
import importlib.util


# Helper class to convert a dictionary to an object with attributes
class ConfigObject:
    def __init__(self, data):
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, ConfigObject(value))
            else:
                setattr(self, key, value)

# --- 1. Load Configuration from File ---
def load_config(path):
    """Loads a configuration from a .yaml or .py file."""
    if path.endswith('.py'):
        spec = importlib.util.spec_from_file_location(name="config_module", location=path)
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)
        # Assumes the config dictionary is named 'config' in the .py file
        return getattr(config_module, 'config', None)
    elif path.endswith('.yaml') or path.endswith('.yml'):
        with open(path, 'r') as f:
            # Use yaml.safe_load to correctly parse data types
            return yaml.safe_load(f)
    else:
        raise ValueError("Unsupported config file format. Please use .py or .yaml/.yml")