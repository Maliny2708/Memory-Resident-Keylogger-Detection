# === volatility_wrapper.py ===
import subprocess
import os

def run_volatility(memory_path, plugin, profile="Win7SP1x64"):
    output_file = f"{plugin}_output.txt"
    memory_path = f'"{memory_path}"'
    command = f'volatility-2.6.standalone.exe -f {memory_path} --profile={profile} {plugin}'
    try:
        with open(output_file, 'w') as f:
            subprocess.run(command, shell=True, stdout=f, stderr=subprocess.STDOUT)
    except Exception as e:
        return [], f"[Volatility Error] {e}"
    if not os.path.exists(output_file):
        return [], f"[Volatility Error] Output file not found for plugin {plugin}"
    with open(output_file, 'r') as f:
        lines = f.readlines()
    parsed = [len(line.strip().split()) for line in lines if line.strip()]
    sample_output = "".join(lines[-10:])
    return parsed, sample_output

def detect_profile(memory_path):
    output_file = "profile_output.txt"
    memory_path = f'"{memory_path}"'
    command = f'volatility-2.6.standalone.exe -f {memory_path} imageinfo'
    try:
        with open(output_file, 'w') as f:
            subprocess.run(command, shell=True, stdout=f, stderr=subprocess.STDOUT)
        with open(output_file, 'r') as f:
            lines = f.readlines()
        for line in lines:
            if "Suggested Profile(s)" in line:
                profiles = line.split(":")[1].strip().split(",")
                return profiles[0].strip()
    except Exception as e:
        pass
    return "Win7SP1x64"  # fallback to default if detection fails
