import subprocess
import os
import datetime

def acquire_memory_dump(output_dir="dumps"):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dump_path = os.path.join(output_dir, f"memdump_{timestamp}.raw")

    try:
        # Use WinPMEM (make sure it's placed in the same folder)
        result = subprocess.run(
            ["winpmem.exe", dump_path],
            capture_output=True,
            text=True,
            timeout=300
        )
        if result.returncode == 0:
            return dump_path
        else:
            raise Exception(result.stderr)
    except Exception as e:
        raise RuntimeError(f"Memory acquisition failed: {e}")
