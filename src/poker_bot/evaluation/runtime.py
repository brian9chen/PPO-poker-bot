# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Hardware metadata shared by evaluation and benchmark reports."""
import os
import platform
import subprocess


def hardware() -> dict:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False
        )
        if result.returncode == 0:
            cpu = result.stdout.strip()
    return {
        "platform": platform.platform(), "machine": platform.machine(),
        "cpu_model": cpu, "logical_cpus": os.cpu_count(),
    }
