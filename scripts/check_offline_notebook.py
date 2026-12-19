"""Execute the release notebook in two fresh kernels without local study data.

Copies only source, compact results, PNG illustrations and the notebook into a
temporary checkout. External connections are denied inside the notebook kernel.
The second successful execution is optionally saved to the canonical notebook.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time


def main():
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="offline-release-") as temp:
        checkout = Path(temp)
        for folder in ["src", "scripts", "examples"]:
            shutil.copytree(root / folder, checkout / folder,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (checkout / "figures").mkdir()
        for image in (root / "figures").glob("*.png"):
            shutil.copy2(image, checkout / "figures" / image.name)
        (checkout / "notebooks").mkdir()
        original = root / "notebooks/pressing_analysis.ipynb"
        for cwd in [checkout, checkout / "notebooks"]:
            nb = nbformat.read(original, as_version=4)
            guard = nbformat.v4.new_code_cell('''import socket
_connect = socket.socket.connect
def _offline_connect(self, address):
    if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
        raise RuntimeError("External network forbidden in offline notebook check")
    return _connect(self, address)
socket.socket.connect = _offline_connect
''')
            nb.cells.insert(0, guard)
            manager = KernelManager(kernel_name="python3")
            manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
            client = NotebookClient(nb, km=manager, timeout=120, resources={"metadata": {"path": str(cwd)}})
            try:
                client.execute()
            finally:
                # An explicitly supplied manager is owned by this script.
                manager.shutdown_kernel(now=True)
                manager.cleanup_resources()
            nb.cells.pop(0)
            code = [c for c in nb.cells if c.cell_type == "code"]
            if any(c.execution_count is None for c in code):
                raise RuntimeError("A notebook code cell did not execute")
            print(json.dumps({"cwd": cwd.name, "code_cells_executed": len(code),
                              "data_directory_present": (checkout / "data").exists()}))
        if args.save:
            nbformat.write(nb, original)
    print(f"Offline execution elapsed {time.perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
