#!/usr/bin/env python3
"""Execute this project's Python notebook in order, without a notebook server.

Useful in restricted environments that cannot open the local ports needed by a
Jupyter kernel. The saved outputs come from a fresh IPython session in this process.
"""

import argparse
import os
from pathlib import Path

import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    path = args.notebook.resolve()
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    shell = InteractiveShell.instance()
    os.chdir(path.parent)

    count = 0
    for cell_index, cell in enumerate(notebook.cells, start=1):
        if cell.cell_type != "code":
            continue
        count += 1
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        error = result.error_before_exec or result.error_in_exec
        if error is not None:
            raise RuntimeError(f"Notebook failed at cell {cell_index}") from error

        cell.execution_count = count
        cell.outputs = []
        for name in ("stdout", "stderr"):
            text = getattr(captured, name)
            if text:
                cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=text))
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output(
                "display_data", data=output.data, metadata=output.metadata,
            ))

    notebook.metadata["execution"] = {
        "mode": "in_process_ipython",
        "code_cells_executed": count,
        "status": "passed",
    }
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"Executed {count} code cells and saved {path.name}.")


if __name__ == "__main__":
    main()
