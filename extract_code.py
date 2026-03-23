import json
import os

with open("d:/NIBM/Computer Vision/CW-2/plant_health_monitor_2.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

with open("d:/NIBM/Computer Vision/CW-2/extracted_code.py", "w", encoding="utf-8") as out:
    for cell in nb.get("cells", []):
        if cell["cell_type"] == "code":
            source = "".join(cell.get("source", []))
            out.write(source + "\n\n")
