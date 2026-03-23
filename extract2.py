import json

try:
    with open("plant_health_monitor_2.ipynb", "r", encoding="utf-8") as f:
        nb = json.load(f)
    print("Notebook loaded successfully.")
    with open("ext.py", "w", encoding="utf-8") as out:
        for cell in nb.get("cells", []):
            if cell["cell_type"] == "code":
                out.write("".join(cell.get("source", [])) + "\n\n")
    print("Code extracted to ext.py")
except Exception as e:
    import sys
    print("Error:", e, file=sys.stderr)
