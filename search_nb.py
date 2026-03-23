import json

with open('plant_health_monitor_2.ipynb', 'r', encoding='utf-8') as f:
    data = json.load(f)

for i, cell in enumerate(data.get('cells', [])):
    source = "".join(cell.get('source', []))
    if "def query_ontology" in source:
        print(f"--- MATCH IN CELL {i} ---")
        print(source)
        print("-----------------------------")
