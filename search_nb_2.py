import json

with open('plant_health_monitor_2.ipynb', 'r', encoding='utf-8') as f:
    data = json.load(f)

with open('output.txt', 'w', encoding='utf-8') as out:
    for i, cell in enumerate(data.get('cells', [])):
        source = "".join(cell.get('source', []))
        if "query_ontology" in source:
            out.write(f"--- MATCH IN CELL {i} ---\n")
            out.write(source)
            out.write("\n-----------------------------\n")
