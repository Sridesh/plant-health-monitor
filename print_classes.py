import os
import json

DATASET_ROOT = 'd:/NIBM/Computer Vision/CW-2/data/raw/plant_disease_dataset'
class_names = sorted([
    d for d in os.listdir(DATASET_ROOT)
    if os.path.isdir(os.path.join(DATASET_ROOT, d))
])

with open('classes.json', 'w') as f:
    json.dump(class_names, f)
