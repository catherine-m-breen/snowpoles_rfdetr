import json
import os
import pandas as pd

splits = ['train', 'valid', 'test1', 'test2']
base_dir = '/discover/nobackup/cmbreen/rfdetr_snow/dataset_rfd_detr'

print("Scanning COCO JSON files for invalid polygons...\n")

deleted_tracker = []

for split in splits:
    json_path = os.path.join(base_dir, split, '_annotations.coco.json')
    if not os.path.exists(json_path):
        continue
        
    # Load the JSON
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    # Create a quick dictionary to look up filenames by image_id
    image_dict = {img['id']: img['file_name'] for img in data.get('images', [])}
        
    original_count = len(data['annotations'])
    valid_anns = []
    
    for ann in data['annotations']:
        seg = ann.get('segmentation', [])
        
        # A valid COCO polygon must be a list containing a list of at least 6 coordinates
        if isinstance(seg, list) and len(seg) > 0:
            inner_poly = seg[0]
            if isinstance(inner_poly, list) and len(inner_poly) >= 6:
                valid_anns.append(ann)
            else:
                # Log the bad annotation!
                img_id = ann['image_id']
                deleted_tracker.append({
                    'split': split,
                    'annotation_id': ann['id'],
                    'image_id': img_id,
                    'filename': image_dict.get(img_id, 'Unknown')
                })
        else:
            # Log the bad annotation!
            img_id = ann['image_id']
            deleted_tracker.append({
                'split': split,
                'annotation_id': ann['id'],
                'image_id': img_id,
                'filename': image_dict.get(img_id, 'Unknown')
            })
                
    # Update the JSON data with only the valid annotations
    data['annotations'] = valid_anns
    removed = original_count - len(valid_anns)
    
    # Save it back
    with open(json_path, 'w') as f:
        json.dump(data, f)
        
    print(f"{split.upper()}: Removed {removed} invalid annotations. Kept {len(valid_anns)}.")

print("\nJSON files successfully scrubbed and fixed!")

# Save the tracking log so you have a record of exactly what was deleted
if deleted_tracker:
    df_deleted = pd.DataFrame(deleted_tracker)
    log_path = os.path.join(base_dir, 'deleted_bad_labels.csv')
    df_deleted.to_csv(log_path, index=False)
    print(f"-> A detailed log of all {len(deleted_tracker)} deleted labels was saved to: {log_path}")
else:
    print("-> No bad labels were found! Dataset is perfectly clean.")