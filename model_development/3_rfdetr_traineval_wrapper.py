import os
import time
import json
import cv2
import glob
import numpy as np
import pandas as pd
import supervision as sv
from tqdm import tqdm
from PIL import Image

from rfdetr import RFDETRSegNano

# --- Configuration ---
DATASET_DIR = '/discover/nobackup/cmbreen/rfdetr_snow/dataset_rfd_detr'
OUTPUTS_DIR = '/discover/nobackup/cmbreen/rfdetr_snow/outputs'
os.makedirs(OUTPUTS_DIR, exist_ok=True)

FRACTIONS = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
EVAL_SPLITS = ['valid', 'test1', 'test2']
TARGET_RES = 448

color = sv.ColorPalette.from_hex(["#ffff00", "#ff9b00", "#ff8080", "#ff66b2"])

# --- Helper: Calculate Mask IoU ---
def calculate_iou(pred_mask, gt_mask):
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 0.0
    return intersection / union

# --- Main Experiment Loop ---
def main():
    results = []

    for frac in FRACTIONS:
        exp_name = f'SegNano_frac_{frac}'.replace('.', 'p')
        exp_dir = os.path.join(OUTPUTS_DIR, exp_name)
        best_model_path = os.path.join(exp_dir, 'checkpoint_best_total.pth')
        
        print(f"\n{'='*60}\nRunning Experiment: {exp_name} ({frac*100}% of Training Data)\n{'='*60}")
        
        # ---------------------------------------------------------
        # 1. TRAINING PHASE
        # ---------------------------------------------------------
        # model = RFDETRSegNano(resolution=TARGET_RES)
        # train_time_hrs = 0.0
                
        # if os.path.exists(best_model_path):
        #     print(f"Model already trained! Found checkpoint at: {best_model_path}")
        # else:

        already_trained = any(
            os.path.exists(os.path.join(exp_dir, f))
            for f in ['checkpoint_best_total.pth', 'checkpoint_best_regular.pth', 'checkpoint_best_ema.pth']
        )

        if already_trained:
            print(f"Model already trained! Found checkpoint in: {exp_dir}")
        else:
            model = RFDETRSegNano(resolution=TARGET_RES)
            train_time_hrs = 0.0
                    
            print(f"Starting training on Discover GPU for fraction {frac}...")
            start_time = time.time()
            
            model.train(
                dataset_dir=DATASET_DIR,
                output_dir=exp_dir,      # <-- Fixes the bug: saves directly to exp_dir
                epochs=100, # set it high and then give option for early stopping 
                batch_size=16,          
                grad_accum_steps=2,
                #patience=5,            
                #project=OUTPUTS_DIR,        
                #name=exp_name,  
                early_stopping=True, #new
                early_stopping_patience=5, #new        
                workers=6, ## lowered from 16 to 6 to prevent OOM error              
                device='cuda',        
                fraction=frac 
            )
            
            end_time = time.time()
            train_time_hrs = (end_time - start_time) / 3600.0
            
            # rfdetr quirk: it ignores 'name' and creates an 'output' folder. Let's rename it automatically.
            bad_output_dir = os.path.join(OUTPUTS_DIR, 'output')
            if os.path.exists(bad_output_dir):
                if not os.path.exists(exp_dir):
                    os.rename(bad_output_dir, exp_dir)
                    
        # ---------------------------------------------------------
        # 2. EVALUATION PHASE
        # # ---------------------------------------------------------
        # print(f"Loading best weights for evaluation...")
        # model = RFDETRSegNano(pretrain_weights=best_model_path, resolution=TARGET_RES)

                # ---------------------------------------------------------
        # 2. EVALUATION PHASE
        # ---------------------------------------------------------
        # Check for checkpoint_best_total.pth first, then fall back to regular/ema
        candidates = [
            os.path.join(exp_dir, 'checkpoint_best_total.pth'),
            os.path.join(exp_dir, 'checkpoint_best_regular.pth'),
            os.path.join(exp_dir, 'checkpoint_best_ema.pth'),
        ]
        weights_to_load = next((p for p in candidates if os.path.exists(p)), None)

        if weights_to_load is None:
            raise FileNotFoundError(f"No trained checkpoint found in {exp_dir}!")

        print(f"Loading best weights from: {weights_to_load}")
        model = RFDETRSegNano(pretrain_weights=weights_to_load, resolution=TARGET_RES)
        
        fraction_results = {'fraction': frac, 'train_time_hrs': train_time_hrs}
        
        for split in EVAL_SPLITS:
            print(f"\nEvaluating on Split: {split.upper()}...")
            split_dir = os.path.join(DATASET_DIR, split)
            json_path = os.path.join(split_dir, '_annotations.coco.json')
            
            if not os.path.exists(json_path):
                print(f"  -> Skipping {split}, annotations not found.")
                continue
                
            with open(json_path, 'r') as f:
                coco_data = json.load(f)
                
            images = coco_data.get('images', [])
            annotations = coco_data.get('annotations', [])
            img_to_anns = {img['id']: [] for img in images}
            for ann in annotations:
                img_to_anns[ann['image_id']].append(ann)
                
            split_ious = []
            viz_out_dir = os.path.join(exp_dir, f'viz_{split}')
            os.makedirs(viz_out_dir, exist_ok=True)
            
            # We will save up to 5 side-by-side visuals per split for Figure 4
            viz_saved = 0
            
            for img_info in tqdm(images, desc=f"Calculating mIoU for {split}"):
                img_path = os.path.join(split_dir, img_info['file_name'])
                if not os.path.exists(img_path): continue
                    
                image = cv2.imread(img_path)
                height, width = image.shape[:2]
                
                # --- Create Ground Truth Mask ---
                gt_mask = np.zeros((height, width), dtype=np.uint8)
                has_gt = False
                for ann in img_to_anns[img_info['id']]:
                    if ann.get('segmentation') and len(ann['segmentation'][0]) > 0:
                        poly = np.array(ann['segmentation'][0]).reshape((-1, 1, 2)).astype(np.int32)
                        cv2.fillPoly(gt_mask, [poly], 1)
                        has_gt = True
                        
                # # --- Create Prediction Mask ---
                # pred_mask = np.zeros((height, width), dtype=np.uint8)
                # try:
                #     result = model.predict(image)
                #     # result.mask is usually a boolean array in supervision [N, H, W]
                #     if hasattr(result, 'mask') and result.mask is not None:
                #         for m in result.mask:
                #             pred_mask[m == True] = 1
                # except Exception as e:
                #     pass 
                
                # # --- Calculate IoU ---
                # if not has_gt and pred_mask.sum() == 0:
                #     iou = 1.0
                # else:
                #     iou = calculate_iou(pred_mask, gt_mask)

                # --- Create Prediction Mask (Best Match Logic) ---
                best_iou = 0.0
                best_pred_mask = np.zeros((height, width), dtype=np.uint8)
                
                try:
                    result = model.predict(image)
                    if hasattr(result, 'mask') and result.mask is not None:
                        # Check each detected pole individually against the Ground Truth
                        for m in result.mask:
                            single_pred = np.zeros((height, width), dtype=np.uint8)
                            single_pred[m == True] = 1
                            
                            # Calculate IoU for just this one pole
                            temp_iou = calculate_iou(single_pred, gt_mask)
                            
                            # Keep only the prediction that matches the GT best
                            if temp_iou > best_iou:
                                best_iou = temp_iou
                                best_pred_mask = single_pred
                except Exception as e:
                    pass 
                
                # --- Calculate Final IoU ---
                if not has_gt and best_pred_mask.sum() == 0:
                    iou = 1.0
                else:
                    iou = best_iou
                ##########
                
                split_ious.append(iou)
                
                # --- Save Side-by-Side Visuals (Figure 4) ---
                if viz_saved < 5 and has_gt:
                    gt_img = image.copy()
                    gt_overlay = image.copy()
                    cv2.fillPoly(gt_overlay, [poly], (0, 255, 0))
                    gt_img = cv2.addWeighted(gt_overlay, 0.5, gt_img, 0.5, 0)
                    cv2.putText(gt_img, "GROUND TRUTH", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    
                    pred_img = image.copy()
                    if hasattr(result, 'mask') and result.mask is not None:
                        poly_annotator = sv.PolygonAnnotator(color=color)
                        pred_img = poly_annotator.annotate(scene=pred_img, detections=result)
                    cv2.putText(pred_img, f"PREDICTION (IoU: {iou:.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    
                    combined = np.hstack((gt_img, pred_img))
                    cv2.imwrite(os.path.join(viz_out_dir, f"compare_{img_info['file_name']}"), combined)
                    viz_saved += 1
            
            mIoU = np.mean(split_ious) if split_ious else 0.0
            fraction_results[f'{split}_mIoU'] = mIoU
            print(f"  -> {split.upper()} mIoU: {mIoU:.4f}")
            
        results.append(fraction_results)
        
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(OUTPUTS_DIR, 'experiment_results.csv'), index=False)

    print("\n" + "="*60)
    print("ALL EXPERIMENTS COMPLETE! Final Results:")
    print(df.to_markdown())
    print("="*60)

if __name__ == "__main__":
    main()