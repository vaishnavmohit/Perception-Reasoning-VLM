import json
from collections import defaultdict, OrderedDict
import random
from itertools import cycle

def transform_bongard_data(input_json_path, output_json_path, shuffle_seed=42):
    """
    Transform Bongard-HOI data with intelligent shuffling that:
    1. Groups by unique UID
    2. Cycles through UIDs to ensure balanced positive/negative samples
    3. Maximizes variety in the output sequence
    """
    random.seed(shuffle_seed)
    
    with open(input_json_path, 'r') as f:
        original_data = json.load(f)
    
    # First pass: Organize all test samples by UID
    uid_groups = defaultdict(lambda: {'pos': [], 'neg': []})
    uid_order = []
    
    for problem in original_data:
        if not isinstance(problem, list) or len(problem) < 3:
            continue
            
        all_samples = problem[0] + problem[1]
        random.shuffle(all_samples)  # Initial shuffle
        
        # Find positive act_id
        act_id_counts = defaultdict(int)
        for sample in all_samples:
            act_id_counts[sample['act_id']] += 1
        positive_act_id = max(act_id_counts.items(), key=lambda x: x[1])[0]
        
        # Split samples
        positive_samples = [s for s in all_samples if s['act_id'] == positive_act_id]
        negative_samples = [s for s in all_samples if s['act_id'] != positive_act_id]
        
        if positive_samples:
            first_pos = positive_samples[0]
            base_uid = f"{first_pos['sub_class']}_{first_pos['obj_class']}_{first_pos['act_class']}"
            base_uid = base_uid.replace(' ', '_').lower()
            
            # Store training samples (first 6 of each)
            common_imagefiles = {
                "cat_1": [s['im_path'] for s in negative_samples[:6]],
                "cat_2": [s['im_path'] for s in positive_samples[:6]]
            }
            
            # Store test samples grouped by UID
            for sample in positive_samples[6:]:
                uid_groups[base_uid]['pos'].append({
                    'imagefiles': common_imagefiles,
                    'sample': sample
                })
            
            for sample in negative_samples[6:]:
                uid_groups[base_uid]['neg'].append({
                    'imagefiles': common_imagefiles,
                    'sample': sample
                })
            
            if base_uid not in uid_order:
                uid_order.append(base_uid)
    
    # Shuffle the order of UIDs
    random.shuffle(uid_order)
    
    # Create round-robin iterator for balanced sampling
    uid_cycle = cycle(uid_order)
    transformed_data = []
    counters = defaultdict(lambda: {'pos': 0, 'neg': 0})
    
    # Continue until all samples are processed
    while any(len(uid_groups[uid]['pos']) > 0 or len(uid_groups[uid]['neg']) > 0 for uid in uid_order):
        for uid in uid_order:
            # Try to add one positive and one negative for this UID
            for test_type in ['pos', 'neg']:
                if uid_groups[uid][test_type]:
                    sample_data = uid_groups[uid][test_type].pop()
                    test_id = f"{uid}_{test_type}_{counters[uid][test_type]}"
                    
                    transformed_data.append({
                        "uid": uid,
                        "test_id": test_id,
                        "imagefiles": sample_data['imagefiles'],
                        "testfiles": {
                            "category": "cat_2" if test_type == 'pos' else "cat_1",
                            "testimage": sample_data['sample']['im_path']
                        }
                    })
                    counters[uid][test_type] += 1
    
    # Save the transformed data
    with open(output_json_path, 'w') as f:
        json.dump(transformed_data, f, indent=2)

if __name__ == "__main__":
    input_file = "bongard_hoi_test_unseen_obj_seen_act.json"
    output_file = f"../../data/Bongard_HOI/{input_file}"
    transform_bongard_data(input_file, output_file)
    print(f"Transformation complete. Output saved) to {output_file}")