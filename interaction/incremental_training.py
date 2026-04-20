"""
Incremental training module：Based on interactive data pairsDINModel incremental training
"""

import pandas as pd
import os
import sys
from typing import Optional

# Add project root directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)

from algorithm.DIN import DINRecommender


def prepare_training_data(interaction_records: list, save_path: Optional[str] = None) -> pd.DataFrame:
    """
    Convert interaction records toDINTraining data format
    
    Args:
        interaction_records: Interaction record list，Each record contains：
            - user_id: userID
            - item_id: thingID
            - watched: Watch or not
            - watch_time: Watch time
            - timestamp: Timestamp
        save_path: Optional，save path
    
    Returns:
        training dataDataFrame，Contains columns: userId, movieId, label, Timestamp
    """
    training_data = []
    
    for record in interaction_records:
        # deal with timestamp：maybe a number、Timestamp object or string
        timestamp = record.get('timestamp', 0)
        if pd.isna(timestamp):
            timestamp = 0
        elif isinstance(timestamp, pd.Timestamp):
            # in the case of pandas Timestamp，Convert to Unix Timestamp
            timestamp = int(timestamp.timestamp())
        else:
            # Try converting to integer
            try:
                timestamp = int(float(timestamp))
            except (ValueError, TypeError):
                timestamp = 0
        
        # Determine whether to watch：if there is watch_time and > 0，Or there is watched/clicked The fields are True
        watched = False
        if record.get('watch_time', 0) > 0:
            watched = True
        elif record.get('watched', False) or record.get('clicked', False):
            watched = True
        
        training_data.append({
            'userId': record['user_id'],
            'movieId': record['item_id'],
            'label': 1 if watched else 0,  # View as positive sample，Not watching is a negative sample
            'Timestamp': timestamp
        })
    
    df = pd.DataFrame(training_data)
    
    # if no data，Return emptyDataFrame
    if len(df) == 0:
        return pd.DataFrame(columns=['userId', 'movieId', 'label', 'Timestamp'])
    
    # Make sure the data type is correct（avoid nullable Int64 Sorting errors due to type）
    df['userId'] = df['userId'].astype('int64')
    df['movieId'] = df['movieId'].astype('int64')
    df['label'] = df['label'].astype('int64')
    df['Timestamp'] = df['Timestamp'].astype('int64')
    
    # Sort by time
    df = df.sort_values('Timestamp').reset_index(drop=True)
    
    # If a save path is specified，save data
    if save_path:
        df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"Training data has been saved to: {save_path}")
    
    return df


def incremental_train(recommender: DINRecommender, 
                     interaction_records: list,
                     embedding_dim: Optional[int] = None,
                     hidden_units: Optional[list] = None,
                     n_epochs: int = 5,
                     batch_size: int = 64,
                     learning_rate: float = 0.001,
                     reduce_params: bool = True,
                     model_output_dir: Optional[str] = None):
    """
    rightDINModel incremental training
    
    Args:
        recommender: loadedDINRecommender
        interaction_records: Interaction record list
        embedding_dim: newembeddingDimensions（if forNoneThen use the original model）
        hidden_units: newhidden_units（if forNoneThen use the original model）
        n_epochs: Number of training rounds（Incremental training can use fewer epochs）
        batch_size: batch size
        learning_rate: learning rate（Incremental training can use smaller learning rates）
        reduce_params: Whether to reduce model parameters to save time（reduceembedding_dimandhidden_units）
    
    Returns:
        Recommender after training
    """
    print("="*80)
    print("Start incremental training")
    print("="*80)
    
    # Prepare training data
    print("\nPrepare training data...")
    train_df = prepare_training_data(interaction_records)
    print(f"training data: {len(train_df)} records")
    
    # If the training data is empty，Skip training but return to original recommender（remain available）
    if len(train_df) == 0:
        print("⚠️  warn: Training data is empty，Skip incremental training，Return to original recommender")
        return recommender
    
    print(f"Positive sample: {train_df['label'].sum()} strip")
    print(f"negative sample: {(train_df['label'] == 0).sum()} strip")
    
    # ifreduce_paramsforTrue，Adjust model parameters to save time
    if reduce_params:
        if embedding_dim is None:
            # reduceembeddingDimensions（from192reduced to64or smaller）
            original_dim = recommender.embedding_dim
            embedding_dim = max(64, original_dim // 2)  # reduce to original1/2，At least64
            print(f"reduceembedding_dim: {original_dim} -> {embedding_dim}")
        
        if hidden_units is None:
            # reducehidden units
            original_hidden = recommender.hidden_units
            hidden_units = [max(100, h // 2) for h in original_hidden]  # reduced to half its original size，At least100
            print(f"reducehidden_units: {original_hidden} -> {hidden_units}")
        
        # Check if new model needs to be created（Whether the parameters have changed）
        if (embedding_dim != recommender.embedding_dim or 
            hidden_units != recommender.hidden_units):
            # Create a new recommender（Use smaller parameters）
            print("\nCreate a new recommender（Use reduced parameters）...")
            new_recommender = DINRecommender(
                embedding_dim=embedding_dim,
                hidden_units=hidden_units,
                learning_rate=learning_rate,
                batch_size=batch_size,
                n_epochs=n_epochs,
                max_history_len=recommender.max_history_len,
                device=recommender.device
            )
            
            # Use mapping from original recommender（Keep user and item mapping consistent）
            new_recommender.user_index_map = recommender.user_index_map.copy()
            new_recommender.item_index_map = recommender.item_index_map.copy()
            new_recommender.index_user_map = recommender.index_user_map.copy()
            new_recommender.index_item_map = recommender.index_item_map.copy()
            new_recommender.n_users = recommender.n_users
            new_recommender.n_items = recommender.n_items
            new_recommender.user_history = recommender.user_history.copy()
            
            # Copy category mapping（if exists）
            if recommender.item_category_map is not None:
                new_recommender.item_category_map = recommender.item_category_map.copy()
            if recommender.category_index_map is not None:
                new_recommender.category_index_map = recommender.category_index_map.copy()
            new_recommender.n_categories = recommender.n_categories
            
            # Completely constructedfull_df，Contains all original items and users
            # this is the key：Make sure the map contains all items，Not just the items in this round of interaction
            print("\nConstruct complete item and user mappings...")
            
            # Get all original items and usersID
            original_item_ids = set(recommender.item_index_map.keys())
            original_user_ids = set(recommender.user_index_map.keys())
            
            # Get new items and users（may not exist）
            new_item_ids = set(train_df['movieId'].unique())
            new_user_ids = set(train_df['userId'].unique())
            
            # Merge all items and usersID
            all_item_ids = original_item_ids | new_item_ids
            all_user_ids = original_user_ids | new_user_ids
            
            # structurefull_df：for_build_mappingsAbility to identify all items and users，
            # We create a minimalDataFrame，Each item and user appears at least once
            # Use the first user as"virtual user"to associate all items，Avoid Cartesian product
            full_records = []
            if len(all_user_ids) > 0:
                # Uniform conversion to string type for sorting
                all_user_ids_str = [str(uid) for uid in all_user_ids]
                first_user_id = sorted(all_user_ids_str)[0]
                for item_id in all_item_ids:
                    full_records.append({
                        'userId': first_user_id,
                        'movieId': item_id,
                        'label': 0,  # virtual record，Labels are not important
                        'Timestamp': 0
                    })
            
            # Make sure all users are present（Use the first item as"virtual items"）
            if len(all_item_ids) > 0:
                # Uniform conversion to string type for sorting
                all_item_ids_str = [str(iid) for iid in all_item_ids]
                first_item_id = sorted(all_item_ids_str)[0]
                for user_id in all_user_ids:
                    full_records.append({
                        'userId': str(user_id),  # Make sure to unify as a string
                        'movieId': first_item_id,
                        'label': 0,
                        'Timestamp': 0
                    })
            
            # mergetrain_dfand virtual recording（train_dfpriority，Contains real interaction data）
            full_df = pd.concat([
                train_df,
                pd.DataFrame(full_records)
            ], ignore_index=True).drop_duplicates(subset=['userId', 'movieId'], keep='first')
            
            print(f"The complete mapping contains: {len(all_user_ids)} users, {len(all_item_ids)} items")
            
            # Train from scratch
            print("Train from scratch using reduced parameters...")
            
            # Get category map（Copied from original recommender，If it does not exist try loading from a saved file）
            item_category_map = recommender.item_category_map.copy() if recommender.item_category_map is not None else None
            
            # critical fix：ifitem_category_mapforNone，Try loading from a recently saved model file
            if item_category_map is None or len(item_category_map) == 0:
                category_map_file = None
                
                # Search first from the specified model output directory
                if model_output_dir:
                    # Find in the specified directoryround_*_model_category_map.csv
                    for round_num in range(10, 0, -1):
                        potential_file = os.path.join(model_output_dir, f"round_{round_num}_model_category_map.csv")
                        if os.path.exists(potential_file):
                            category_map_file = potential_file
                            break
                
                # if not found，try to start frominteraction_resultsDirectory lookup（backwards compatible）
                if not category_map_file:
                    current_dir = os.getcwd()
                    for round_num in range(10, 0, -1):
                        potential_file = os.path.join(current_dir, "interaction_results", f"round_{round_num}_model_category_map.csv")
                        if os.path.exists(potential_file):
                            category_map_file = potential_file
                            break
                
                # If you haven't found it yet，Try to find from current working directorybaselineTable of contents
                if not category_map_file:
                    current_dir = os.getcwd()
                    baseline_dir = os.path.join(current_dir, "baseline", "Agent4Rec")
                    if os.path.exists(baseline_dir):
                        # FindbaselineAll in the directorysimulation_*Table of contents
                        for sim_dir in sorted(os.listdir(baseline_dir), reverse=True):
                            sim_path = os.path.join(baseline_dir, sim_dir)
                            if os.path.isdir(sim_path) and sim_dir.startswith("simulation_"):
                                for round_num in range(10, 0, -1):
                                    potential_file = os.path.join(sim_path, f"round_{round_num}_model_category_map.csv")
                                    if os.path.exists(potential_file):
                                        category_map_file = potential_file
                                        break
                                if category_map_file:
                                    break
                
                if category_map_file and os.path.exists(category_map_file):
                    try:
                        category_map_df = pd.read_csv(category_map_file)
                        item_category_map = {int(row['item_id']): int(row['category_id']) 
                                            for _, row in category_map_df.iterrows()}
                        print(f"Load category mapping from file: {category_map_file} (Include {len(item_category_map)} items)")
                    except Exception as e:
                        print(f"warn: Unable to load category map from file {category_map_file}: {e}")
                        item_category_map = None
            
            if item_category_map:
                print(f"Use categorical features: {len(set(item_category_map.values()))} categories")
            else:
                print("warn: Category map not found，Incremental training will not use categorical features")
            
            # examinefitDoes the method supportuse_multigpuparameter
            import inspect
            sig = inspect.signature(new_recommender.fit)
            if 'use_multigpu' in sig.parameters:
                new_recommender.fit(train_df, full_df=full_df, use_multigpu=True, item_category_map=item_category_map)
            else:
                new_recommender.fit(train_df, full_df=full_df, item_category_map=item_category_map)
            
            return new_recommender
        else:
            # Parameters unchanged，direct incremental training
            print("\nParameters unchanged，Use the original model for incremental training...")
            
            # Completely constructedfull_df，Keep all items mapped
            print("Construct complete item and user mappings...")
            original_item_ids = set(recommender.item_index_map.keys())
            original_user_ids = set(recommender.user_index_map.keys())
            new_item_ids = set(train_df['movieId'].unique())
            new_user_ids = set(train_df['userId'].unique())
            all_item_ids = original_item_ids | new_item_ids
            all_user_ids = original_user_ids | new_user_ids
            
            # structurefull_df：minimize mode，Avoid Cartesian product
            full_records = []
            if len(all_user_ids) > 0:
                # Uniform conversion to string type for sorting
                all_user_ids_str = [str(uid) for uid in all_user_ids]
                first_user_id = sorted(all_user_ids_str)[0]
                for item_id in all_item_ids:
                    full_records.append({
                        'userId': first_user_id,
                        'movieId': item_id,
                        'label': 0,
                        'Timestamp': 0
                    })
            if len(all_item_ids) > 0:
                # Uniform conversion to string type for sorting
                all_item_ids_str = [str(iid) for iid in all_item_ids]
                first_item_id = sorted(all_item_ids_str)[0]
                for user_id in all_user_ids:
                    full_records.append({
                        'userId': str(user_id),  # Make sure to unify as a string
                        'movieId': first_item_id,
                        'label': 0,
                        'Timestamp': 0
                    })
            
            full_df = pd.concat([
                train_df,
                pd.DataFrame(full_records)
            ], ignore_index=True).drop_duplicates(subset=['userId', 'movieId'], keep='first')
            
            print(f"The complete mapping contains: {len(all_user_ids)} users, {len(all_item_ids)} items")
            
            recommender.learning_rate = learning_rate
            recommender.batch_size = batch_size
            recommender.n_epochs = n_epochs
            
            # Get category map（Get from recommender，If it does not exist try loading from a saved file）
            item_category_map = recommender.item_category_map.copy() if recommender.item_category_map is not None else None
            
            # critical fix：ifitem_category_mapforNone，Try loading from a recently saved model file
            if item_category_map is None or len(item_category_map) == 0:
                category_map_file = None
                
                # Search first from the specified model output directory
                if model_output_dir:
                    for round_num in range(10, 0, -1):
                        potential_file = os.path.join(model_output_dir, f"round_{round_num}_model_category_map.csv")
                        if os.path.exists(potential_file):
                            category_map_file = potential_file
                            break
                
                # if not found，try to start frominteraction_resultsDirectory lookup（backwards compatible）
                if not category_map_file:
                    current_dir = os.getcwd()
                    for round_num in range(10, 0, -1):
                        potential_file = os.path.join(current_dir, "interaction_results", f"round_{round_num}_model_category_map.csv")
                        if os.path.exists(potential_file):
                            category_map_file = potential_file
                            break
                
                # If you haven't found it yet，Try to find from current working directorybaselineTable of contents
                if not category_map_file:
                    current_dir = os.getcwd()
                    baseline_dir = os.path.join(current_dir, "baseline", "Agent4Rec")
                    if os.path.exists(baseline_dir):
                        for sim_dir in sorted(os.listdir(baseline_dir), reverse=True):
                            sim_path = os.path.join(baseline_dir, sim_dir)
                            if os.path.isdir(sim_path) and sim_dir.startswith("simulation_"):
                                for round_num in range(10, 0, -1):
                                    potential_file = os.path.join(sim_path, f"round_{round_num}_model_category_map.csv")
                                    if os.path.exists(potential_file):
                                        category_map_file = potential_file
                                        break
                                if category_map_file:
                                    break
                
                if category_map_file and os.path.exists(category_map_file):
                    try:
                        category_map_df = pd.read_csv(category_map_file)
                        item_category_map = {int(row['item_id']): int(row['category_id']) 
                                            for _, row in category_map_df.iterrows()}
                        print(f"Load category mapping from file: {category_map_file} (Include {len(item_category_map)} items)")
                    except Exception as e:
                        print(f"warn: Unable to load category map from file {category_map_file}: {e}")
                        item_category_map = None
            
            if item_category_map:
                print(f"Use categorical features: {len(set(item_category_map.values()))} categories")
            else:
                print("warn: Category map not found，Incremental training will not use categorical features")
            
            # examinefitDoes the method supportuse_multigpuparameter
            import inspect
            sig = inspect.signature(recommender.fit)
            if 'use_multigpu' in sig.parameters:
                recommender.fit(train_df, full_df=full_df, use_multigpu=True, item_category_map=item_category_map)
            else:
                recommender.fit(train_df, full_df=full_df, item_category_map=item_category_map)
            return recommender
    else:
        # Do not reduce parameters，direct incremental training
        print("\nUse original model parameters for incremental training...")
        
        # Completely constructedfull_df，Keep all items mapped
        print("Construct complete item and user mappings...")
        original_item_ids = set(recommender.item_index_map.keys())
        original_user_ids = set(recommender.user_index_map.keys())
        new_item_ids = set(train_df['movieId'].unique())
        new_user_ids = set(train_df['userId'].unique())
        all_item_ids = original_item_ids | new_item_ids
        all_user_ids = original_user_ids | new_user_ids
        
        # structurefull_df
        full_records = []
        for item_id in all_item_ids:
            for user_id in all_user_ids:
                full_records.append({
                    'userId': str(user_id),  # Make sure to unify as a string
                    'movieId': item_id,
                    'label': 0,
                    'Timestamp': 0
                })
        
        full_df = pd.concat([
            train_df,
            pd.DataFrame(full_records)
        ], ignore_index=True).drop_duplicates(subset=['userId', 'movieId'], keep='first')
        
        print(f"The complete mapping contains: {len(all_user_ids)} users, {len(all_item_ids)} items")
        
        recommender.learning_rate = learning_rate
        recommender.batch_size = batch_size
        recommender.n_epochs = n_epochs
        
        # Get category map（Get from recommender，If it does not exist try loading from a saved file）
        item_category_map = recommender.item_category_map.copy() if recommender.item_category_map is not None else None
        
        # critical fix：ifitem_category_mapforNone，Try loading from a recently saved model file
        if item_category_map is None or len(item_category_map) == 0:
            category_map_file = None
            
            # Search first from the specified model output directory
            if model_output_dir:
                for round_num in range(10, 0, -1):
                    potential_file = os.path.join(model_output_dir, f"round_{round_num}_model_category_map.csv")
                    if os.path.exists(potential_file):
                        category_map_file = potential_file
                        break
            
            # if not found，try to start frominteraction_resultsDirectory lookup（backwards compatible）
            if not category_map_file:
                current_dir = os.getcwd()
                for round_num in range(10, 0, -1):
                    potential_file = os.path.join(current_dir, "interaction_results", f"round_{round_num}_model_category_map.csv")
                    if os.path.exists(potential_file):
                        category_map_file = potential_file
                        break
            
            # If you haven't found it yet，Try to find from current working directorybaselineTable of contents
            if not category_map_file:
                current_dir = os.getcwd()
                baseline_dir = os.path.join(current_dir, "baseline", "Agent4Rec")
                if os.path.exists(baseline_dir):
                    for sim_dir in sorted(os.listdir(baseline_dir), reverse=True):
                        sim_path = os.path.join(baseline_dir, sim_dir)
                        if os.path.isdir(sim_path) and sim_dir.startswith("simulation_"):
                            for round_num in range(10, 0, -1):
                                potential_file = os.path.join(sim_path, f"round_{round_num}_model_category_map.csv")
                                if os.path.exists(potential_file):
                                    category_map_file = potential_file
                                    break
                            if category_map_file:
                                break
            
            if category_map_file and os.path.exists(category_map_file):
                try:
                    category_map_df = pd.read_csv(category_map_file)
                    item_category_map = {int(row['item_id']): int(row['category_id']) 
                                        for _, row in category_map_df.iterrows()}
                    print(f"Load category mapping from file: {category_map_file} (Include {len(item_category_map)} items)")
                except Exception as e:
                    print(f"warn: Unable to load category map from file {category_map_file}: {e}")
                    item_category_map = None
        
        if item_category_map:
            print(f"Use categorical features: {len(set(item_category_map.values()))} categories")
        else:
            print("warn: Category map not found，Incremental training will not use categorical features")
        
        # examinefitDoes the method supportuse_multigpuparameter
        import inspect
        sig = inspect.signature(recommender.fit)
        if 'use_multigpu' in sig.parameters:
            recommender.fit(train_df, full_df=full_df, use_multigpu=True, item_category_map=item_category_map)
        else:
            recommender.fit(train_df, full_df=full_df, item_category_map=item_category_map)
        return recommender

