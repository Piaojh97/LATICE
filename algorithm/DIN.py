import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error
from typing import Optional, Union, List, Dict
import warnings
import math
import os

warnings.filterwarnings("ignore")


class Dice(nn.Module):
    """
    Data Adaptive Activation Function in DIN，approximate CoLLM middle RecEncoder_DIN realization。
    """

    def __init__(self, emb_size: int, dim: int = 2, epsilon: float = 1e-8):
        super().__init__()
        assert dim in (2, 3)
        self.bn = nn.BatchNorm1d(emb_size, eps=epsilon)
        self.sigmoid = nn.Sigmoid()
        self.dim = dim

        if self.dim == 2:
            self.alpha = nn.Parameter(torch.zeros((emb_size,)))
        else:
            self.alpha = nn.Parameter(torch.zeros((emb_size, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == self.dim
        # BatchNormexistbatch_size=1An error will be reported when，Requires special handling
        batch_size = x.size(0)
        if batch_size == 1:
            # batch_size=1hour，useevalmode or skipBatchNorm
            # Temporarily switch toevalmodel，userunning_meanandrunning_var
            was_training = self.bn.training
            self.bn.eval()
            if self.dim == 2:
                x_p = self.sigmoid(self.bn(x))
                out = self.alpha * (1 - x_p) * x + x_p * x
            else:
                x = torch.transpose(x, 1, 2)
                x_p = self.sigmoid(self.bn(x))
                out = self.alpha * (1 - x_p) * x + x_p * x
                out = torch.transpose(out, 1, 2)
            # Return to original training status
            if was_training:
                self.bn.train()
        else:
            # normal situation
            if self.dim == 2:
                x_p = self.sigmoid(self.bn(x))
                out = self.alpha * (1 - x_p) * x + x_p * x
            else:
                x = torch.transpose(x, 1, 2)
                x_p = self.sigmoid(self.bn(x))
                out = self.alpha * (1 - x_p) * x + x_p * x
                out = torch.transpose(out, 1, 2)
        return out


class FullyConnectedLayer(nn.Module):
    """
    and CoLLM middle FullyConnectedLayer Similar multilayer perceptron modules。
    """

    def __init__(
        self,
        input_size: int,
        hidden_unit,
        batch_norm: bool = False,
        activation: str = "relu",
        sigmoid: bool = False,
        dropout: Optional[float] = None,
        dice_dim: Optional[int] = None,
    ):
        super().__init__()
        assert len(hidden_unit) >= 1
        self.sigmoid = sigmoid

        layers = []
        layers.append(nn.Linear(input_size, hidden_unit[0]))

        for i, _ in enumerate(hidden_unit[:-1]):
            if batch_norm:
                layers.append(nn.BatchNorm1d(hidden_unit[i]))

            act = activation.lower()
            if act == "relu":
                layers.append(nn.ReLU(inplace=True))
            elif act == "tanh":
                layers.append(nn.Tanh())
            elif act == "leakyrelu":
                layers.append(nn.LeakyReLU())
            elif act == "dice":
                assert dice_dim is not None
                layers.append(Dice(hidden_unit[i], dim=dice_dim))
            else:
                raise NotImplementedError

            if dropout is not None:
                layers.append(nn.Dropout(dropout))

            layers.append(nn.Linear(hidden_unit[i], hidden_unit[i + 1]))

        self.fc = nn.Sequential(*layers)
        if self.sigmoid:
            self.output_layer = nn.Sigmoid()
        else:
            self.output_layer = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        if self.output_layer is not None:
            x = self.output_layer(x)
        return x


class LocalActivationUnit(nn.Module):
    """
    DIN local activation unit in，Modeling target item Fine-grained interaction with historical behavior。
    """

    def __init__(self, hidden_unit=None, embedding_dim: int = 4, batch_norm: bool = False):
        super().__init__()
        if hidden_unit is None:
            hidden_unit = [80, 40]
        self.fc1 = FullyConnectedLayer(
            input_size=4 * embedding_dim,
            hidden_unit=hidden_unit,
            batch_norm=batch_norm,
            sigmoid=False,
            activation="dice",
            dice_dim=3,
        )
        self.fc2 = nn.Linear(hidden_unit[-1], 1)

    def forward(self, query: torch.Tensor, user_behavior: torch.Tensor) -> torch.Tensor:
        """
        query: [B, 1, D]
        user_behavior: [B, T, D]
        """
        user_behavior_len = user_behavior.size(1)
        queries = query.expand(-1, user_behavior_len, -1)  # [B,T,D]
        att_input = torch.cat(
            [queries, user_behavior, queries - user_behavior, queries * user_behavior],
            dim=-1,
        )  # [B,T,4D]
        att_out = self.fc1(att_input)
        att_score = self.fc2(att_out)  # [B,T,1]
        return att_score


class AttentionSequencePoolingLayer(nn.Module):
    """
    Attention-based sequence pooling layer，and CoLLM The version has the same idea。
    """

    def __init__(self, embedding_dim: int = 4):
        super().__init__()
        self.local_att = LocalActivationUnit(
            hidden_unit=[64, 16], embedding_dim=embedding_dim, batch_norm=False
        )

    def forward(
        self,
        query_ad: torch.Tensor,
        user_behavior: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        query_ad: [B,1,D]
        user_behavior: [B,T,D]
        mask: [B,T] ，for True The position will be set 0
        return: [B,1,D]
        """
        att_score = self.local_att(query_ad, user_behavior)  # [B,T,1]
        att_score = torch.transpose(att_score, 1, 2)  # [B,1,T]

        if mask is not None:
            att_score = att_score.masked_fill(mask.unsqueeze(1), torch.tensor(0.0, device=att_score.device))

        output = torch.matmul(att_score, user_behavior)  # [B,1,D]
        return output


class DINDataset(Dataset):
    """
    simple DIN training data set：
    - user_ids: [N]
    - item_ids: [N]
    - labels:   [N]
    - histories: [N, max_len]  (use 0 as padding of item id)
    - category_ids: [N]  (Optional，categoryid，0forpadding)
    - history_category_dist: [N, n_categories]  (Optional，User history category distribution，normalized vector)
    """

    def __init__(
        self,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        labels: np.ndarray,
        histories: np.ndarray,
        category_ids: Optional[np.ndarray] = None,
        history_category_dist: Optional[np.ndarray] = None,
    ):
        assert (
            user_ids.shape[0]
            == item_ids.shape[0]
            == labels.shape[0]
            == histories.shape[0]
        )
        self.user_ids = user_ids.astype("int64")
        self.item_ids = item_ids.astype("int64")
        self.labels = labels.astype("float32")
        self.histories = histories.astype("int64")
        
        if category_ids is not None:
            assert category_ids.shape[0] == user_ids.shape[0]
            self.category_ids = category_ids.astype("int64")
        else:
            self.category_ids = None
        
        if history_category_dist is not None:
            assert history_category_dist.shape[0] == user_ids.shape[0]
            self.history_category_dist = history_category_dist.astype("float32")
        else:
            self.history_category_dist = None

    def __len__(self):
        return self.user_ids.shape[0]

    def __getitem__(self, idx):
        result = [
            self.user_ids[idx],
            self.item_ids[idx],
            self.labels[idx],
            self.histories[idx],
        ]
        
        if self.category_ids is not None:
            result.append(self.category_ids[idx])
        
        if self.history_category_dist is not None:
            result.append(self.history_category_dist[idx])
        
        return tuple(result)


class DINModel(nn.Module):
    """
    closer CoLLM middle RecEncoder_DIN of DIN Model：
    - use Dice activation、multilayer perceptron and AttentionSequencePoolingLayer；
    - Enter as (user_ids, item_ids, histories, category_ids)，histories for item index sequence，0 for padding。
    - Support category features（level_1_id）
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 16,
        hidden_units=None,
        drop: float = 0.2,
        n_categories: int = 0,  # Number of categories，0Indicates that categories are not used
    ):
        super().__init__()
        if hidden_units is None:
            hidden_units = [200, 80]

        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.n_categories = n_categories
        self.use_category = n_categories > 0

        # and RecEncoder_DIN similar，General embedding_dim Divide into multiple portions
        # If using categories，divided into4share（user, item, history, category），otherwise3share
        if self.use_category:
            self.emb_dim = embedding_dim // 4
        else:
            self.emb_dim = embedding_dim // 3

        # user、target item、historical items embedding
        self.user_embedding = nn.Embedding(n_users, self.emb_dim)
        # item by 0 as padding id，So the size is n_items + 1
        self.item_embedding = nn.Embedding(n_items + 1, self.emb_dim, padding_idx=0)
        self.history_embedding = nn.Embedding(n_items + 1, self.emb_dim, padding_idx=0)
        
        # categoryembedding（If using categories）
        if self.use_category:
            # category by 0 as padding id
            self.category_embedding = nn.Embedding(n_categories + 1, self.emb_dim, padding_idx=0)

        # attention pooling layer
        self.attn = AttentionSequencePoolingLayer(embedding_dim=self.emb_dim)

        # Historical category distribution feature mapping layer（If using categories）
        # Distribute historical categories（n_categoriesdimension）mapped toemb_dimdimension
        if self.use_category:
            self.history_category_proj = nn.Linear(n_categories, self.emb_dim)
        else:
            self.history_category_proj = None
        
        # Fully connected layer（Dice activation）
        # If using categories and historical category distributions：Enter as [item_emb, attn_hist, user_emb, category_emb, history_cat_dist_emb] common 5 * emb_dim
        # If only using categories：Enter as [item_emb, attn_hist, user_emb, category_emb] common 4 * emb_dim
        # otherwise：Enter as [item_emb, attn_hist, user_emb] common 3 * emb_dim
        if self.use_category:
            # Base4features + Historical category distribution characteristics
            fc_input_size = self.emb_dim * 5
        else:
            fc_input_size = self.emb_dim * 3
            
        self.fc_layer = FullyConnectedLayer(
            input_size=fc_input_size,
            hidden_unit=hidden_units + [1],  # CoLLMuse[200,80,1]，at last1is the output dimension
            batch_norm=False,
            sigmoid=False,  # Removesigmoid，returnlogits，useBCEWithLogitsLoss
            activation="dice",
            dropout=drop,
            dice_dim=2,
        )

        self._init_weights()

    def _init_weights(self):
        # refer to RecEncoder_DIN Initialization method
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight.data)
                if m.bias is not None:
                    nn.init.zeros_(m.bias.data)
            elif isinstance(m, nn.Embedding):
                nn.init.xavier_normal_(m.weight.data)
            elif isinstance(m, nn.Parameter):
                nn.init.xavier_normal_(m)

    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor, histories: torch.Tensor, category_ids: Optional[torch.Tensor] = None, history_category_dist: Optional[torch.Tensor] = None):
        """
        Args:
            user_ids: [B]
            item_ids: [B]
            histories: [B, L]  historical items id sequence，0 for padding
            category_ids: [B] categoryid，Optional，if forNoneanduse_category=Truethen use0（padding）
            history_category_dist: [B, n_categories] User history category distribution，Optional
        Returns:
            logits: [B]，logitsvalue（not passedsigmoid），used forBCEWithLogitsLossandAUCcalculate
        """
        # Base embedding
        user_emb = self.user_embedding(user_ids)  # [B, D]
        item_emb = self.item_embedding(item_ids)  # [B, D]

        # Historical item embedding [B, L, D]
        hist_emb = self.history_embedding(histories)

        # mask：The history is 0 position is regarded as padding
        mask = histories.eq(0)  # [B,L]

        # Notice：AttentionSequencePoolingLayer expect query_ad The shape is [B,1,D]
        browse_atten = self.attn(item_emb.unsqueeze(1), hist_emb, mask=mask)  # [B,1,D]

        # splicing features
        if self.use_category:
            # if providedcategory_ids，use them；Otherwise use0（padding）
            if category_ids is None:
                category_ids = torch.zeros_like(item_ids)
            category_emb = self.category_embedding(category_ids)  # [B, D]
            
            # Processing historical category distribution features
            if history_category_dist is not None and self.history_category_proj is not None:
                # Map historical category distribution toembeddingDimensions
                history_cat_emb = self.history_category_proj(history_category_dist)  # [B, D]
                # splicing features [item_emb, att_hist, user_emb, category_emb, history_cat_emb]
                concat_feature = torch.cat(
                    [item_emb, browse_atten.squeeze(1), user_emb, category_emb, history_cat_emb],
                    dim=-1,
                )  # [B, 5D]
            else:
                # If there is no historical category distribution，Use zero vector
                if self.history_category_proj is not None:
                    # Create zero vectors as historical class distributions
                    batch_size = user_ids.size(0)
                    zero_dist = torch.zeros(batch_size, self.n_categories, device=user_ids.device, dtype=torch.float32)
                    history_cat_emb = self.history_category_proj(zero_dist)  # [B, D]
                    concat_feature = torch.cat(
                        [item_emb, browse_atten.squeeze(1), user_emb, category_emb, history_cat_emb],
                        dim=-1,
                    )  # [B, 5D]
                else:
                    # splicing features [item_emb, att_hist, user_emb, category_emb]
                    concat_feature = torch.cat(
                        [item_emb, browse_atten.squeeze(1), user_emb, category_emb],
                        dim=-1,
                    )  # [B, 4D]
        else:
            # splicing features [item_emb, att_hist, user_emb]
            concat_feature = torch.cat(
                [item_emb, browse_atten.squeeze(1), user_emb],
                dim=-1,
            )  # [B, 3D]

        # returnlogits（not passedsigmoid），used forBCEWithLogitsLossandAUCcalculate
        out = self.fc_layer(concat_feature).squeeze(-1)
        return out


class DINRecommender:
    """
    DIN Recommender：
    - Used during training (user, item, label, history) Do two classifications；
    - When predicting, it is given that the user clicks the item score（sigmoid(logit)）。
    """

    def __init__(
        self,
        embedding_dim: int = 16,
        hidden_units=None,
        learning_rate: float = 0.001,
        batch_size: int = 256,
        n_epochs: int = 10,
        max_history_len: int = 10,
        device=None,
    ):
        if hidden_units is None:
            hidden_units = [64, 32]

        self.embedding_dim = embedding_dim
        self.hidden_units = hidden_units
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.max_history_len = max_history_len

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        self.model: Optional[DINModel] = None
        self.user_index_map = None
        self.item_index_map = None
        self.index_user_map = None
        self.index_item_map = None
        self.n_users = 0
        self.n_items = 0
        
        # Category related
        self.item_category_map = None  # {item_id: category_id}
        self.category_index_map = None  # {category_id: category_idx}
        self.n_categories = 0

        # The positive feedback history of each user counted during the training phase（use item index express）
        self.user_history = {}

    def _build_mappings(self, df: pd.DataFrame, item_category_map: Optional[dict] = None):
        """
        According to the given DataFrame build userId / movieId arrive index mapping。
        in order to be in valid/test Cold boot users are also supported in，It is recommended to pass in train+valid+test splicing。
        
        Args:
            df: dataDataFrame
            item_category_map: Item to category mapping {item_id: category_id}，Optional
        """
        # Uniform conversion to string type for sorting（Avoid sorting errors caused by mixed types）
        user_ids = sorted([str(uid) for uid in df["userId"].unique().tolist()])
        item_ids = sorted([str(iid) for iid in df["movieId"].unique().tolist()])

        self.user_index_map = {uid: idx for idx, uid in enumerate(user_ids)}
        self.index_user_map = {idx: uid for uid, idx in self.user_index_map.items()}

        # item from 1 start number，0 reserved for padding
        self.item_index_map = {iid: idx + 1 for idx, iid in enumerate(item_ids)}
        self.index_item_map = {idx: iid for iid, idx in self.item_index_map.items()}

        self.n_users = len(user_ids)
        self.n_items = len(item_ids)
        
        # Build category mapping
        self.item_category_map = item_category_map
        if item_category_map is not None and len(item_category_map) > 0:
            # Get all unique categoriesID
            unique_categories = sorted(set(item_category_map.values()))
            # Category from1start number，0reserved forpadding
            self.category_index_map = {cat_id: idx + 1 for idx, cat_id in enumerate(unique_categories)}
            self.n_categories = len(unique_categories)
        else:
            self.category_index_map = {}
            self.n_categories = 0

    def _build_train_dataset(self, train_df: pd.DataFrame) -> DINDataset:
        """
        from train_df build DIN training samples：
        - Historical sequences only use label == 1 positive feedback；
        - History sorted by time，Truncated to max_history_len。
        - Contains category information（if available）
        - Contains user history category distribution（if available）
        """
        # Copy and press user + Time sorting，Ensure chronological order
        df = train_df.sort_values(["userId", "Timestamp"])

        user_list = []
        item_list = []
        label_list = []
        history_list = []
        category_list = [] if self.n_categories > 0 else None
        history_category_dist_list = [] if self.n_categories > 0 else None

        # Maintain a positive feedback for each user history（use item index）
        self.user_history = {}

        for uid, group in df.groupby("userId"):
            history = []  # historical itemsindexlist
            history_item_ids = []  # historical itemsIDlist（used to calculate class distribution）
            
            # Uniformly convert to string type for easy search
            uid_str = str(uid)
            
            for _, row in group.iterrows():
                u_idx = self.user_index_map.get(uid_str, None)
                item_id_str = str(row["movieId"])
                i_idx = self.item_index_map.get(item_id_str, None)
                if u_idx is None or i_idx is None:
                    continue

                # Construct the current sample
                # history Only intercept the last max_history_len indivual
                if len(history) == 0:
                    hist_indices = [0] * self.max_history_len
                else:
                    hist_trunc = history[-self.max_history_len :]
                    hist_indices = [0] * (self.max_history_len - len(hist_trunc)) + hist_trunc

                user_list.append(u_idx)
                item_list.append(i_idx)
                label_list.append(int(row["label"]))
                history_list.append(hist_indices)
                
                # Add category information of the target item
                if category_list is not None:
                    item_id = row["movieId"]
                    # item_category_mapofkeyMay be an integer or a string，Need to try two types
                    category_id = self.item_category_map.get(item_id, None)
                    if category_id is None:
                        category_id = self.item_category_map.get(item_id_str, None)
                    if category_id is not None:
                        cat_idx = self.category_index_map.get(category_id, 0)  # 0forpadding
                    else:
                        cat_idx = 0
                    category_list.append(cat_idx)
                
                # Calculate user historical category distribution
                if history_category_dist_list is not None:
                    # Calculate the distribution of each category in the current history
                    category_counts = np.zeros(self.n_categories, dtype=np.float32)
                    
                    # from historical itemsIDMedium statistics category
                    for hist_item_id in history_item_ids[-self.max_history_len:]:  # Consider only recent history
                        # item_category_mapofkeyMay be an integer or a string，Need to try two types
                        hist_category_id = self.item_category_map.get(hist_item_id, None)
                        if hist_category_id is None:
                            hist_category_id = self.item_category_map.get(str(hist_item_id), None)
                        if hist_category_id is not None:
                            hist_cat_idx = self.category_index_map.get(hist_category_id, 0)
                            if hist_cat_idx > 0:  # 0yespadding，Don't count
                                # category index from1start，So it needs to be reduced1
                                category_counts[hist_cat_idx - 1] += 1.0
                    
                    # normalization：If there are categories in history，Then normalize；Otherwise use uniform distribution
                    total = category_counts.sum()
                    if total > 0:
                        category_dist = category_counts / total
                    else:
                        # if there is no history，Use uniform distribution（All categories equally weighted）
                        category_dist = np.ones(self.n_categories, dtype=np.float32) / self.n_categories
                    
                    history_category_dist_list.append(category_dist)

                # If the current sample is positive，then join history
                if int(row["label"]) == 1:
                    history.append(i_idx)
                    history_item_ids.append(row["movieId"])

            # Record final user history（at the end of training）
            # use stringkeyto maintain consistency
            self.user_history[uid_str] = history[-self.max_history_len :]

        user_arr = np.array(user_list, dtype="int64")
        item_arr = np.array(item_list, dtype="int64")
        label_arr = np.array(label_list, dtype="float32")
        hist_arr = np.array(history_list, dtype="int64")
        
        result_kwargs = {}
        if category_list is not None:
            category_arr = np.array(category_list, dtype="int64")
            result_kwargs['category_ids'] = category_arr
        
        if history_category_dist_list is not None:
            history_category_dist_arr = np.array(history_category_dist_list, dtype="float32")
            result_kwargs['history_category_dist'] = history_category_dist_arr
        
        return DINDataset(user_arr, item_arr, label_arr, hist_arr, **result_kwargs)

    def fit(self, train_df: pd.DataFrame, full_df: Optional[pd.DataFrame] = None, writer=None, use_multigpu: bool = None, item_category_map: Optional[dict] = None):
        """
        train DIN Model。

        Args:
            train_df: training set DataFrame，Contains at least columns userId, movieId, label, Timestamp。
            full_df:  Optional，train+valid+test splicing，used to build a complete id mapping。
            writer: TensorBoard SummaryWriterobject，Used to record the training process
            use_multigpu: Whether to use muchGPUdata parallelism（NoneIndicates automatic detection）
            item_category_map: Item to category mapping {item_id: category_id}，Optional
        """
        print(
            f"Start training DIN Model (embedding_dim={self.embedding_dim}, "
            f"hidden_units={self.hidden_units}, epochs={self.n_epochs})..."
        )
        print(f"Use equipment: {self.device}")
        
        if item_category_map is not None and len(item_category_map) > 0:
            print(f"Use categorical features: {len(set(item_category_map.values()))} categories")

        if full_df is None:
            full_df = train_df

        # 1. build id mapping（Include category mapping）
        self._build_mappings(full_df, item_category_map=item_category_map)

        # 2. Build training data set
        train_dataset = self._build_train_dataset(train_df)
        
        # set upDataLoaderparameter：Optimize data loading performance
        # For large-scale data andGPUtrain，optimizationworkerquantity
        # Notice：The server has64work processes，Reasonable settings hereworkerquantity
        # Since it is possible to run multiple training tasks in parallel，Use less per taskworkerto avoid resource competition
        num_workers = min(8, (os.cpu_count() or 1) // 8)  # Most used per task8indivualworker，Leave resources for other tasks
        num_workers = max(0, num_workers)  # at least for0（main process）
        pin_memory = torch.cuda.is_available()  # GPUUse when availablepin_memoryaccelerate
        persistent_workers = num_workers > 0  # If usingworker，enablepersistent workers
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=4 if num_workers > 0 else None,  # Increase the number of prefetches
            drop_last=True  # Discard the last incomplete onebatch，avoidbatch_size=1lead toBatchNormmistake
        )

        # 3. Build model
        print("Initializing model...")
        self.model = DINModel(
            n_users=self.n_users,
            n_items=self.n_items,
            embedding_dim=self.embedding_dim,
            hidden_units=self.hidden_units,
            drop=0.2,  # CoLLMusedrop=0.2
            n_categories=self.n_categories,  # Number of categories passed in
        ).to(self.device)
        if self.n_categories > 0:
            print(f"Model initialization completed（Contains categorical features，{self.n_categories}categories）")
        else:
            print("Model initialization completed（Category features not used）")
        
        # Support manyGPUdata parallelism
        if use_multigpu is None:
            # Automatic detection：Only if there are multipleGPUandbatch_sizeUse only when large enough
            use_multigpu = (torch.cuda.device_count() > 1) and (self.batch_size >= 8)
        elif use_multigpu is False:
            # Explicitly disable multipleGPU
            use_multigpu = False
        
        # If explicitly set toFalseor only1indivualGPU，Mandatory use orderGPU
        if use_multigpu is False or torch.cuda.device_count() <= 1:
            if torch.cuda.device_count() > 1 and use_multigpu is False:
                print(f"detected {torch.cuda.device_count()} indivualGPU，However, many have been explicitly disabledGPU，use orderGPUtrain")
            elif torch.cuda.device_count() <= 1:
                print("use orderGPUtrain")
            self._is_parallel = False
        elif use_multigpu and torch.cuda.device_count() > 1:
            print(f"detected {torch.cuda.device_count()} indivualGPU，Try using data parallel training")
            print("ConfiguringDataParallel...")
            try:
                # DataParallelusedevice_ids[0]as master device，So make sure the model is incuda:0superior
                # If the current device is notcuda:0，first move tocuda:0
                primary_device = torch.device("cuda:0")
                if self.device != primary_device:
                    print(f"Change the model from {self.device} move to {primary_device} to be compatible withDataParallel")
                    self.model = self.model.to(primary_device)
                    self.device = primary_device
                
                # createDataParallel，Main device usecuda:0
                self.model = torch.nn.DataParallel(
                    self.model, 
                    device_ids=list(range(torch.cuda.device_count())),
                    output_device=primary_device  # DataParallelmain device
                )
                self._is_parallel = True
                print("DataParallelConfiguration completed")
                # do it oncedummy forward passto initializeDataParallel
                print("ongoingDataParallelinitialization（may take some time）...")
                dummy_user = torch.zeros(1, dtype=torch.long, device=self.device)
                dummy_item = torch.ones(1, dtype=torch.long, device=self.device)
                dummy_hist = torch.zeros(1, self.max_history_len, dtype=torch.long, device=self.device)
                dummy_category = torch.zeros(1, dtype=torch.long, device=self.device) if self.n_categories > 0 else None
                dummy_history_cat_dist = torch.zeros(1, self.n_categories, dtype=torch.float32, device=self.device) if self.n_categories > 0 else None
                with torch.no_grad():
                    _ = self.model(dummy_user, dummy_item, dummy_hist, dummy_category, dummy_history_cat_dist)
                torch.cuda.synchronize()  # waitGPUOperation completed
                print("DataParallelInitialization completed，Ready to start training")
            except Exception as e:
                print(f"DataParallelInitialization failed: {e}")
                print(f"Error details: {type(e).__name__}: {str(e)}")
                print("Return to orderGPUtrain...")
                # Make sure the model is back to singleGPUmodel
                if hasattr(self.model, 'module'):
                    self.model = self.model.module
                self._is_parallel = False
                # Make sure the model is on the correct device
                self.model = self.model.to(self.device)
                print("Switched to singleGPUmodel")

        # CoLLMuseweight_decay=1e-3（Seen from the configuration file）
        print("Initializing optimizer...")
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-3)
        # useBCEWithLogitsLoss（existAMPLower safety，And the value is more stable）
        # Notice：The model now returnslogitsrather than probability value
        criterion = nn.BCEWithLogitsLoss()
        
        # Enable mixed precision training to speed up（ifGPUsupport）
        use_amp = torch.cuda.is_available() and hasattr(torch.cuda, 'amp')
        if use_amp:
            print("Enable mixed precision training（AMP）to accelerate")
            scaler = torch.cuda.amp.GradScaler()
        else:
            scaler = None
        print("Optimizer initialization completed")

        # Add learning rate scheduler（Fix false convergence issue）
        # question：fixedwarmup_steps=200for20indivualepochtoo small，Causes the learning rate to decay too quickly
        # solve：Dynamically adjust based on total number of stepswarmup，for small amountsepochUse linear falloff insteadcosineattenuation
        iters_per_epoch = len(train_loader)
        total_steps = self.n_epochs * iters_per_epoch
        
        init_lr = self.learning_rate  # 1e-3
        min_lr = 8e-5
        warmup_start_lr = 1e-5
        
        # for20indivualepochor less，Use a more conservative learning rate schedule
        if self.n_epochs <= 20:
            # Use the total number of steps5%aswarmup（most2000step），Make sure there are enoughwarmuptime
            warmup_steps = min(int(total_steps * 0.05), 2000)
            # for small amountsepoch，Use a smaller minimum learning rate，Or keep the learning rate higher
            # min_lr = init_lr * 0.1  # Optional：Only decays to the initial learning rate10%
        else:
            # for moreepoch，Use original configuration
            warmup_steps = min(200, int(total_steps * 0.01))
        
        print(f"training configuration:")
        print(f"  - Total number of samples: {len(train_dataset)}")
        print(f"  - Batchsize: {self.batch_size}")
        print(f"  - eachepochofbatchnumber: {iters_per_epoch}")
        print(f"  - totalepochnumber: {self.n_epochs}")
        print(f"  - equipment: {self.device}")
        print(f"  - data parallelism: {'yes' if self._is_parallel else 'no'}")

        # 4. training loop
        print("\nStart training cycle...")
        self.model.train()
        for epoch in range(self.n_epochs):
            total_loss = 0.0
            n_batches = 0
            
            print(f"\nEpoch {epoch + 1}/{self.n_epochs} start...")

            # usetqdmShow progress bar（Optional，if needed）
            try:
                from tqdm import tqdm
                use_tqdm = True
                batch_iterator = tqdm(
                    train_loader, 
                    desc=f"Epoch {epoch+1}/{self.n_epochs}",
                    unit="batch",
                    ncols=100,
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
                )
            except ImportError:
                use_tqdm = False
                batch_iterator = train_loader
            
            for batch_idx, batch in enumerate(batch_iterator):
                # Calculate the current number of steps
                cur_step = epoch * iters_per_epoch + batch_idx
                
                # Update learning rate（Fix false convergence：Use a more conservative scheduling policy）
                # for20indivualepoch，Use linear falloff insteadcosineattenuation，Or use a slower decay
                if batch_idx % 5 == 0:  # Every5indivualbatchUpdate the learning rate once
                    if cur_step < warmup_steps:
                        # Warmupstage：linear growth
                        lr = warmup_start_lr + (init_lr - warmup_start_lr) * cur_step / max(warmup_steps, 1)
                    else:
                        # for small amountsepoch，Use linear falloff insteadcosineattenuation，Maintain stronger learning ability
                        if self.n_epochs <= 20:
                            # Linear attenuation：frominit_lrlinearly decays tomin_lr
                            decay_steps = total_steps - warmup_steps
                            progress = (cur_step - warmup_steps) / max(decay_steps, 1)
                            lr = init_lr - (init_lr - min_lr) * progress
                        else:
                            # for moreepoch，usecosineattenuation
                            decay_steps = total_steps - warmup_steps
                            progress = (cur_step - warmup_steps) / max(decay_steps, 1)
                            lr = (init_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress)) + min_lr
                    
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = lr

                # deal withbatch，Supports category information and historical category distribution
                if len(batch) == 6:
                    # There is category information and historical category distribution
                    user_ids, item_ids, labels, histories, category_ids, history_category_dist = batch
                    category_ids = category_ids.to(self.device, non_blocking=True)
                    history_category_dist = history_category_dist.to(self.device, non_blocking=True)
                elif len(batch) == 5:
                    # There is category information，But no historical category distribution
                    user_ids, item_ids, labels, histories, category_ids = batch
                    category_ids = category_ids.to(self.device, non_blocking=True)
                    history_category_dist = None
                else:
                    # No category information
                    user_ids, item_ids, labels, histories = batch
                    category_ids = None
                    history_category_dist = None
                
                user_ids = user_ids.to(self.device, non_blocking=True)
                item_ids = item_ids.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                histories = histories.to(self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)  # useset_to_none=Trueto accelerate
                
                # Use mixed precision training
                if use_amp and scaler is not None:
                    with torch.cuda.amp.autocast():
                        # Model outputlogits（not passedsigmoid）
                        logits = self.model(user_ids, item_ids, histories, category_ids, history_category_dist)
                        loss = criterion(logits, labels)
                    
                    scaler.scale(loss).backward()
                    # gradient crop（Optional，Helps stabilize training）
                    scaler.unscale_(optimizer)
                    # Get model parameters（considerDataParallel）
                    model_params = self.model.module.parameters() if hasattr(self, '_is_parallel') and self._is_parallel else self.model.parameters()
                    torch.nn.utils.clip_grad_norm_(model_params, max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    # Model outputlogits（not passedsigmoid）
                    logits = self.model(user_ids, item_ids, histories, category_ids, history_category_dist)
                    loss = criterion(logits, labels)
                    loss.backward()
                    # gradient crop
                    model_params = self.model.module.parameters() if hasattr(self, '_is_parallel') and self._is_parallel else self.model.parameters()
                    torch.nn.utils.clip_grad_norm_(model_params, max_norm=1.0)
                    optimizer.step()

                loss_value = loss.item()
                total_loss += loss_value
                n_batches += 1
                
                # renewtqdmProgress bar information（Every10indivualbatchUpdate once，Reduce overhead）
                if use_tqdm and (batch_idx + 1) % 10 == 0:
                    avg_loss = total_loss / n_batches
                    current_lr = optimizer.param_groups[0]['lr']
                    batch_iterator.set_postfix({
                        'loss': f'{avg_loss:.4f}',
                        'lr': f'{current_lr:.2e}'
                    })
                
                # Every100indivualbatchOutput the progress once（Reduce printing overhead，tqdmwill be updated automatically）
                if (batch_idx + 1) % 100 == 0 and not use_tqdm:
                    current_loss = total_loss / n_batches
                    current_lr = optimizer.param_groups[0]['lr']
                    print(f"  Batch {batch_idx + 1}/{iters_per_epoch}, Avg Loss: {current_loss:.4f}, LR: {current_lr:.6f}")

            avg_loss = total_loss / max(n_batches, 1)
            current_lr = optimizer.param_groups[0]['lr']
            
            # closuretqdmprogress bar and display final information
            if use_tqdm:
                batch_iterator.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'lr': f'{current_lr:.2e}',
                    'status': 'Finish'
                })
                batch_iterator.close()
            
            print(f"Epoch {epoch + 1}/{self.n_epochs} Finish, Loss: {avg_loss:.4f}, LR: {current_lr:.6f}")
            
            # recorded toTensorBoard
            if writer is not None:
                writer.add_scalar('Train/Loss', avg_loss, epoch + 1)
                writer.add_scalar('Train/LearningRate', current_lr, epoch + 1)

        print("DIN Model training completed!")

    def update_user_history(self, df: pd.DataFrame):
        """
        Update user history sequence，Add positive feedback in new data（Include positive samples from the validation set for evaluation）。
        Build a historical sequence in chronological order，Keep consistent with the logic during training。
        
        Args:
            df: DataFrame，Required to contain columns userId, movieId, label, Timestamp
        """
        if self.user_history is None:
            self.user_history = {}
        
        if self.user_index_map is None or self.item_index_map is None:
            return
        
        # Sort by user and time
        df = df.sort_values(["userId", "Timestamp"])
        
        for uid, group in df.groupby("userId"):
            # Try both string and integerkey
            uid_str = str(uid)
            uid_int = uid
            
            # Check if user is in mapping
            if uid_str not in self.user_index_map and uid_int not in self.user_index_map:
                continue
            
            # Get the user's current history（if exists）
            history = []
            if uid_str in self.user_history:
                history = self.user_history[uid_str].copy()
            elif uid_int in self.user_history:
                history = self.user_history[uid_int].copy()
            
            # Add positive feedback from new data in chronological order
            # Notice：ifitemalready exists，The old position should be removed and added to the end（Represents the latest interaction）
            for _, row in group.iterrows():
                if int(row["label"]) == 1:
                    item_id_str = str(row["movieId"])
                    i_idx = self.item_index_map.get(item_id_str, None)
                    if i_idx is not None:
                        # if already exists，Remove first（keep chronological order，Newest at the end）
                        if i_idx in history:
                            history.remove(i_idx)
                        # add to end（Newest at the end）
                        history.append(i_idx)
            
            # Update history，Only keep the last max_history_len indivual
            # use stringkey（anduser_index_mapBe consistent）
            self.user_history[str(uid)] = history[-self.max_history_len :]

    def _build_infer_history(self, user_id: int) -> np.ndarray:
        """
        Historical sequence when building inference for a given user（Based on the positive feedback history collected during training）。
        """
        if self.user_history is None:
            return np.zeros((self.max_history_len,), dtype="int64")

        # Try both string and integerkey
        uid_str = str(user_id)
        uid_int = user_id
        
        history = []
        if uid_str in self.user_history:
            history = self.user_history[uid_str]
        elif uid_int in self.user_history:
            history = self.user_history[uid_int]
        
        if len(history) == 0:
            return np.zeros((self.max_history_len,), dtype="int64")

        hist_trunc = history[-self.max_history_len :]
        hist_indices = [0] * (self.max_history_len - len(hist_trunc)) + hist_trunc
        return np.array(hist_indices, dtype="int64")
    
    def _build_infer_history_category_dist(self, user_id) -> np.ndarray:
        """
        User history category distribution when building inference
        
        Args:
            user_id: userID
            
        Returns:
            category_dist: [n_categories] Normalized class distribution vector
        """
        if self.n_categories == 0 or self.item_category_map is None:
            return None
        
        # Get user history（Recorded from traininguser_history）
        uid_str = str(user_id)
        uid_int = user_id
        history = self.user_history.get(uid_str) or self.user_history.get(uid_int, [])
        
        if len(history) == 0:
            # if there is no history，Use uniform distribution
            return np.ones(self.n_categories, dtype=np.float32) / self.n_categories
        
        # Count the number of each category in history
        category_counts = np.zeros(self.n_categories, dtype=np.float32)
        for hist_item_idx in history:
            # item_index_mapofkeyyesitem_id，valueyesitem_idx（from1start）
            # Need reverse searchitem_id
            # Try both integer and string types
            hist_item_id = self.index_item_map.get(hist_item_idx, None)
            if hist_item_id is None:
                hist_item_id = self.index_item_map.get(str(hist_item_idx), None)
            if hist_item_id is not None:
                # Try both integer and string types
                hist_category_id = self.item_category_map.get(hist_item_id, None)
                if hist_category_id is None:
                    hist_category_id = self.item_category_map.get(str(hist_item_id), None)
                if hist_category_id is not None:
                    hist_cat_idx = self.category_index_map.get(hist_category_id, 0)
                    if hist_cat_idx > 0:  # 0yespadding，Don't count
                        # category index from1start，So it needs to be reduced1
                        category_counts[hist_cat_idx - 1] += 1.0
        
        # normalization
        total = category_counts.sum()
        if total > 0:
            category_dist = category_counts / total
        else:
            # If there is no valid category，Use uniform distribution
            category_dist = np.ones(self.n_categories, dtype=np.float32) / self.n_categories
        
        return category_dist

    def predict(self, user_id, item_id) -> float:
        """
        Predict users to click on this item score（Return probability value，andCoLLMAlignment）
        Notice：What is returned is the processsigmoidprobability value（0-1between），used forAUCcalculate
        """
        if self.model is None or self.user_index_map is None or self.item_index_map is None:
            return 0.0

        # Try both string and integerkey
        uid_str = str(user_id)
        uid_int = user_id
        
        # Try both string and integer types to find items
        item_id_str = str(item_id)
        item_id_int = item_id
        
        if (uid_str not in self.user_index_map and uid_int not in self.user_index_map) or \
           (item_id_str not in self.item_index_map and item_id_int not in self.item_index_map):
            # Cold start user or item，return0.0（Probability）
            return 0.0

        u_idx = self.user_index_map.get(uid_str) or self.user_index_map.get(uid_int)
        i_idx = self.item_index_map.get(item_id_str) or self.item_index_map.get(item_id_int)

        user_tensor = torch.tensor([u_idx], dtype=torch.long, device=self.device)
        item_tensor = torch.tensor([i_idx], dtype=torch.long, device=self.device)
        hist_np = self._build_infer_history(user_id)
        hist_tensor = torch.tensor(
            hist_np.reshape(1, -1), dtype=torch.long, device=self.device
        )

        # Get category information（if available）
        category_tensor = None
        history_category_dist_tensor = None
        if self.n_categories > 0 and self.item_category_map is not None:
            # Category of target item（Try both integer and string types）
            category_id = self.item_category_map.get(item_id, None)
            if category_id is None:
                category_id = self.item_category_map.get(str(item_id), None)
            if category_id is not None:
                cat_idx = self.category_index_map.get(category_id, 0)
            else:
                cat_idx = 0
            category_tensor = torch.tensor([cat_idx], dtype=torch.long, device=self.device)
            
            # User history category distribution
            history_cat_dist = self._build_infer_history_category_dist(user_id)
            if history_cat_dist is not None:
                history_category_dist_tensor = torch.tensor(
                    history_cat_dist.reshape(1, -1), dtype=torch.float32, device=self.device
                )
        
        self.model.eval()
        with torch.no_grad():
            # Model returnslogits，Need to applysigmoidget probability value
            logits = self.model(user_tensor, item_tensor, hist_tensor, category_tensor, history_category_dist_tensor)
            score = torch.sigmoid(logits).item()

        return float(score)
    
    def predict_batch(self, user_id: int, item_ids: list) -> np.ndarray:
        """
        Predict user scores for multiple items in batches（Optimized version，Than one by onepredictquick10-100times）
        
        Args:
            user_id: userID
            item_ids: thingIDlist
        
        Returns:
            scores: Score array，anditem_idscorrespond
        """
        if self.model is None or self.user_index_map is None or self.item_index_map is None:
            return np.zeros(len(item_ids), dtype=np.float32)
        
        # Try both string and integerkey
        uid_str = str(user_id)
        uid_int = user_id
        
        if uid_str not in self.user_index_map and uid_int not in self.user_index_map:
            # cold start user，Return to all0
            return np.zeros(len(item_ids), dtype=np.float32)
        
        u_idx = self.user_index_map.get(uid_str) or self.user_index_map.get(uid_int)
        
        # Filter out items in the model（Supports string and integer types）
        valid_item_ids = []
        valid_indices = []
        for i, item_id in enumerate(item_ids):
            item_id_str = str(item_id)
            if item_id_str in self.item_index_map or item_id in self.item_index_map:
                valid_item_ids.append(item_id)
                valid_indices.append(i)
        
        if len(valid_item_ids) == 0:
            return np.zeros(len(item_ids), dtype=np.float32)
        
        # Build batchtensor（Supports string and integer types）
        item_indices = []
        for item_id in valid_item_ids:
            item_id_str = str(item_id)
            idx = self.item_index_map.get(item_id_str) or self.item_index_map.get(item_id)
            item_indices.append(idx)
        item_tensor = torch.tensor(item_indices, dtype=torch.long, device=self.device)
        
        # usertensorand historytensor（Batch copy）
        batch_size = len(valid_item_ids)
        user_tensor = torch.tensor([u_idx] * batch_size, dtype=torch.long, device=self.device)
        hist_np = self._build_infer_history(user_id)
        hist_tensor = torch.tensor(
            hist_np.reshape(1, -1), dtype=torch.long, device=self.device
        ).repeat(batch_size, 1)
        
        # Get category information（if available）
        category_tensor = None
        history_category_dist_tensor = None
        if self.n_categories > 0 and self.item_category_map is not None:
            # Category of target item
            category_indices = []
            for item_id in valid_item_ids:
                # Try both integer and string types
                category_id = self.item_category_map.get(item_id, None)
                if category_id is None:
                    category_id = self.item_category_map.get(str(item_id), None)
                if category_id is not None:
                    cat_idx = self.category_index_map.get(category_id, 0)
                else:
                    cat_idx = 0
                category_indices.append(cat_idx)
            category_tensor = torch.tensor(category_indices, dtype=torch.long, device=self.device)
            
            # User history category distribution（Same for all items）
            history_cat_dist = self._build_infer_history_category_dist(user_id)
            if history_cat_dist is not None:
                history_category_dist_tensor = torch.tensor(
                    history_cat_dist.reshape(1, -1), dtype=torch.float32, device=self.device
                ).repeat(batch_size, 1)
        
        # Batch prediction（Make sure the model isGPUsuperior）
        self.model.eval()
        with torch.no_grad():
            # Make sure the model is on the correct device
            if next(self.model.parameters()).device != self.device:
                self.model = self.model.to(self.device)
            logits = self.model(user_tensor, item_tensor, hist_tensor, category_tensor, history_category_dist_tensor)
            # applicationsigmoidget probability value
            scores = torch.sigmoid(logits).cpu().numpy()
        
        # Build the complete result（Contains cold start items0point）
        result = np.zeros(len(item_ids), dtype=np.float32)
        for i, idx in enumerate(valid_indices):
            result[idx] = float(scores[i])
        
        return result

    def recommend(
        self, user_id, n_recommendations: int = 5, exclude_rated: bool = True, user_ratings=None
    ):
        """
        Recommended for users Top-N thing（Sort by predicted score）。
        """
        if self.model is None or self.user_index_map is None:
            return []
        # Try both string and integerkey
        uid_str = str(user_id)
        uid_int = user_id
        
        if uid_str not in self.user_index_map and uid_int not in self.user_index_map:
            print(f"warn: user {user_id} Not training/map concentration")
            return []

        u_idx = self.user_index_map.get(uid_str) or self.user_index_map.get(uid_int)
        hist_np = self._build_infer_history(user_id)

        user_tensor = torch.tensor([u_idx], dtype=torch.long, device=self.device)
        hist_tensor = torch.tensor(
            hist_np.reshape(1, -1), dtype=torch.long, device=self.device
        )

        # Rate all items
        all_item_indices = np.arange(1, self.n_items + 1, dtype="int64")
        item_tensor = torch.tensor(
            all_item_indices, dtype=torch.long, device=self.device
        )
        user_batch = user_tensor.repeat(item_tensor.size(0))
        hist_batch = hist_tensor.repeat(item_tensor.size(0), 1)
        
        # Get category information（if available）
        category_batch = None
        history_category_dist_batch = None
        if self.n_categories > 0 and self.item_category_map is not None:
            # Category of target item
            category_indices = []
            for item_idx in all_item_indices:
                # Try both integer and string types
                item_id = self.index_item_map.get(item_idx, None)
                if item_id is None:
                    item_id = self.index_item_map.get(str(item_idx), None)
                if item_id is not None:
                    # Try both integer and string types
                    category_id = self.item_category_map.get(item_id, None)
                    if category_id is None:
                        category_id = self.item_category_map.get(str(item_id), None)
                    if category_id is not None:
                        cat_idx = self.category_index_map.get(category_id, 0)
                    else:
                        cat_idx = 0
                else:
                    cat_idx = 0
                category_indices.append(cat_idx)
            category_batch = torch.tensor(category_indices, dtype=torch.long, device=self.device)
            
            # User history category distribution（Same for all items）
            history_cat_dist = self._build_infer_history_category_dist(user_id)
            if history_cat_dist is not None:
                history_category_dist_batch = torch.tensor(
                    history_cat_dist.reshape(1, -1), dtype=torch.float32, device=self.device
                ).repeat(item_tensor.size(0), 1)

        self.model.eval()
        with torch.no_grad():
            # Model returnslogits，Need to applysigmoidget probability value
            logits = self.model(user_batch, item_tensor, hist_batch, category_batch, history_category_dist_batch)
            scores = torch.sigmoid(logits).cpu().numpy()

        # Build a recommendation list（Supports string and integer type keys）
        recommendations = []
        for i_idx, score in zip(all_item_indices, scores):
            # Try both integer and string types
            item_id = self.index_item_map.get(i_idx, None)
            if item_id is None:
                item_id = self.index_item_map.get(str(i_idx), None)
            if item_id is not None:
                recommendations.append((item_id, float(score)))

        # Exclude rated items
        if exclude_rated and user_ratings is not None:
            rated_items = set(user_ratings["movieId"].values)
            recommendations = [(iid, s) for iid, s in recommendations if iid not in rated_items]

        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]

    def recommend_batch(
        self, 
        user_ids: List, 
        n_recommendations: int = 5, 
        exclude_rated_dict: Optional[Dict] = None,
        user_ratings_dict: Optional[Dict] = None,
        item_chunk_size: int = 2048,
        user_batch_size: int = 100,
    ) -> Dict:
        """
        Batch recommendation：Recommend items to multiple users at once（True batch processing，Dramatically improve performance）
        
        Args:
            user_ids: userIDlist
            n_recommendations: Number of items recommended by each user
            exclude_rated_dict: {user_id: bool} Whether to exclude rated items
            user_ratings_dict: {user_id: pd.DataFrame} Historical ratings for each userDataFrame
            item_chunk_size: thingchunksize（How many items are processed each time）
            user_batch_size: userbatchsize（How many users can be processed simultaneously?，default100）
        
        Returns:
            recommendations_dict: {user_id: [(item_id, score), ...]}
        
        Note:
            Real bulk recommendations:
            - Handle multiple users simultaneously（user_batch_sizeusers）
            - Process items in chunks（item_chunk_sizeitems）
            - Make full use ofGPUparallel computing，Dramatically improve performance
        """
        if self.model is None or self.user_index_map is None:
            return {uid: [] for uid in user_ids}

        # Filter out users in the model（Supports string and integer types）
        valid_user_ids: List = []
        valid_user_indices: List[int] = []
        for uid in user_ids:
            uid_str = str(uid)
            uid_int = uid

            if uid_str in self.user_index_map:
                valid_user_ids.append(uid)
                valid_user_indices.append(self.user_index_map[uid_str])
            elif uid_int in self.user_index_map:
                valid_user_ids.append(uid)
                valid_user_indices.append(self.user_index_map[uid_int])

        if len(valid_user_ids) == 0:
            return {uid: [] for uid in user_ids}

        # All items index（1..n_items），0 yes padding
        all_item_indices = np.arange(1, self.n_items + 1, dtype="int64")
        n_items = len(all_item_indices)

        # make sure chunk size Reasonable
        if item_chunk_size is None or item_chunk_size <= 0:
            item_chunk_size = min(2048, n_items)
        else:
            item_chunk_size = min(item_chunk_size, n_items)
        
        # ensure userbatch sizeReasonable
        if user_batch_size is None or user_batch_size <= 0:
            user_batch_size = 100
        user_batch_size = min(user_batch_size, len(valid_user_ids))

        self.model.eval()
        if next(self.model.parameters()).device != self.device:
            self.model = self.model.to(self.device)

        recommendations_dict: Dict = {}
        
        # Pre-construct historical sequences for all users
        print(f"  Prepare user history sequence...")
        user_histories = {}
        for uid in valid_user_ids:
            user_histories[uid] = self._build_infer_history(uid)
        
        # Calculate the total number of batches
        n_user_batches = (len(valid_user_ids) + user_batch_size - 1) // user_batch_size
        n_item_chunks = (n_items + item_chunk_size - 1) // item_chunk_size
        total_operations = n_user_batches * n_item_chunks
        
        # Try usingtqdmshow progress
        try:
            from tqdm import tqdm
            use_tqdm = True
            pbar = tqdm(
                total=total_operations,
                desc="Batch recommendation generation",
                unit="batch",
                ncols=100,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
            )
        except ImportError:
            use_tqdm = False
            print(f"  will handle {n_user_batches} batch of users，per batch {n_item_chunks} itemschunks...")

        with torch.no_grad():
            # by userbatchdeal with
            for user_batch_start in range(0, len(valid_user_ids), user_batch_size):
                user_batch_end = min(user_batch_start + user_batch_size, len(valid_user_ids))
                batch_user_ids = valid_user_ids[user_batch_start:user_batch_end]
                batch_user_indices = valid_user_indices[user_batch_start:user_batch_end]
                
                if use_tqdm:
                    pbar.set_postfix({
                        'user': f'{user_batch_start+1}-{user_batch_end}/{len(valid_user_ids)}'
                    })
                
                # Build thebatchHistorical sequence tensor for all users [B, L]
                batch_histories = []
                for uid in batch_user_ids:
                    batch_histories.append(user_histories[uid])
                batch_hist_tensor = torch.tensor(
                    np.array(batch_histories), dtype=torch.long, device=self.device
                )  # [B, L]
                
                # for thisbatchAll users of accumulate points for all items（Block calculation）
                batch_user_scores = {uid: [] for uid in batch_user_ids}
                
                for item_start in range(0, n_items, item_chunk_size):
                    item_end = min(item_start + item_chunk_size, n_items)
                    chunk_item_indices = all_item_indices[item_start:item_end]
                    
                    item_tensor = torch.tensor(
                        chunk_item_indices, dtype=torch.long, device=self.device
                    )  # [C]
                    
                    n_items_chunk = item_tensor.size(0)
                    n_users_batch = len(batch_user_ids)
                    
                    # Build a batch of tensors: [B*C, ...]
                    user_tensor = torch.repeat_interleave(
                        torch.tensor(batch_user_indices, dtype=torch.long, device=self.device),
                        n_items_chunk
                    )  # [B*C]
                    
                    item_tensor_expanded = item_tensor.repeat(n_users_batch)  # [B*C]
                    
                    hist_tensor_expanded = batch_hist_tensor.repeat_interleave(
                        n_items_chunk, dim=0
                    )  # [B*C, L]
                    
                    # Get category information（if available）
                    category_tensor_expanded = None
                    if self.n_categories > 0 and self.item_category_map is not None:
                        category_indices_flat = []
                        for item_idx in chunk_item_indices:
                            # Try both integer and string types
                            item_id = self.index_item_map.get(item_idx, None)
                            if item_id is None:
                                item_id = self.index_item_map.get(str(item_idx), None)
                            if item_id is not None:
                                # Try both integer and string types
                                category_id = self.item_category_map.get(item_id, None)
                                if category_id is None:
                                    category_id = self.item_category_map.get(str(item_id), None)
                                if category_id is not None:
                                    cat_idx = self.category_index_map.get(category_id, 0)
                                else:
                                    cat_idx = 0
                            else:
                                cat_idx = 0
                            # Repeat the item's category for each user
                            category_indices_flat.extend([cat_idx] * n_users_batch)
                        category_tensor_expanded = torch.tensor(
                            category_indices_flat, dtype=torch.long, device=self.device
                        )  # [B*C]
                    
                    # Batch forward propagation
                    logits = self.model(user_tensor, item_tensor_expanded, hist_tensor_expanded, category_tensor_expanded)
                    scores_chunk = torch.sigmoid(logits).detach().cpu().numpy()  # [B*C]
                    
                    # Assign scores to individual users
                    scores_reshaped = scores_chunk.reshape(n_users_batch, n_items_chunk)
                    for i, uid in enumerate(batch_user_ids):
                        batch_user_scores[uid].extend(scores_reshaped[i].tolist())
                    
                    # Update progress bar
                    if use_tqdm:
                        pbar.update(1)
                
                # Build a recommendation list for each user
                for uid in batch_user_ids:
                    # build (item_id, score) list（Supports string and integer type keys）
                    recommendations = []
                    for i_idx, score in zip(all_item_indices, batch_user_scores[uid]):
                        # Try both integer and string types
                        item_id = self.index_item_map.get(i_idx, None)
                        if item_id is None:
                            item_id = self.index_item_map.get(str(i_idx), None)
                        if item_id is not None:
                            recommendations.append((item_id, float(score)))

                    # Exclude rated items（If provided）
                    exclude_rated = exclude_rated_dict.get(uid, True) if exclude_rated_dict else True
                    if exclude_rated and user_ratings_dict and uid in user_ratings_dict:
                        rated_items = set(user_ratings_dict[uid]["movieId"].values)
                        recommendations = [
                            (iid, s) for iid, s in recommendations if iid not in rated_items
                        ]

                    # Sort and take Top-N
                    recommendations.sort(key=lambda x: x[1], reverse=True)
                    recommendations_dict[uid] = recommendations[:n_recommendations]
        
        # Close progress bar
        if use_tqdm:
            pbar.close()

        # Returns an empty list for users not in the model
        for uid in user_ids:
            if uid not in recommendations_dict:
                recommendations_dict[uid] = []

        return recommendations_dict

    def evaluate(self, test_ratings: pd.DataFrame):
        """
        Rating prediction compatible with old interface RMSE（Not here OOD core indicators，just keep）。
        test_ratings: DataFrame with columns [userId, movieId, Rating]
        """
        preds = []
        actuals = []

        for _, row in test_ratings.iterrows():
            preds.append(self.predict(row["userId"], row["movieId"]))
            actuals.append(row["Rating"])

        rmse = np.sqrt(mean_squared_error(actuals, preds))
        print(f"\nDIN Model evaluation - RMSE: {rmse:.4f}")
        return rmse
    
    def save(self, filepath: str, save_format: str = 'csv'):
        """
        Save the model and all related state
        
        Args:
            filepath: save path（base path，A suffix will be added based on the format）
            save_format: save format，'csv' or 'pkl'
        """
        if self.model is None:
            raise ValueError("The model has not been trained yet，Unable to save")
        
        import os
        import pandas as pd
        
        base_dir = os.path.dirname(filepath) if os.path.dirname(filepath) else '.'
        base_name = os.path.splitext(os.path.basename(filepath))[0]
        os.makedirs(base_dir, exist_ok=True)
        
        if save_format == 'csv':
            # CSVFormat：pointDon'tSave model weights、Configuration and mapping
            # 1. Save model weights（.ptdocument）
            model_path = os.path.join(base_dir, f"{base_name}_model.pt")
            # If usedDataParallel，need to savemodule.state_dict()
            if hasattr(self, '_is_parallel') and self._is_parallel:
                state_dict = self.model.module.state_dict()
            else:
                state_dict = self.model.state_dict()
            torch.save(state_dict, model_path)
            print(f"Model weights have been saved to: {model_path}")
            
            # 2. Save configuration information（CSV）
            config_path = os.path.join(base_dir, f"{base_name}_config.csv")
            config_df = pd.DataFrame([{
                'n_users': self.n_users,
                'n_items': self.n_items,
                'embedding_dim': self.embedding_dim,
                'hidden_units': str(self.hidden_units),
                'learning_rate': self.learning_rate,
                'batch_size': self.batch_size,
                'n_epochs': self.n_epochs,
                'max_history_len': self.max_history_len,
            }])
            config_df.to_csv(config_path, index=False, encoding='utf-8-sig')
            print(f"Model configuration saved to: {config_path}")
            
            # 3. Save user mapping（CSV）
            if self.user_index_map:
                user_map_path = os.path.join(base_dir, f"{base_name}_user_map.csv")
                user_map_df = pd.DataFrame([
                    {'user_id': uid, 'user_index': idx} 
                    for uid, idx in self.user_index_map.items()
                ])
                user_map_df.to_csv(user_map_path, index=False, encoding='utf-8-sig')
                print(f"User mapping saved to: {user_map_path}")
            
            # 4. Save item map（CSV）
            if self.item_index_map:
                item_map_path = os.path.join(base_dir, f"{base_name}_item_map.csv")
                item_map_df = pd.DataFrame([
                    {'item_id': iid, 'item_index': idx} 
                    for iid, idx in self.item_index_map.items()
                ])
                item_map_df.to_csv(item_map_path, index=False, encoding='utf-8-sig')
                print(f"Item map saved to: {item_map_path}")
            
            # 5. Save user history（CSV）
            if self.user_history:
                history_path = os.path.join(base_dir, f"{base_name}_user_history.csv")
                history_rows = []
                for uid, hist in self.user_history.items():
                    history_rows.append({
                        'user_id': uid,
                        'history': ','.join(map(str, hist)) if hist else ''
                    })
                history_df = pd.DataFrame(history_rows)
                history_df.to_csv(history_path, index=False, encoding='utf-8-sig')
                print(f"User history has been saved to: {history_path}")
            
            # 6. Save category map（CSV）- critical fix：Make sure the category mapping is saved
            if self.item_category_map is not None and len(self.item_category_map) > 0:
                category_map_path = os.path.join(base_dir, f"{base_name}_category_map.csv")
                category_map_df = pd.DataFrame([
                    {'item_id': iid, 'category_id': cat_id} 
                    for iid, cat_id in self.item_category_map.items()
                ])
                category_map_df.to_csv(category_map_path, index=False, encoding='utf-8-sig')
                print(f"Category mapping saved to: {category_map_path} (Include {len(self.item_category_map)} items)")
            elif self.n_categories > 0:
                # If category features are configured but there is no category mapping，issue warning
                print(f"warn: Configured category characteristics (n_categories={self.n_categories})，but item_category_map is empty，Category mapping not saved")
            
            # 7. Update configuration n_categories（If not saved before）
            if 'n_categories' not in config_df.columns:
                config_df['n_categories'] = self.n_categories
                config_df.to_csv(config_path, index=False, encoding='utf-8-sig')
                print(f"Configuration updated，Add to n_categories={self.n_categories}")
            
            print(f"All files have been saved to: {base_dir}")
            
        else:
            # PKLFormat（backwards compatible）
            checkpoint = {
                'model_state_dict': self.model.module.state_dict() if (hasattr(self, '_is_parallel') and self._is_parallel) else self.model.state_dict(),
                'user_index_map': self.user_index_map,
                'item_index_map': self.item_index_map,
                'index_user_map': self.index_user_map,
                'index_item_map': self.index_item_map,
                'user_history': self.user_history,
                'n_users': self.n_users,
                'n_items': self.n_items,
                'embedding_dim': self.embedding_dim,
                'hidden_units': self.hidden_units,
                'learning_rate': self.learning_rate,
                'batch_size': self.batch_size,
                'n_epochs': self.n_epochs,
                'max_history_len': self.max_history_len,
            }
            pkl_path = filepath if filepath.endswith('.pkl') else f"{filepath}.pkl"
            torch.save(checkpoint, pkl_path)
            print(f"Model saved to: {pkl_path}")
    
    def load(self, filepath: str):
        """
        Load the model and all related state（supportCSVandPKLFormat）
        
        Args:
            filepath: Load path（base path，Will automatically detect the format）
        """
        import os
        import pandas as pd
        
        base_dir = os.path.dirname(filepath) if os.path.dirname(filepath) else '.'
        base_name = os.path.splitext(os.path.basename(filepath))[0]
        
        # Check save format：Prioritize detectionCSVFormat
        config_path = os.path.join(base_dir, f"{base_name}_config.csv")
        model_path = os.path.join(base_dir, f"{base_name}_model.pt")
        
        if os.path.exists(config_path) and os.path.exists(model_path):
            # CSVformat loading
            print(f"detectedCSVFormat，from {base_dir} load...")
            
            # 1. Load configuration
            config_df = pd.read_csv(config_path)
            config = config_df.iloc[0]
            # First read the value in the configuration（may not be accurate）
            config_embedding_dim = int(config['embedding_dim'])
            self.hidden_units = eval(config['hidden_units'])  # Safety：from our own files
            self.learning_rate = float(config['learning_rate'])
            self.batch_size = int(config['batch_size'])
            self.n_epochs = int(config['n_epochs'])
            self.max_history_len = int(config['max_history_len'])
            self.n_users = int(config['n_users'])
            self.n_items = int(config['n_items'])
            # read n_categories（if exists）
            self.n_categories = int(config.get('n_categories', 0)) if 'n_categories' in config else 0
            
            # 2. Load user mapping
            user_map_path = os.path.join(base_dir, f"{base_name}_user_map.csv")
            if os.path.exists(user_map_path):
                user_map_df = pd.read_csv(user_map_path)
                self.user_index_map = {str(row['user_id']): int(row['user_index']) 
                                     for _, row in user_map_df.iterrows()}
                self.index_user_map = {idx: uid for uid, idx in self.user_index_map.items()}
            
            # 3. Load item map
            item_map_path = os.path.join(base_dir, f"{base_name}_item_map.csv")
            if os.path.exists(item_map_path):
                item_map_df = pd.read_csv(item_map_path)
                self.item_index_map = {int(row['item_id']): int(row['item_index']) 
                                     for _, row in item_map_df.iterrows()}
                self.index_item_map = {idx: iid for iid, idx in self.item_index_map.items()}
            
            # 4. Load user history
            history_path = os.path.join(base_dir, f"{base_name}_user_history.csv")
            if os.path.exists(history_path):
                history_df = pd.read_csv(history_path)
                self.user_history = {}
                for _, row in history_df.iterrows():
                    uid = str(row['user_id'])
                    hist_str = row['history']
                    if pd.notna(hist_str) and hist_str:
                        self.user_history[uid] = [int(x) for x in hist_str.split(',')]
                    else:
                        self.user_history[uid] = []
            
            # 5. Infer actual model parameters from checkpoints
            state_dict = torch.load(model_path, map_location=self.device)
            
            # from state_dict Infer whether categorical features are used（You must first judge this）
            has_category = 'category_embedding.weight' in state_dict
            
            # from state_dict infer actual embedding_dim
            # Notice：user_embedding.weight.shape[1] yes emb_dim（Dimensions per serving），Not always embedding_dim
            if 'user_embedding.weight' in state_dict:
                actual_emb_dim = state_dict['user_embedding.weight'].shape[1]  # These are the dimensions of each serving
                
                # Depending on whether to use categorical features，Calculate the total embedding_dim
                # If using categories：embedding_dim = emb_dim * 4
                # If you don't use categories：embedding_dim = emb_dim * 3
                if has_category:
                    inferred_embedding_dim = actual_emb_dim * 4
                else:
                    inferred_embedding_dim = actual_emb_dim * 3
                
                # If the inferred value is inconsistent with the configuration，Use inferred values
                if inferred_embedding_dim != config_embedding_dim:
                    print(f"  warn: in configuration embedding_dim={config_embedding_dim} inconsistent with checkpoint，Use checkpoint values {inferred_embedding_dim} (emb_dim={actual_emb_dim}, Usage categories={has_category})")
                    self.embedding_dim = inferred_embedding_dim
                else:
                    self.embedding_dim = config_embedding_dim
            else:
                self.embedding_dim = config_embedding_dim
            
            # from state_dict infer n_categories
            if has_category and self.n_categories == 0:
                # If the checkpoint has class characteristics but not in the configuration，try to start from category_embedding infer
                if 'category_embedding.weight' in state_dict:
                    # category_embedding The dimensions are n_categories + 1（Includepadding）
                    cat_emb_size = state_dict['category_embedding.weight'].shape[0]
                    inferred_n_categories = cat_emb_size - 1
                    print(f"  warn: Checkpoints contain categorical features，But in configuration n_categories=0，Inferred as {inferred_n_categories}")
                    self.n_categories = inferred_n_categories
            elif not has_category and self.n_categories > 0:
                # If there are categories in the configuration but not in the checkpoint，Use configured value（But the model won't use the categories）
                print(f"  warn: Configuring n_categories={self.n_categories}，But the checkpoint does not contain categorical features，Category features will not be used")
                self.n_categories = 0
            
            # 6. Rebuild the model and load the weights
            self.model = DINModel(
                n_users=self.n_users,
                n_items=self.n_items,
                embedding_dim=self.embedding_dim,
                hidden_units=self.hidden_units,
                drop=0.2,
                n_categories=self.n_categories if has_category else 0
            ).to(self.device)
            
            # Load weights（use strict=False to accommodate partial mismatches）
            try:
                self.model.load_state_dict(state_dict, strict=True)
            except RuntimeError as e:
                # If strict loading fails，Try non-strict loading（Ignore unmatched keys）
                print(f"  warn: Strict loading failed，Try non-strict loading: {e}")
                missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
                if missing_keys:
                    print(f"  missing key: {missing_keys}")
                if unexpected_keys:
                    print(f"  unexpected key: {unexpected_keys}")
            
            self.model.eval()
            self._is_parallel = False
            
            # Load class map（If categorical features are used）
            if self.n_categories > 0:
                category_map_path = os.path.join(base_dir, f"{base_name}_category_map.csv")
                if os.path.exists(category_map_path):
                    category_map_df = pd.read_csv(category_map_path)
                    self.item_category_map = {int(row['item_id']): int(row['category_id']) 
                                            for _, row in category_map_df.iterrows()}
                    # build category_index_map
                    unique_categories = set(self.item_category_map.values())
                    self.category_index_map = {cat_id: idx + 1 for idx, cat_id in enumerate(sorted(unique_categories))}
                    # make sure n_categories Consistent with the actual number of categories
                    if len(unique_categories) != self.n_categories:
                        print(f"  warn: in configuration n_categories={self.n_categories} with the number of categories in the category map {len(unique_categories)} inconsistent，Use actual number of categories")
                        self.n_categories = len(unique_categories)
                else:
                    print(f"  warn: Category features were used but no category mapping file was found {category_map_path}")
            
            print(f"Model has been changed from {base_dir} load（CSVFormat）")
            
        else:
            # PKLformat loading（backwards compatible）
            checkpoint = torch.load(filepath, map_location=self.device)
            
            # Restore configuration parameters
            self.embedding_dim = checkpoint['embedding_dim']
            self.hidden_units = checkpoint['hidden_units']
            self.learning_rate = checkpoint['learning_rate']
            self.batch_size = checkpoint['batch_size']
            self.n_epochs = checkpoint['n_epochs']
            self.max_history_len = checkpoint['max_history_len']
            
            # restore mapping
            self.user_index_map = checkpoint['user_index_map']
            self.item_index_map = checkpoint['item_index_map']
            self.index_user_map = checkpoint['index_user_map']
            self.index_item_map = checkpoint['index_item_map']
            self.user_history = checkpoint['user_history']
            self.n_users = checkpoint['n_users']
            self.n_items = checkpoint['n_items']
            
            # Restore class mapping（if exists）- critical fix：Make sure the class map is loaded
            self.item_category_map = checkpoint.get('item_category_map', None)
            self.category_index_map = checkpoint.get('category_index_map', None)
            self.n_categories = checkpoint.get('n_categories', 0)
            
            # Rebuild model
            self.model = DINModel(
                n_users=self.n_users,
                n_items=self.n_items,
                embedding_dim=self.embedding_dim,
                hidden_units=self.hidden_units,
                drop=0.2,
                n_categories=self.n_categories  # critical fix：Number of categories passed in
            ).to(self.device)
            
            # Load model weights
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            self._is_parallel = False
            
            if self.item_category_map is not None:
                print(f"Model has been changed from {filepath} load（PKLFormat），Contains category mapping ({len(self.item_category_map)} items, {self.n_categories} categories）")
            else:
                print(f"Model has been changed from {filepath} load（PKLFormat）")