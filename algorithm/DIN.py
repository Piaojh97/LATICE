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
    Data Adaptive Activation Function in DIN，近似 CoLLM 中 RecEncoder_DIN 的实现。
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
        # BatchNorm在batch_size=1时会报错，需要特殊处理
        batch_size = x.size(0)
        if batch_size == 1:
            # batch_size=1时，使用eval模式或者跳过BatchNorm
            # 临时切换到eval模式，使用running_mean和running_var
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
            # 恢复原来的训练状态
            if was_training:
                self.bn.train()
        else:
            # 正常情况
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
    与 CoLLM 中 FullyConnectedLayer 类似的多层感知机模块。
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
    DIN 中的局部激活单元，建模 target item 与历史行为的细粒度交互。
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
    基于注意力的序列池化层，与 CoLLM 版本思想一致。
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
        mask: [B,T] ，为 True 的位置会被置 0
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
    简单的 DIN 训练数据集：
    - user_ids: [N]
    - item_ids: [N]
    - labels:   [N]
    - histories: [N, max_len]  (用 0 作为 padding 的 item id)
    - category_ids: [N]  (可选，类别id，0为padding)
    - history_category_dist: [N, n_categories]  (可选，用户历史类别分布，归一化的向量)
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
    更接近 CoLLM 中 RecEncoder_DIN 的 DIN 模型：
    - 使用 Dice 激活、多层感知机和 AttentionSequencePoolingLayer；
    - 输入为 (user_ids, item_ids, histories, category_ids)，histories 为 item index 序列，0 为 padding。
    - 支持类别特征（level_1_id）
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 16,
        hidden_units=None,
        drop: float = 0.2,
        n_categories: int = 0,  # 类别数量，0表示不使用类别
    ):
        super().__init__()
        if hidden_units is None:
            hidden_units = [200, 80]

        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.n_categories = n_categories
        self.use_category = n_categories > 0

        # 与 RecEncoder_DIN 类似，将总 embedding_dim 分成多份
        # 如果使用类别，分成4份（user, item, history, category），否则3份
        if self.use_category:
            self.emb_dim = embedding_dim // 4
        else:
            self.emb_dim = embedding_dim // 3

        # 用户、目标物品、历史物品的 embedding
        self.user_embedding = nn.Embedding(n_users, self.emb_dim)
        # item 以 0 作为 padding id，所以尺寸为 n_items + 1
        self.item_embedding = nn.Embedding(n_items + 1, self.emb_dim, padding_idx=0)
        self.history_embedding = nn.Embedding(n_items + 1, self.emb_dim, padding_idx=0)
        
        # 类别embedding（如果使用类别）
        if self.use_category:
            # category 以 0 作为 padding id
            self.category_embedding = nn.Embedding(n_categories + 1, self.emb_dim, padding_idx=0)

        # 注意力池化层
        self.attn = AttentionSequencePoolingLayer(embedding_dim=self.emb_dim)

        # 历史类别分布特征映射层（如果使用类别）
        # 将历史类别分布（n_categories维）映射到emb_dim维
        if self.use_category:
            self.history_category_proj = nn.Linear(n_categories, self.emb_dim)
        else:
            self.history_category_proj = None
        
        # 全连接层（Dice 激活）
        # 如果使用类别和历史类别分布：输入为 [item_emb, attn_hist, user_emb, category_emb, history_cat_dist_emb] 共 5 * emb_dim
        # 如果只使用类别：输入为 [item_emb, attn_hist, user_emb, category_emb] 共 4 * emb_dim
        # 否则：输入为 [item_emb, attn_hist, user_emb] 共 3 * emb_dim
        if self.use_category:
            # 基础4个特征 + 历史类别分布特征
            fc_input_size = self.emb_dim * 5
        else:
            fc_input_size = self.emb_dim * 3
            
        self.fc_layer = FullyConnectedLayer(
            input_size=fc_input_size,
            hidden_unit=hidden_units + [1],  # CoLLM使用[200,80,1]，最后1是输出维度
            batch_norm=False,
            sigmoid=False,  # 移除sigmoid，返回logits，使用BCEWithLogitsLoss
            activation="dice",
            dropout=drop,
            dice_dim=2,
        )

        self._init_weights()

    def _init_weights(self):
        # 参考 RecEncoder_DIN 的初始化方式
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
            histories: [B, L]  历史物品 id 序列，0 为 padding
            category_ids: [B] 类别id，可选，如果为None且use_category=True则使用0（padding）
            history_category_dist: [B, n_categories] 用户历史类别分布，可选
        Returns:
            logits: [B]，logits值（未经过sigmoid），用于BCEWithLogitsLoss和AUC计算
        """
        # 基础 embedding
        user_emb = self.user_embedding(user_ids)  # [B, D]
        item_emb = self.item_embedding(item_ids)  # [B, D]

        # 历史物品嵌入 [B, L, D]
        hist_emb = self.history_embedding(histories)

        # mask：历史为 0 的位置视为 padding
        mask = histories.eq(0)  # [B,L]

        # 注意：AttentionSequencePoolingLayer 期望 query_ad 形状为 [B,1,D]
        browse_atten = self.attn(item_emb.unsqueeze(1), hist_emb, mask=mask)  # [B,1,D]

        # 拼接特征
        if self.use_category:
            # 如果提供了category_ids，使用它们；否则使用0（padding）
            if category_ids is None:
                category_ids = torch.zeros_like(item_ids)
            category_emb = self.category_embedding(category_ids)  # [B, D]
            
            # 处理历史类别分布特征
            if history_category_dist is not None and self.history_category_proj is not None:
                # 将历史类别分布映射到embedding维度
                history_cat_emb = self.history_category_proj(history_category_dist)  # [B, D]
                # 拼接特征 [item_emb, att_hist, user_emb, category_emb, history_cat_emb]
                concat_feature = torch.cat(
                    [item_emb, browse_atten.squeeze(1), user_emb, category_emb, history_cat_emb],
                    dim=-1,
                )  # [B, 5D]
            else:
                # 如果没有历史类别分布，使用零向量
                if self.history_category_proj is not None:
                    # 创建零向量作为历史类别分布
                    batch_size = user_ids.size(0)
                    zero_dist = torch.zeros(batch_size, self.n_categories, device=user_ids.device, dtype=torch.float32)
                    history_cat_emb = self.history_category_proj(zero_dist)  # [B, D]
                    concat_feature = torch.cat(
                        [item_emb, browse_atten.squeeze(1), user_emb, category_emb, history_cat_emb],
                        dim=-1,
                    )  # [B, 5D]
                else:
                    # 拼接特征 [item_emb, att_hist, user_emb, category_emb]
                    concat_feature = torch.cat(
                        [item_emb, browse_atten.squeeze(1), user_emb, category_emb],
                        dim=-1,
                    )  # [B, 4D]
        else:
            # 拼接特征 [item_emb, att_hist, user_emb]
            concat_feature = torch.cat(
                [item_emb, browse_atten.squeeze(1), user_emb],
                dim=-1,
            )  # [B, 3D]

        # 返回logits（未经过sigmoid），用于BCEWithLogitsLoss和AUC计算
        out = self.fc_layer(concat_feature).squeeze(-1)
        return out


class DINRecommender:
    """
    DIN 推荐器：
    - 训练时使用 (user, item, label, history) 做二分类；
    - 预测时给出用户点击该 item 的得分（sigmoid(logit)）。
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
        
        # 类别相关
        self.item_category_map = None  # {item_id: category_id}
        self.category_index_map = None  # {category_id: category_idx}
        self.n_categories = 0

        # 训练阶段统计的每个用户的正反馈历史（用 item index 表示）
        self.user_history = {}

    def _build_mappings(self, df: pd.DataFrame, item_category_map: Optional[dict] = None):
        """
        根据给定的 DataFrame 构建 userId / movieId 到 索引 的映射。
        为了在 valid/test 中也支持冷启动用户，建议传入 train+valid+test 的拼接。
        
        Args:
            df: 数据DataFrame
            item_category_map: 物品到类别的映射 {item_id: category_id}，可选
        """
        # 统一转换为字符串类型以便排序（避免混合类型导致的排序错误）
        user_ids = sorted([str(uid) for uid in df["userId"].unique().tolist()])
        item_ids = sorted([str(iid) for iid in df["movieId"].unique().tolist()])

        self.user_index_map = {uid: idx for idx, uid in enumerate(user_ids)}
        self.index_user_map = {idx: uid for uid, idx in self.user_index_map.items()}

        # item 从 1 开始编号，0 预留给 padding
        self.item_index_map = {iid: idx + 1 for idx, iid in enumerate(item_ids)}
        self.index_item_map = {idx: iid for iid, idx in self.item_index_map.items()}

        self.n_users = len(user_ids)
        self.n_items = len(item_ids)
        
        # 构建类别映射
        self.item_category_map = item_category_map
        if item_category_map is not None and len(item_category_map) > 0:
            # 获取所有唯一的类别ID
            unique_categories = sorted(set(item_category_map.values()))
            # 类别从1开始编号，0预留给padding
            self.category_index_map = {cat_id: idx + 1 for idx, cat_id in enumerate(unique_categories)}
            self.n_categories = len(unique_categories)
        else:
            self.category_index_map = {}
            self.n_categories = 0

    def _build_train_dataset(self, train_df: pd.DataFrame) -> DINDataset:
        """
        从 train_df 构建 DIN 训练样本：
        - 历史序列只使用 label == 1 的正反馈；
        - 历史按时间排序，截断到 max_history_len。
        - 包含类别信息（如果可用）
        - 包含用户历史类别分布（如果可用）
        """
        # 复制并按用户 + 时间排序，保证时间顺序
        df = train_df.sort_values(["userId", "Timestamp"])

        user_list = []
        item_list = []
        label_list = []
        history_list = []
        category_list = [] if self.n_categories > 0 else None
        history_category_dist_list = [] if self.n_categories > 0 else None

        # 为每个用户维护一个正反馈 history（用 item index）
        self.user_history = {}

        for uid, group in df.groupby("userId"):
            history = []  # 历史物品index列表
            history_item_ids = []  # 历史物品ID列表（用于计算类别分布）
            
            # 统一转换为字符串类型以便查找
            uid_str = str(uid)
            
            for _, row in group.iterrows():
                u_idx = self.user_index_map.get(uid_str, None)
                item_id_str = str(row["movieId"])
                i_idx = self.item_index_map.get(item_id_str, None)
                if u_idx is None or i_idx is None:
                    continue

                # 构造当前样本
                # history 只截取最后 max_history_len 个
                if len(history) == 0:
                    hist_indices = [0] * self.max_history_len
                else:
                    hist_trunc = history[-self.max_history_len :]
                    hist_indices = [0] * (self.max_history_len - len(hist_trunc)) + hist_trunc

                user_list.append(u_idx)
                item_list.append(i_idx)
                label_list.append(int(row["label"]))
                history_list.append(hist_indices)
                
                # 添加目标物品的类别信息
                if category_list is not None:
                    item_id = row["movieId"]
                    # item_category_map的key可能是整数或字符串，需要尝试两种类型
                    category_id = self.item_category_map.get(item_id, None)
                    if category_id is None:
                        category_id = self.item_category_map.get(item_id_str, None)
                    if category_id is not None:
                        cat_idx = self.category_index_map.get(category_id, 0)  # 0为padding
                    else:
                        cat_idx = 0
                    category_list.append(cat_idx)
                
                # 计算用户历史类别分布
                if history_category_dist_list is not None:
                    # 计算当前历史中各类别的分布
                    category_counts = np.zeros(self.n_categories, dtype=np.float32)
                    
                    # 从历史物品ID中统计类别
                    for hist_item_id in history_item_ids[-self.max_history_len:]:  # 只考虑最近的历史
                        # item_category_map的key可能是整数或字符串，需要尝试两种类型
                        hist_category_id = self.item_category_map.get(hist_item_id, None)
                        if hist_category_id is None:
                            hist_category_id = self.item_category_map.get(str(hist_item_id), None)
                        if hist_category_id is not None:
                            hist_cat_idx = self.category_index_map.get(hist_category_id, 0)
                            if hist_cat_idx > 0:  # 0是padding，不计算
                                # 类别索引从1开始，所以需要减1
                                category_counts[hist_cat_idx - 1] += 1.0
                    
                    # 归一化：如果历史中有类别，则归一化；否则使用均匀分布
                    total = category_counts.sum()
                    if total > 0:
                        category_dist = category_counts / total
                    else:
                        # 如果没有历史，使用均匀分布（所有类别等权重）
                        category_dist = np.ones(self.n_categories, dtype=np.float32) / self.n_categories
                    
                    history_category_dist_list.append(category_dist)

                # 如果当前是正样本，则加入历史
                if int(row["label"]) == 1:
                    history.append(i_idx)
                    history_item_ids.append(row["movieId"])

            # 记录最终的用户历史（训练结束时）
            # 使用字符串key以保持一致性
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
        训练 DIN 模型。

        Args:
            train_df: 训练集 DataFrame，至少包含列 userId, movieId, label, Timestamp。
            full_df:  可选，train+valid+test 的拼接，用于构建完整的 id 映射。
            writer: TensorBoard SummaryWriter对象，用于记录训练过程
            use_multigpu: 是否使用多GPU数据并行（None表示自动检测）
            item_category_map: 物品到类别的映射 {item_id: category_id}，可选
        """
        print(
            f"开始训练 DIN 模型 (embedding_dim={self.embedding_dim}, "
            f"hidden_units={self.hidden_units}, epochs={self.n_epochs})..."
        )
        print(f"使用设备: {self.device}")
        
        if item_category_map is not None and len(item_category_map) > 0:
            print(f"使用类别特征: {len(set(item_category_map.values()))} 个类别")

        if full_df is None:
            full_df = train_df

        # 1. 构建 id 映射（包括类别映射）
        self._build_mappings(full_df, item_category_map=item_category_map)

        # 2. 构建训练数据集
        train_dataset = self._build_train_dataset(train_df)
        
        # 设置DataLoader参数：优化数据加载性能
        # 对于大规模数据和GPU训练，优化worker数量
        # 注意：服务器有64个工作进程，这里设置合理的worker数量
        # 由于可能并行运行多个训练任务，每个任务使用较少的worker以避免资源竞争
        num_workers = min(8, (os.cpu_count() or 1) // 8)  # 每个任务使用最多8个worker，留出资源给其他任务
        num_workers = max(0, num_workers)  # 至少为0（主进程）
        pin_memory = torch.cuda.is_available()  # GPU可用时使用pin_memory加速
        persistent_workers = num_workers > 0  # 如果使用worker，启用persistent workers
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=4 if num_workers > 0 else None,  # 增加预取数量
            drop_last=True  # 丢弃最后一个不完整的batch，避免batch_size=1导致BatchNorm错误
        )

        # 3. 构建模型
        print("正在初始化模型...")
        self.model = DINModel(
            n_users=self.n_users,
            n_items=self.n_items,
            embedding_dim=self.embedding_dim,
            hidden_units=self.hidden_units,
            drop=0.2,  # CoLLM使用drop=0.2
            n_categories=self.n_categories,  # 传入类别数量
        ).to(self.device)
        if self.n_categories > 0:
            print(f"模型初始化完成（包含类别特征，{self.n_categories}个类别）")
        else:
            print("模型初始化完成（未使用类别特征）")
        
        # 支持多GPU数据并行
        if use_multigpu is None:
            # 自动检测：只有在有多个GPU且batch_size足够大时才使用
            use_multigpu = (torch.cuda.device_count() > 1) and (self.batch_size >= 8)
        elif use_multigpu is False:
            # 明确禁用多GPU
            use_multigpu = False
        
        # 如果明确设置为False或只有1个GPU，强制使用单GPU
        if use_multigpu is False or torch.cuda.device_count() <= 1:
            if torch.cuda.device_count() > 1 and use_multigpu is False:
                print(f"检测到 {torch.cuda.device_count()} 个GPU，但已明确禁用多GPU，使用单GPU训练")
            elif torch.cuda.device_count() <= 1:
                print("使用单GPU训练")
            self._is_parallel = False
        elif use_multigpu and torch.cuda.device_count() > 1:
            print(f"检测到 {torch.cuda.device_count()} 个GPU，尝试使用数据并行训练")
            print("正在配置DataParallel...")
            try:
                # DataParallel使用device_ids[0]作为主设备，所以确保模型在cuda:0上
                # 如果当前设备不是cuda:0，先移动到cuda:0
                primary_device = torch.device("cuda:0")
                if self.device != primary_device:
                    print(f"将模型从 {self.device} 移动到 {primary_device} 以兼容DataParallel")
                    self.model = self.model.to(primary_device)
                    self.device = primary_device
                
                # 创建DataParallel，主设备使用cuda:0
                self.model = torch.nn.DataParallel(
                    self.model, 
                    device_ids=list(range(torch.cuda.device_count())),
                    output_device=primary_device  # DataParallel的主设备
                )
                self._is_parallel = True
                print("DataParallel配置完成")
                # 进行一次dummy forward pass来初始化DataParallel
                print("正在进行DataParallel初始化（可能需要一些时间）...")
                dummy_user = torch.zeros(1, dtype=torch.long, device=self.device)
                dummy_item = torch.ones(1, dtype=torch.long, device=self.device)
                dummy_hist = torch.zeros(1, self.max_history_len, dtype=torch.long, device=self.device)
                dummy_category = torch.zeros(1, dtype=torch.long, device=self.device) if self.n_categories > 0 else None
                dummy_history_cat_dist = torch.zeros(1, self.n_categories, dtype=torch.float32, device=self.device) if self.n_categories > 0 else None
                with torch.no_grad():
                    _ = self.model(dummy_user, dummy_item, dummy_hist, dummy_category, dummy_history_cat_dist)
                torch.cuda.synchronize()  # 等待GPU操作完成
                print("DataParallel初始化完成，准备开始训练")
            except Exception as e:
                print(f"DataParallel初始化失败: {e}")
                print(f"错误详情: {type(e).__name__}: {str(e)}")
                print("回退到单GPU训练...")
                # 确保模型回到单GPU模式
                if hasattr(self.model, 'module'):
                    self.model = self.model.module
                self._is_parallel = False
                # 确保模型在正确的设备上
                self.model = self.model.to(self.device)
                print("已切换到单GPU模式")

        # CoLLM使用weight_decay=1e-3（从配置文件看到）
        print("正在初始化优化器...")
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-3)
        # 使用BCEWithLogitsLoss（在AMP下安全，且数值更稳定）
        # 注意：模型现在返回logits而不是概率值
        criterion = nn.BCEWithLogitsLoss()
        
        # 启用混合精度训练以加速（如果GPU支持）
        use_amp = torch.cuda.is_available() and hasattr(torch.cuda, 'amp')
        if use_amp:
            print("启用混合精度训练（AMP）以加速")
            scaler = torch.cuda.amp.GradScaler()
        else:
            scaler = None
        print("优化器初始化完成")

        # 添加学习率调度器（修复假收敛问题）
        # 问题：固定的warmup_steps=200对于20个epoch来说太小，导致学习率衰减过快
        # 解决：根据总步数动态调整warmup，对于少量epoch使用线性衰减而不是cosine衰减
        iters_per_epoch = len(train_loader)
        total_steps = self.n_epochs * iters_per_epoch
        
        init_lr = self.learning_rate  # 1e-3
        min_lr = 8e-5
        warmup_start_lr = 1e-5
        
        # 对于20个epoch或更少，使用更保守的学习率调度
        if self.n_epochs <= 20:
            # 使用总步数的5%作为warmup（最多2000步），确保有足够的warmup时间
            warmup_steps = min(int(total_steps * 0.05), 2000)
            # 对于少量epoch，使用更小的最小学习率，或者保持更高的学习率
            # min_lr = init_lr * 0.1  # 可选：只衰减到初始学习率的10%
        else:
            # 对于更多epoch，使用原来的配置
            warmup_steps = min(200, int(total_steps * 0.01))
        
        print(f"训练配置:")
        print(f"  - 总样本数: {len(train_dataset)}")
        print(f"  - Batch大小: {self.batch_size}")
        print(f"  - 每个epoch的batch数: {iters_per_epoch}")
        print(f"  - 总epoch数: {self.n_epochs}")
        print(f"  - 设备: {self.device}")
        print(f"  - 数据并行: {'是' if self._is_parallel else '否'}")

        # 4. 训练循环
        print("\n开始训练循环...")
        self.model.train()
        for epoch in range(self.n_epochs):
            total_loss = 0.0
            n_batches = 0
            
            print(f"\nEpoch {epoch + 1}/{self.n_epochs} 开始...")

            # 使用tqdm显示进度条（可选，如果需要）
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
                # 计算当前步数
                cur_step = epoch * iters_per_epoch + batch_idx
                
                # 更新学习率（修复假收敛：使用更保守的调度策略）
                # 对于20个epoch，使用线性衰减而不是cosine衰减，或者使用更慢的衰减
                if batch_idx % 5 == 0:  # 每5个batch更新一次学习率
                    if cur_step < warmup_steps:
                        # Warmup阶段：线性增长
                        lr = warmup_start_lr + (init_lr - warmup_start_lr) * cur_step / max(warmup_steps, 1)
                    else:
                        # 对于少量epoch，使用线性衰减而不是cosine衰减，保持更强的学习能力
                        if self.n_epochs <= 20:
                            # 线性衰减：从init_lr线性衰减到min_lr
                            decay_steps = total_steps - warmup_steps
                            progress = (cur_step - warmup_steps) / max(decay_steps, 1)
                            lr = init_lr - (init_lr - min_lr) * progress
                        else:
                            # 对于更多epoch，使用cosine衰减
                            decay_steps = total_steps - warmup_steps
                            progress = (cur_step - warmup_steps) / max(decay_steps, 1)
                            lr = (init_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress)) + min_lr
                    
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = lr

                # 处理batch，支持有无类别信息和历史类别分布
                if len(batch) == 6:
                    # 有类别信息和历史类别分布
                    user_ids, item_ids, labels, histories, category_ids, history_category_dist = batch
                    category_ids = category_ids.to(self.device, non_blocking=True)
                    history_category_dist = history_category_dist.to(self.device, non_blocking=True)
                elif len(batch) == 5:
                    # 有类别信息，但无历史类别分布
                    user_ids, item_ids, labels, histories, category_ids = batch
                    category_ids = category_ids.to(self.device, non_blocking=True)
                    history_category_dist = None
                else:
                    # 无类别信息
                    user_ids, item_ids, labels, histories = batch
                    category_ids = None
                    history_category_dist = None
                
                user_ids = user_ids.to(self.device, non_blocking=True)
                item_ids = item_ids.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                histories = histories.to(self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)  # 使用set_to_none=True以加速
                
                # 使用混合精度训练
                if use_amp and scaler is not None:
                    with torch.cuda.amp.autocast():
                        # 模型输出logits（未经过sigmoid）
                        logits = self.model(user_ids, item_ids, histories, category_ids, history_category_dist)
                        loss = criterion(logits, labels)
                    
                    scaler.scale(loss).backward()
                    # 梯度裁剪（可选，有助于稳定训练）
                    scaler.unscale_(optimizer)
                    # 获取模型参数（考虑DataParallel）
                    model_params = self.model.module.parameters() if hasattr(self, '_is_parallel') and self._is_parallel else self.model.parameters()
                    torch.nn.utils.clip_grad_norm_(model_params, max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    # 模型输出logits（未经过sigmoid）
                    logits = self.model(user_ids, item_ids, histories, category_ids, history_category_dist)
                    loss = criterion(logits, labels)
                    loss.backward()
                    # 梯度裁剪
                    model_params = self.model.module.parameters() if hasattr(self, '_is_parallel') and self._is_parallel else self.model.parameters()
                    torch.nn.utils.clip_grad_norm_(model_params, max_norm=1.0)
                    optimizer.step()

                loss_value = loss.item()
                total_loss += loss_value
                n_batches += 1
                
                # 更新tqdm进度条信息（每10个batch更新一次，减少开销）
                if use_tqdm and (batch_idx + 1) % 10 == 0:
                    avg_loss = total_loss / n_batches
                    current_lr = optimizer.param_groups[0]['lr']
                    batch_iterator.set_postfix({
                        'loss': f'{avg_loss:.4f}',
                        'lr': f'{current_lr:.2e}'
                    })
                
                # 每100个batch输出一次进度（减少打印开销，tqdm会自动更新）
                if (batch_idx + 1) % 100 == 0 and not use_tqdm:
                    current_loss = total_loss / n_batches
                    current_lr = optimizer.param_groups[0]['lr']
                    print(f"  Batch {batch_idx + 1}/{iters_per_epoch}, Avg Loss: {current_loss:.4f}, LR: {current_lr:.6f}")

            avg_loss = total_loss / max(n_batches, 1)
            current_lr = optimizer.param_groups[0]['lr']
            
            # 关闭tqdm进度条并显示最终信息
            if use_tqdm:
                batch_iterator.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'lr': f'{current_lr:.2e}',
                    'status': '完成'
                })
                batch_iterator.close()
            
            print(f"Epoch {epoch + 1}/{self.n_epochs} 完成, Loss: {avg_loss:.4f}, LR: {current_lr:.6f}")
            
            # 记录到TensorBoard
            if writer is not None:
                writer.add_scalar('Train/Loss', avg_loss, epoch + 1)
                writer.add_scalar('Train/LearningRate', current_lr, epoch + 1)

        print("DIN 模型训练完成!")

    def update_user_history(self, df: pd.DataFrame):
        """
        更新用户历史序列，添加新数据中的正反馈（用于评估时包含验证集的正样本）。
        按照时间顺序构建历史序列，与训练时的逻辑保持一致。
        
        Args:
            df: DataFrame，需包含列 userId, movieId, label, Timestamp
        """
        if self.user_history is None:
            self.user_history = {}
        
        if self.user_index_map is None or self.item_index_map is None:
            return
        
        # 按用户和时间排序
        df = df.sort_values(["userId", "Timestamp"])
        
        for uid, group in df.groupby("userId"):
            # 尝试字符串和整数两种key
            uid_str = str(uid)
            uid_int = uid
            
            # 检查用户是否在映射中
            if uid_str not in self.user_index_map and uid_int not in self.user_index_map:
                continue
            
            # 获取该用户当前的历史（如果存在）
            history = []
            if uid_str in self.user_history:
                history = self.user_history[uid_str].copy()
            elif uid_int in self.user_history:
                history = self.user_history[uid_int].copy()
            
            # 按照时间顺序添加新数据中的正反馈
            # 注意：如果item已经存在，应该移除旧位置并添加到末尾（表示最新的交互）
            for _, row in group.iterrows():
                if int(row["label"]) == 1:
                    item_id_str = str(row["movieId"])
                    i_idx = self.item_index_map.get(item_id_str, None)
                    if i_idx is not None:
                        # 如果已经存在，先移除（保持时间顺序，最新的在最后）
                        if i_idx in history:
                            history.remove(i_idx)
                        # 添加到末尾（最新的在最后）
                        history.append(i_idx)
            
            # 更新历史，只保留最后 max_history_len 个
            # 使用字符串key（与user_index_map保持一致）
            self.user_history[str(uid)] = history[-self.max_history_len :]

    def _build_infer_history(self, user_id: int) -> np.ndarray:
        """
        为给定用户构建推理时的历史序列（基于训练时统计到的正反馈历史）。
        """
        if self.user_history is None:
            return np.zeros((self.max_history_len,), dtype="int64")

        # 尝试字符串和整数两种key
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
        构建推理时的用户历史类别分布
        
        Args:
            user_id: 用户ID
            
        Returns:
            category_dist: [n_categories] 归一化的类别分布向量
        """
        if self.n_categories == 0 or self.item_category_map is None:
            return None
        
        # 获取用户历史（从训练时记录的user_history）
        uid_str = str(user_id)
        uid_int = user_id
        history = self.user_history.get(uid_str) or self.user_history.get(uid_int, [])
        
        if len(history) == 0:
            # 如果没有历史，使用均匀分布
            return np.ones(self.n_categories, dtype=np.float32) / self.n_categories
        
        # 统计历史中各类别的数量
        category_counts = np.zeros(self.n_categories, dtype=np.float32)
        for hist_item_idx in history:
            # item_index_map的key是item_id，value是item_idx（从1开始）
            # 需要反向查找item_id
            # 尝试整数和字符串两种类型
            hist_item_id = self.index_item_map.get(hist_item_idx, None)
            if hist_item_id is None:
                hist_item_id = self.index_item_map.get(str(hist_item_idx), None)
            if hist_item_id is not None:
                # 尝试整数和字符串两种类型
                hist_category_id = self.item_category_map.get(hist_item_id, None)
                if hist_category_id is None:
                    hist_category_id = self.item_category_map.get(str(hist_item_id), None)
                if hist_category_id is not None:
                    hist_cat_idx = self.category_index_map.get(hist_category_id, 0)
                    if hist_cat_idx > 0:  # 0是padding，不计算
                        # 类别索引从1开始，所以需要减1
                        category_counts[hist_cat_idx - 1] += 1.0
        
        # 归一化
        total = category_counts.sum()
        if total > 0:
            category_dist = category_counts / total
        else:
            # 如果没有有效类别，使用均匀分布
            category_dist = np.ones(self.n_categories, dtype=np.float32) / self.n_categories
        
        return category_dist

    def predict(self, user_id, item_id) -> float:
        """
        预测用户点击该 item 的得分（返回概率值，与CoLLM对齐）
        注意：返回的是经过sigmoid的概率值（0-1之间），用于AUC计算
        """
        if self.model is None or self.user_index_map is None or self.item_index_map is None:
            return 0.0

        # 尝试字符串和整数两种key
        uid_str = str(user_id)
        uid_int = user_id
        
        # 尝试字符串和整数两种类型查找物品
        item_id_str = str(item_id)
        item_id_int = item_id
        
        if (uid_str not in self.user_index_map and uid_int not in self.user_index_map) or \
           (item_id_str not in self.item_index_map and item_id_int not in self.item_index_map):
            # 冷启动用户或物品，返回0.0（概率）
            return 0.0

        u_idx = self.user_index_map.get(uid_str) or self.user_index_map.get(uid_int)
        i_idx = self.item_index_map.get(item_id_str) or self.item_index_map.get(item_id_int)

        user_tensor = torch.tensor([u_idx], dtype=torch.long, device=self.device)
        item_tensor = torch.tensor([i_idx], dtype=torch.long, device=self.device)
        hist_np = self._build_infer_history(user_id)
        hist_tensor = torch.tensor(
            hist_np.reshape(1, -1), dtype=torch.long, device=self.device
        )

        # 获取类别信息（如果可用）
        category_tensor = None
        history_category_dist_tensor = None
        if self.n_categories > 0 and self.item_category_map is not None:
            # 目标物品的类别（尝试整数和字符串两种类型）
            category_id = self.item_category_map.get(item_id, None)
            if category_id is None:
                category_id = self.item_category_map.get(str(item_id), None)
            if category_id is not None:
                cat_idx = self.category_index_map.get(category_id, 0)
            else:
                cat_idx = 0
            category_tensor = torch.tensor([cat_idx], dtype=torch.long, device=self.device)
            
            # 用户历史类别分布
            history_cat_dist = self._build_infer_history_category_dist(user_id)
            if history_cat_dist is not None:
                history_category_dist_tensor = torch.tensor(
                    history_cat_dist.reshape(1, -1), dtype=torch.float32, device=self.device
                )
        
        self.model.eval()
        with torch.no_grad():
            # 模型返回logits，需要应用sigmoid得到概率值
            logits = self.model(user_tensor, item_tensor, hist_tensor, category_tensor, history_category_dist_tensor)
            score = torch.sigmoid(logits).item()

        return float(score)
    
    def predict_batch(self, user_id: int, item_ids: list) -> np.ndarray:
        """
        批量预测用户对多个物品的得分（优化版本，比逐个predict快10-100倍）
        
        Args:
            user_id: 用户ID
            item_ids: 物品ID列表
        
        Returns:
            scores: 得分数组，与item_ids对应
        """
        if self.model is None or self.user_index_map is None or self.item_index_map is None:
            return np.zeros(len(item_ids), dtype=np.float32)
        
        # 尝试字符串和整数两种key
        uid_str = str(user_id)
        uid_int = user_id
        
        if uid_str not in self.user_index_map and uid_int not in self.user_index_map:
            # 冷启动用户，返回全0
            return np.zeros(len(item_ids), dtype=np.float32)
        
        u_idx = self.user_index_map.get(uid_str) or self.user_index_map.get(uid_int)
        
        # 过滤出在模型中的物品（支持字符串和整数类型）
        valid_item_ids = []
        valid_indices = []
        for i, item_id in enumerate(item_ids):
            item_id_str = str(item_id)
            if item_id_str in self.item_index_map or item_id in self.item_index_map:
                valid_item_ids.append(item_id)
                valid_indices.append(i)
        
        if len(valid_item_ids) == 0:
            return np.zeros(len(item_ids), dtype=np.float32)
        
        # 构建批量tensor（支持字符串和整数类型）
        item_indices = []
        for item_id in valid_item_ids:
            item_id_str = str(item_id)
            idx = self.item_index_map.get(item_id_str) or self.item_index_map.get(item_id)
            item_indices.append(idx)
        item_tensor = torch.tensor(item_indices, dtype=torch.long, device=self.device)
        
        # 用户tensor和历史tensor（批量复制）
        batch_size = len(valid_item_ids)
        user_tensor = torch.tensor([u_idx] * batch_size, dtype=torch.long, device=self.device)
        hist_np = self._build_infer_history(user_id)
        hist_tensor = torch.tensor(
            hist_np.reshape(1, -1), dtype=torch.long, device=self.device
        ).repeat(batch_size, 1)
        
        # 获取类别信息（如果可用）
        category_tensor = None
        history_category_dist_tensor = None
        if self.n_categories > 0 and self.item_category_map is not None:
            # 目标物品的类别
            category_indices = []
            for item_id in valid_item_ids:
                # 尝试整数和字符串两种类型
                category_id = self.item_category_map.get(item_id, None)
                if category_id is None:
                    category_id = self.item_category_map.get(str(item_id), None)
                if category_id is not None:
                    cat_idx = self.category_index_map.get(category_id, 0)
                else:
                    cat_idx = 0
                category_indices.append(cat_idx)
            category_tensor = torch.tensor(category_indices, dtype=torch.long, device=self.device)
            
            # 用户历史类别分布（对所有物品都相同）
            history_cat_dist = self._build_infer_history_category_dist(user_id)
            if history_cat_dist is not None:
                history_category_dist_tensor = torch.tensor(
                    history_cat_dist.reshape(1, -1), dtype=torch.float32, device=self.device
                ).repeat(batch_size, 1)
        
        # 批量预测（确保模型在GPU上）
        self.model.eval()
        with torch.no_grad():
            # 确保模型在正确的设备上
            if next(self.model.parameters()).device != self.device:
                self.model = self.model.to(self.device)
            logits = self.model(user_tensor, item_tensor, hist_tensor, category_tensor, history_category_dist_tensor)
            # 应用sigmoid得到概率值
            scores = torch.sigmoid(logits).cpu().numpy()
        
        # 构建完整结果（包含冷启动物品的0分）
        result = np.zeros(len(item_ids), dtype=np.float32)
        for i, idx in enumerate(valid_indices):
            result[idx] = float(scores[i])
        
        return result

    def recommend(
        self, user_id, n_recommendations: int = 5, exclude_rated: bool = True, user_ratings=None
    ):
        """
        为用户推荐 Top-N 物品（按预测得分排序）。
        """
        if self.model is None or self.user_index_map is None:
            return []
        # 尝试字符串和整数两种key
        uid_str = str(user_id)
        uid_int = user_id
        
        if uid_str not in self.user_index_map and uid_int not in self.user_index_map:
            print(f"警告: 用户 {user_id} 不在训练/映射集中")
            return []

        u_idx = self.user_index_map.get(uid_str) or self.user_index_map.get(uid_int)
        hist_np = self._build_infer_history(user_id)

        user_tensor = torch.tensor([u_idx], dtype=torch.long, device=self.device)
        hist_tensor = torch.tensor(
            hist_np.reshape(1, -1), dtype=torch.long, device=self.device
        )

        # 对所有物品打分
        all_item_indices = np.arange(1, self.n_items + 1, dtype="int64")
        item_tensor = torch.tensor(
            all_item_indices, dtype=torch.long, device=self.device
        )
        user_batch = user_tensor.repeat(item_tensor.size(0))
        hist_batch = hist_tensor.repeat(item_tensor.size(0), 1)
        
        # 获取类别信息（如果可用）
        category_batch = None
        history_category_dist_batch = None
        if self.n_categories > 0 and self.item_category_map is not None:
            # 目标物品的类别
            category_indices = []
            for item_idx in all_item_indices:
                # 尝试整数和字符串两种类型
                item_id = self.index_item_map.get(item_idx, None)
                if item_id is None:
                    item_id = self.index_item_map.get(str(item_idx), None)
                if item_id is not None:
                    # 尝试整数和字符串两种类型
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
            
            # 用户历史类别分布（对所有物品都相同）
            history_cat_dist = self._build_infer_history_category_dist(user_id)
            if history_cat_dist is not None:
                history_category_dist_batch = torch.tensor(
                    history_cat_dist.reshape(1, -1), dtype=torch.float32, device=self.device
                ).repeat(item_tensor.size(0), 1)

        self.model.eval()
        with torch.no_grad():
            # 模型返回logits，需要应用sigmoid得到概率值
            logits = self.model(user_batch, item_tensor, hist_batch, category_batch, history_category_dist_batch)
            scores = torch.sigmoid(logits).cpu().numpy()

        # 构建推荐列表（支持字符串和整数类型的键）
        recommendations = []
        for i_idx, score in zip(all_item_indices, scores):
            # 尝试整数和字符串两种类型
            item_id = self.index_item_map.get(i_idx, None)
            if item_id is None:
                item_id = self.index_item_map.get(str(i_idx), None)
            if item_id is not None:
                recommendations.append((item_id, float(score)))

        # 排除已评分物品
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
        批量推荐：一次性为多个用户推荐物品（真正批量处理，大幅提升性能）
        
        Args:
            user_ids: 用户ID列表
            n_recommendations: 每个用户推荐的物品数量
            exclude_rated_dict: {user_id: bool} 是否排除已评分物品
            user_ratings_dict: {user_id: pd.DataFrame} 每个用户的历史评分DataFrame
            item_chunk_size: 物品chunk大小（每次处理多少个物品）
            user_batch_size: 用户batch大小（每次同时处理多少个用户，默认100）
        
        Returns:
            recommendations_dict: {user_id: [(item_id, score), ...]}
        
        Note:
            真正的批量推荐:
            - 同时处理多个用户（user_batch_size个用户）
            - 对物品分块处理（item_chunk_size个物品）
            - 充分利用GPU并行计算，大幅提升性能
        """
        if self.model is None or self.user_index_map is None:
            return {uid: [] for uid in user_ids}

        # 过滤出在模型中的用户（支持字符串和整数类型）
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

        # 所有物品索引（1..n_items），0 是 padding
        all_item_indices = np.arange(1, self.n_items + 1, dtype="int64")
        n_items = len(all_item_indices)

        # 确保 chunk size 合理
        if item_chunk_size is None or item_chunk_size <= 0:
            item_chunk_size = min(2048, n_items)
        else:
            item_chunk_size = min(item_chunk_size, n_items)
        
        # 确保用户batch size合理
        if user_batch_size is None or user_batch_size <= 0:
            user_batch_size = 100
        user_batch_size = min(user_batch_size, len(valid_user_ids))

        self.model.eval()
        if next(self.model.parameters()).device != self.device:
            self.model = self.model.to(self.device)

        recommendations_dict: Dict = {}
        
        # 预先构建所有用户的历史序列
        print(f"  准备用户历史序列...")
        user_histories = {}
        for uid in valid_user_ids:
            user_histories[uid] = self._build_infer_history(uid)
        
        # 计算总批次数
        n_user_batches = (len(valid_user_ids) + user_batch_size - 1) // user_batch_size
        n_item_chunks = (n_items + item_chunk_size - 1) // item_chunk_size
        total_operations = n_user_batches * n_item_chunks
        
        # 尝试使用tqdm显示进度
        try:
            from tqdm import tqdm
            use_tqdm = True
            pbar = tqdm(
                total=total_operations,
                desc="批量推荐生成",
                unit="batch",
                ncols=100,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
            )
        except ImportError:
            use_tqdm = False
            print(f"  将处理 {n_user_batches} 批用户，每批 {n_item_chunks} 个物品chunks...")

        with torch.no_grad():
            # 按用户batch处理
            for user_batch_start in range(0, len(valid_user_ids), user_batch_size):
                user_batch_end = min(user_batch_start + user_batch_size, len(valid_user_ids))
                batch_user_ids = valid_user_ids[user_batch_start:user_batch_end]
                batch_user_indices = valid_user_indices[user_batch_start:user_batch_end]
                
                if use_tqdm:
                    pbar.set_postfix({
                        '用户': f'{user_batch_start+1}-{user_batch_end}/{len(valid_user_ids)}'
                    })
                
                # 构建该batch所有用户的历史序列张量 [B, L]
                batch_histories = []
                for uid in batch_user_ids:
                    batch_histories.append(user_histories[uid])
                batch_hist_tensor = torch.tensor(
                    np.array(batch_histories), dtype=torch.long, device=self.device
                )  # [B, L]
                
                # 为该batch的所有用户累积所有物品得分（分块计算）
                batch_user_scores = {uid: [] for uid in batch_user_ids}
                
                for item_start in range(0, n_items, item_chunk_size):
                    item_end = min(item_start + item_chunk_size, n_items)
                    chunk_item_indices = all_item_indices[item_start:item_end]
                    
                    item_tensor = torch.tensor(
                        chunk_item_indices, dtype=torch.long, device=self.device
                    )  # [C]
                    
                    n_items_chunk = item_tensor.size(0)
                    n_users_batch = len(batch_user_ids)
                    
                    # 构建批量张量: [B*C, ...]
                    user_tensor = torch.repeat_interleave(
                        torch.tensor(batch_user_indices, dtype=torch.long, device=self.device),
                        n_items_chunk
                    )  # [B*C]
                    
                    item_tensor_expanded = item_tensor.repeat(n_users_batch)  # [B*C]
                    
                    hist_tensor_expanded = batch_hist_tensor.repeat_interleave(
                        n_items_chunk, dim=0
                    )  # [B*C, L]
                    
                    # 获取类别信息（如果可用）
                    category_tensor_expanded = None
                    if self.n_categories > 0 and self.item_category_map is not None:
                        category_indices_flat = []
                        for item_idx in chunk_item_indices:
                            # 尝试整数和字符串两种类型
                            item_id = self.index_item_map.get(item_idx, None)
                            if item_id is None:
                                item_id = self.index_item_map.get(str(item_idx), None)
                            if item_id is not None:
                                # 尝试整数和字符串两种类型
                                category_id = self.item_category_map.get(item_id, None)
                                if category_id is None:
                                    category_id = self.item_category_map.get(str(item_id), None)
                                if category_id is not None:
                                    cat_idx = self.category_index_map.get(category_id, 0)
                                else:
                                    cat_idx = 0
                            else:
                                cat_idx = 0
                            # 为每个用户重复该物品的类别
                            category_indices_flat.extend([cat_idx] * n_users_batch)
                        category_tensor_expanded = torch.tensor(
                            category_indices_flat, dtype=torch.long, device=self.device
                        )  # [B*C]
                    
                    # 批量前向传播
                    logits = self.model(user_tensor, item_tensor_expanded, hist_tensor_expanded, category_tensor_expanded)
                    scores_chunk = torch.sigmoid(logits).detach().cpu().numpy()  # [B*C]
                    
                    # 将得分分配到各个用户
                    scores_reshaped = scores_chunk.reshape(n_users_batch, n_items_chunk)
                    for i, uid in enumerate(batch_user_ids):
                        batch_user_scores[uid].extend(scores_reshaped[i].tolist())
                    
                    # 更新进度条
                    if use_tqdm:
                        pbar.update(1)
                
                # 为每个用户构建推荐列表
                for uid in batch_user_ids:
                    # 构建 (item_id, score) 列表（支持字符串和整数类型的键）
                    recommendations = []
                    for i_idx, score in zip(all_item_indices, batch_user_scores[uid]):
                        # 尝试整数和字符串两种类型
                        item_id = self.index_item_map.get(i_idx, None)
                        if item_id is None:
                            item_id = self.index_item_map.get(str(i_idx), None)
                        if item_id is not None:
                            recommendations.append((item_id, float(score)))

                    # 排除已评分物品（如果提供）
                    exclude_rated = exclude_rated_dict.get(uid, True) if exclude_rated_dict else True
                    if exclude_rated and user_ratings_dict and uid in user_ratings_dict:
                        rated_items = set(user_ratings_dict[uid]["movieId"].values)
                        recommendations = [
                            (iid, s) for iid, s in recommendations if iid not in rated_items
                        ]

                    # 排序并取 Top-N
                    recommendations.sort(key=lambda x: x[1], reverse=True)
                    recommendations_dict[uid] = recommendations[:n_recommendations]
        
        # 关闭进度条
        if use_tqdm:
            pbar.close()

        # 为不在模型中的用户返回空列表
        for uid in user_ids:
            if uid not in recommendations_dict:
                recommendations_dict[uid] = []

        return recommendations_dict

    def evaluate(self, test_ratings: pd.DataFrame):
        """
        兼容旧接口的评分预测 RMSE（这里不是 OOD 核心指标，只是保留）。
        test_ratings: DataFrame with columns [userId, movieId, Rating]
        """
        preds = []
        actuals = []

        for _, row in test_ratings.iterrows():
            preds.append(self.predict(row["userId"], row["movieId"]))
            actuals.append(row["Rating"])

        rmse = np.sqrt(mean_squared_error(actuals, preds))
        print(f"\nDIN 模型评估 - RMSE: {rmse:.4f}")
        return rmse
    
    def save(self, filepath: str, save_format: str = 'csv'):
        """
        保存模型和所有相关状态
        
        Args:
            filepath: 保存路径（基础路径，会根据格式添加后缀）
            save_format: 保存格式，'csv' 或 'pkl'
        """
        if self.model is None:
            raise ValueError("模型尚未训练，无法保存")
        
        import os
        import pandas as pd
        
        base_dir = os.path.dirname(filepath) if os.path.dirname(filepath) else '.'
        base_name = os.path.splitext(os.path.basename(filepath))[0]
        os.makedirs(base_dir, exist_ok=True)
        
        if save_format == 'csv':
            # CSV格式：分别保存模型权重、配置和映射
            # 1. 保存模型权重（.pt文件）
            model_path = os.path.join(base_dir, f"{base_name}_model.pt")
            # 如果使用了DataParallel，需要保存module.state_dict()
            if hasattr(self, '_is_parallel') and self._is_parallel:
                state_dict = self.model.module.state_dict()
            else:
                state_dict = self.model.state_dict()
            torch.save(state_dict, model_path)
            print(f"模型权重已保存到: {model_path}")
            
            # 2. 保存配置信息（CSV）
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
            print(f"模型配置已保存到: {config_path}")
            
            # 3. 保存用户映射（CSV）
            if self.user_index_map:
                user_map_path = os.path.join(base_dir, f"{base_name}_user_map.csv")
                user_map_df = pd.DataFrame([
                    {'user_id': uid, 'user_index': idx} 
                    for uid, idx in self.user_index_map.items()
                ])
                user_map_df.to_csv(user_map_path, index=False, encoding='utf-8-sig')
                print(f"用户映射已保存到: {user_map_path}")
            
            # 4. 保存物品映射（CSV）
            if self.item_index_map:
                item_map_path = os.path.join(base_dir, f"{base_name}_item_map.csv")
                item_map_df = pd.DataFrame([
                    {'item_id': iid, 'item_index': idx} 
                    for iid, idx in self.item_index_map.items()
                ])
                item_map_df.to_csv(item_map_path, index=False, encoding='utf-8-sig')
                print(f"物品映射已保存到: {item_map_path}")
            
            # 5. 保存用户历史（CSV）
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
                print(f"用户历史已保存到: {history_path}")
            
            # 6. 保存类别映射（CSV）- 关键修复：确保类别映射被保存
            if self.item_category_map is not None and len(self.item_category_map) > 0:
                category_map_path = os.path.join(base_dir, f"{base_name}_category_map.csv")
                category_map_df = pd.DataFrame([
                    {'item_id': iid, 'category_id': cat_id} 
                    for iid, cat_id in self.item_category_map.items()
                ])
                category_map_df.to_csv(category_map_path, index=False, encoding='utf-8-sig')
                print(f"类别映射已保存到: {category_map_path} (包含 {len(self.item_category_map)} 个物品)")
            elif self.n_categories > 0:
                # 如果配置了类别特征但没有类别映射，发出警告
                print(f"警告: 配置了类别特征 (n_categories={self.n_categories})，但 item_category_map 为空，未保存类别映射")
            
            # 7. 更新配置中的 n_categories（如果之前没有保存）
            if 'n_categories' not in config_df.columns:
                config_df['n_categories'] = self.n_categories
                config_df.to_csv(config_path, index=False, encoding='utf-8-sig')
                print(f"已更新配置，添加 n_categories={self.n_categories}")
            
            print(f"所有文件已保存到: {base_dir}")
            
        else:
            # PKL格式（向后兼容）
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
            print(f"模型已保存到: {pkl_path}")
    
    def load(self, filepath: str):
        """
        加载模型和所有相关状态（支持CSV和PKL格式）
        
        Args:
            filepath: 加载路径（基础路径，会自动检测格式）
        """
        import os
        import pandas as pd
        
        base_dir = os.path.dirname(filepath) if os.path.dirname(filepath) else '.'
        base_name = os.path.splitext(os.path.basename(filepath))[0]
        
        # 检测保存格式：优先检测CSV格式
        config_path = os.path.join(base_dir, f"{base_name}_config.csv")
        model_path = os.path.join(base_dir, f"{base_name}_model.pt")
        
        if os.path.exists(config_path) and os.path.exists(model_path):
            # CSV格式加载
            print(f"检测到CSV格式，从 {base_dir} 加载...")
            
            # 1. 加载配置
            config_df = pd.read_csv(config_path)
            config = config_df.iloc[0]
            # 先读取配置中的值（可能不准确）
            config_embedding_dim = int(config['embedding_dim'])
            self.hidden_units = eval(config['hidden_units'])  # 安全：来自我们自己的文件
            self.learning_rate = float(config['learning_rate'])
            self.batch_size = int(config['batch_size'])
            self.n_epochs = int(config['n_epochs'])
            self.max_history_len = int(config['max_history_len'])
            self.n_users = int(config['n_users'])
            self.n_items = int(config['n_items'])
            # 读取 n_categories（如果存在）
            self.n_categories = int(config.get('n_categories', 0)) if 'n_categories' in config else 0
            
            # 2. 加载用户映射
            user_map_path = os.path.join(base_dir, f"{base_name}_user_map.csv")
            if os.path.exists(user_map_path):
                user_map_df = pd.read_csv(user_map_path)
                self.user_index_map = {str(row['user_id']): int(row['user_index']) 
                                     for _, row in user_map_df.iterrows()}
                self.index_user_map = {idx: uid for uid, idx in self.user_index_map.items()}
            
            # 3. 加载物品映射
            item_map_path = os.path.join(base_dir, f"{base_name}_item_map.csv")
            if os.path.exists(item_map_path):
                item_map_df = pd.read_csv(item_map_path)
                self.item_index_map = {int(row['item_id']): int(row['item_index']) 
                                     for _, row in item_map_df.iterrows()}
                self.index_item_map = {idx: iid for iid, idx in self.item_index_map.items()}
            
            # 4. 加载用户历史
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
            
            # 5. 从检查点推断实际的模型参数
            state_dict = torch.load(model_path, map_location=self.device)
            
            # 从 state_dict 推断是否使用了类别特征（必须先判断这个）
            has_category = 'category_embedding.weight' in state_dict
            
            # 从 state_dict 推断实际的 embedding_dim
            # 注意：user_embedding.weight.shape[1] 是 emb_dim（每份的维度），不是总 embedding_dim
            if 'user_embedding.weight' in state_dict:
                actual_emb_dim = state_dict['user_embedding.weight'].shape[1]  # 这是每份的维度
                
                # 根据是否使用类别特征，计算总 embedding_dim
                # 如果使用类别：embedding_dim = emb_dim * 4
                # 如果不使用类别：embedding_dim = emb_dim * 3
                if has_category:
                    inferred_embedding_dim = actual_emb_dim * 4
                else:
                    inferred_embedding_dim = actual_emb_dim * 3
                
                # 如果推断的值与配置不一致，使用推断的值
                if inferred_embedding_dim != config_embedding_dim:
                    print(f"  警告: 配置中的 embedding_dim={config_embedding_dim} 与检查点不一致，使用检查点的值 {inferred_embedding_dim} (emb_dim={actual_emb_dim}, 使用类别={has_category})")
                    self.embedding_dim = inferred_embedding_dim
                else:
                    self.embedding_dim = config_embedding_dim
            else:
                self.embedding_dim = config_embedding_dim
            
            # 从 state_dict 推断 n_categories
            if has_category and self.n_categories == 0:
                # 如果检查点有类别特征但配置中没有，尝试从 category_embedding 推断
                if 'category_embedding.weight' in state_dict:
                    # category_embedding 的维度是 n_categories + 1（包含padding）
                    cat_emb_size = state_dict['category_embedding.weight'].shape[0]
                    inferred_n_categories = cat_emb_size - 1
                    print(f"  警告: 检查点包含类别特征，但配置中 n_categories=0，推断为 {inferred_n_categories}")
                    self.n_categories = inferred_n_categories
            elif not has_category and self.n_categories > 0:
                # 如果配置中有类别但检查点没有，使用配置的值（但模型不会使用类别）
                print(f"  警告: 配置中 n_categories={self.n_categories}，但检查点不包含类别特征，将不使用类别特征")
                self.n_categories = 0
            
            # 6. 重建模型并加载权重
            self.model = DINModel(
                n_users=self.n_users,
                n_items=self.n_items,
                embedding_dim=self.embedding_dim,
                hidden_units=self.hidden_units,
                drop=0.2,
                n_categories=self.n_categories if has_category else 0
            ).to(self.device)
            
            # 加载权重（使用 strict=False 以兼容部分不匹配的情况）
            try:
                self.model.load_state_dict(state_dict, strict=True)
            except RuntimeError as e:
                # 如果严格加载失败，尝试非严格加载（忽略不匹配的键）
                print(f"  警告: 严格加载失败，尝试非严格加载: {e}")
                missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
                if missing_keys:
                    print(f"  缺失的键: {missing_keys}")
                if unexpected_keys:
                    print(f"  意外的键: {unexpected_keys}")
            
            self.model.eval()
            self._is_parallel = False
            
            # 加载类别映射（如果使用了类别特征）
            if self.n_categories > 0:
                category_map_path = os.path.join(base_dir, f"{base_name}_category_map.csv")
                if os.path.exists(category_map_path):
                    category_map_df = pd.read_csv(category_map_path)
                    self.item_category_map = {int(row['item_id']): int(row['category_id']) 
                                            for _, row in category_map_df.iterrows()}
                    # 构建 category_index_map
                    unique_categories = set(self.item_category_map.values())
                    self.category_index_map = {cat_id: idx + 1 for idx, cat_id in enumerate(sorted(unique_categories))}
                    # 确保 n_categories 与实际类别数一致
                    if len(unique_categories) != self.n_categories:
                        print(f"  警告: 配置中的 n_categories={self.n_categories} 与类别映射中的类别数 {len(unique_categories)} 不一致，使用实际类别数")
                        self.n_categories = len(unique_categories)
                else:
                    print(f"  警告: 使用了类别特征但未找到类别映射文件 {category_map_path}")
            
            print(f"模型已从 {base_dir} 加载（CSV格式）")
            
        else:
            # PKL格式加载（向后兼容）
            checkpoint = torch.load(filepath, map_location=self.device)
            
            # 恢复配置参数
            self.embedding_dim = checkpoint['embedding_dim']
            self.hidden_units = checkpoint['hidden_units']
            self.learning_rate = checkpoint['learning_rate']
            self.batch_size = checkpoint['batch_size']
            self.n_epochs = checkpoint['n_epochs']
            self.max_history_len = checkpoint['max_history_len']
            
            # 恢复映射
            self.user_index_map = checkpoint['user_index_map']
            self.item_index_map = checkpoint['item_index_map']
            self.index_user_map = checkpoint['index_user_map']
            self.index_item_map = checkpoint['index_item_map']
            self.user_history = checkpoint['user_history']
            self.n_users = checkpoint['n_users']
            self.n_items = checkpoint['n_items']
            
            # 恢复类别映射（如果存在）- 关键修复：确保类别映射被加载
            self.item_category_map = checkpoint.get('item_category_map', None)
            self.category_index_map = checkpoint.get('category_index_map', None)
            self.n_categories = checkpoint.get('n_categories', 0)
            
            # 重建模型
            self.model = DINModel(
                n_users=self.n_users,
                n_items=self.n_items,
                embedding_dim=self.embedding_dim,
                hidden_units=self.hidden_units,
                drop=0.2,
                n_categories=self.n_categories  # 关键修复：传入类别数量
            ).to(self.device)
            
            # 加载模型权重
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            self._is_parallel = False
            
            if self.item_category_map is not None:
                print(f"模型已从 {filepath} 加载（PKL格式），包含类别映射 ({len(self.item_category_map)} 个物品, {self.n_categories} 个类别）")
            else:
                print(f"模型已从 {filepath} 加载（PKL格式）")