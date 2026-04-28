# scripts/hybrid_model.py

import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data

class GNNModel(nn.Module):
    """
    A simple Graph Neural Network (GNN) model for learning entity embeddings.
    """
    def __init__(self, num_node_features, hidden_channels):
        super(GNNModel, self).__init__()
        # num_node_features: dimension of x in pyg_data (e.g., 4519 if one-hot)
        # hidden_channels: desired output embedding dimension for each node
        self.conv1 = GCNConv(num_node_features, hidden_channels)
        # You can add more layers: self.conv2 = GCNConv(hidden_channels, hidden_channels)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = x.relu()
        return x


class HybridFakeNewsClassifier(nn.Module):
    """
    Hybrid model combining BERT article embeddings and GNN entity embeddings for fake news classification.
    """
    def __init__(self, bert_embedding_dim, gnn_entity_embedding_dim, num_node_features, output_dim=1, dropout_rate=0.5):
        super(HybridFakeNewsClassifier, self).__init__()

        
        self.gnn_model = GNNModel(num_node_features=num_node_features,
                                  hidden_channels=gnn_entity_embedding_dim)

        combined_features_dim = bert_embedding_dim + gnn_entity_embedding_dim

        self.fc1 = nn.Linear(combined_features_dim, combined_features_dim // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(combined_features_dim // 2, output_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, article_bert_embeddings, pyg_data, article_entity_map_tensor):
        pyg_data.x = pyg_data.x.to(article_bert_embeddings.device)
        pyg_data.edge_index = pyg_data.edge_index.to(article_bert_embeddings.device)

        all_entity_gnn_embeddings = self.gnn_model(pyg_data)

        batch_gnn_embeddings = torch.zeros(
            article_bert_embeddings.shape[0],
            all_entity_gnn_embeddings.shape[1],
            device=article_bert_embeddings.device
        )

        for i in range(article_bert_embeddings.shape[0]):
            mentioned_entity_ids = article_entity_map_tensor[i][article_entity_map_tensor[i] != -1]

            if len(mentioned_entity_ids) > 0:
                selected_entity_embeddings = all_entity_gnn_embeddings[mentioned_entity_ids]
                batch_gnn_embeddings[i] = torch.mean(selected_entity_embeddings, dim=0)

        combined_features = torch.cat((article_bert_embeddings, batch_gnn_embeddings), dim=1)

        x = self.fc1(combined_features)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        output = self.sigmoid(x)

        return output
