import pandas as pd
import torch
import torch.nn as nn
import spacy
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader 
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix 

from .../.preprocess_data import preprocess_data
from .../.extract_relationships import build_knowledge_graph
from .../.community_leaders import get_communities
from .../.sentiment_analysis import analyze_sentiment_by_cluster
from .../.graph_data_prep import networkx_to_pyg_data
from .../.get_bert_embeddings import get_bert_article_embeddings
from .../.hybrid_model import HybridFakeNewsClassifier, GNNModel


try:
    nlp_map_entities = spacy.load("en_core_web_sm")
except OSError:
    print("SpaCy English model 'en_core_web_sm' not found for mapping entities.")
    print("Please run: python -m spacy download en_core_web_sm")
    exit()

if __name__ == "__main__":
    print("Starting Fake News Detection Pipeline...")

   
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    learning_rate = 0.0005
    dropout_rate = 0.4
    num_epochs = 10
    batch_size = 64
    gnn_entity_embedding_dim = 64
    
    print("\n--- Step 1: Loading & Preprocessing Labeled Data ---")
    print(f"Using Learning Rate: {learning_rate}, Dropout Rate: {dropout_rate}, Epochs: {num_epochs}, Batch Size: {batch_size}") 
    df_fake, _ = preprocess_data('..../gossipcop_fake.csv')
    if df_fake is None:
        print("Failed to load fake news data. Exiting.")
        exit()
    df_fake['label'] = 1 

    # Load Real News Data
    print("Loading real news data (gossipcop-real.csv)...")
    df_real, _ = preprocess_data('..../gossipcop_real.csv')
    if df_real is None:
        print("Failed to load real news data. Exiting.")
        exit()
    df_real['label'] = 0 

    
    df_combined = pd.concat([df_fake, df_real], ignore_index=True)
    print(f"Combined dataset size: {len(df_combined)} articles.")
    print("Data preprocessed successfully.")

    
    print("\n--- Step 1.1: Splitting Data into Train/Test Sets ---")
    train_df, test_df = train_test_split(df_combined, test_size=0.2, random_state=42, stratify=df_combined['label'])
    print(f"Training set size: {len(train_df)} articles.")
    print(f"Test set size: {len(test_df)} articles.")


  
    print("\n--- Step 2: Building Knowledge Graph (from Training Data) ---")
    G = build_knowledge_graph(train_df)

    if G is None or G.number_of_nodes() == 0:
        print("Knowledge graph building failed or resulted in an empty graph. Exiting.")
        exit()
    print(f"Knowledge graph built with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")


    print("\n--- Step 3: Performing Community Detection ---")
    partition = get_communities(G)

    if not partition:
        print("Community detection failed or resulted in no communities. Exiting.")
        exit()
    print(f"Detected {len(set(partition.values()))} communities.")

   
    print("\n--- Step 4: Analyzing Sentiment per Cluster ---")
    analyze_sentiment_by_cluster(train_df, partition)
    print("Sentiment analysis complete.")

    print("\n--- Step 5: Preparing Graph for GNN ---")
    pyg_data, entity_to_id_map = networkx_to_pyg_data(G)

    if pyg_data.num_nodes == 0:
        print("PyG Data object is empty. Cannot proceed with GNN. Exiting.")
        exit()
    print("PyG Data object created successfully.")
    print(f"PyG Data object details: {pyg_data}")
    pyg_data = pyg_data.to(device)

    print("\n--- Step 6.1: Extracting BERT Article Embeddings (for Train & Test) ---")
    train_article_bert_embeddings, train_original_indices = get_bert_article_embeddings(train_df, text_column='title')
    train_labels = torch.tensor(train_df.loc[train_original_indices, 'label'].values, dtype=torch.float32).view(-1, 1).to(device)

    if train_article_bert_embeddings.numel() == 0:
        print("Train BERT article embedding extraction failed. Exiting.")
        exit()
    print(f"Extracted BERT embeddings for {train_article_bert_embeddings.shape[0]} training articles.")

    test_article_bert_embeddings, test_original_indices = get_bert_article_embeddings(test_df, text_column='title')
    test_labels = torch.tensor(test_df.loc[test_original_indices, 'label'].values, dtype=torch.float32).view(-1, 1).to(device)

    if test_article_bert_embeddings.numel() == 0:
        print("Test BERT article embedding extraction failed. Exiting.")
        exit()
    print(f"Extracted BERT embeddings for {test_article_bert_embeddings.shape[0]} test articles.")
    
    train_article_bert_embeddings = train_article_bert_embeddings.to(device)
    test_article_bert_embeddings = test_article_bert_embeddings.to(device)

    print("\n--- Step 6.2/6.3 Prep: Creating Article-Entity Mapping (for Train & Test) ---")
    def create_article_entity_mapping_tensor(df_split, entity_map, device, nlp_model):
        max_entities_per_article = 0
        article_entity_lists_split = {}
        for idx, row in df_split.iterrows():
            title = str(row['title'])
            doc = nlp_model(title)
            entities_in_article_ids = []
            for ent in doc.ents:
                if ent.text in entity_map:
                    entities_in_article_ids.append(entity_map[ent.text])
            article_entity_lists_split[idx] = entities_in_article_ids
            if len(entities_in_article_ids) > max_entities_per_article:
                max_entities_per_article = len(entities_in_article_ids)
        
        if max_entities_per_article == 0 and len(df_split) > 0:
            max_entities_per_article = 1

        article_entity_map_tensor_split = torch.full(
            (len(df_split), max_entities_per_article), -1, dtype=torch.long, device=device
        )
        for i, original_idx in enumerate(df_split.index):
            if original_idx in article_entity_lists_split:
                for j, entity_id in enumerate(article_entity_lists_split[original_idx]):
                    article_entity_map_tensor_split[i, j] = entity_id
        return article_entity_map_tensor_split

    train_article_entity_map_tensor = create_article_entity_mapping_tensor(train_df, entity_to_id_map, device, nlp_map_entities)
    test_article_entity_map_tensor = create_article_entity_mapping_tensor(test_df, entity_to_id_map, device, nlp_map_entities)

    print(f"Train Article-Entity mapping tensor created with shape: {train_article_entity_map_tensor.shape}")
    print(f"Test Article-Entity mapping tensor created with shape: {test_article_entity_map_tensor.shape}")

    print("\n--- Step 6.2/6.3: Instantiating Hybrid Model ---")
    bert_embedding_dim = train_article_bert_embeddings.shape[1]

    num_total_graph_nodes = pyg_data.num_nodes

    hybrid_model = HybridFakeNewsClassifier(
        bert_embedding_dim=bert_embedding_dim,
        gnn_entity_embedding_dim=gnn_entity_embedding_dim, 
        num_node_features=num_total_graph_nodes,
        dropout_rate=dropout_rate 
    ).to(device)
    
    print("HybridFakeNewsClassifier model instantiated.")

    
    print("\n--- Step 7.3: Defining Loss Function and Optimizer ---")
    criterion = nn.BCELoss()
    
    optimizer = torch.optim.Adam(hybrid_model.parameters(), lr=learning_rate)
    num_fake_train = train_labels.sum().item()
    num_real_train = len(train_labels) - num_fake_train
    pos_weight = torch.tensor([2.0], dtype=torch.float32).to(device)
    print(f"Calculated pos_weight for BCELoss: {pos_weight.item():.2f}")
    criterion = nn.BCELoss(weight=pos_weight)

    print("Loss function and Optimizer defined.")

   
    print("\n--- Step 7.4/7.5: Implementing Training Loop ---")


    train_dataset = TensorDataset(train_article_bert_embeddings, train_article_entity_map_tensor, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    test_dataset = TensorDataset(test_article_bert_embeddings, test_article_entity_map_tensor, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"Starting training for {num_epochs} epochs with batch size {batch_size}...")

    best_val_accuracy = 0.0

    for epoch in range(num_epochs):
        hybrid_model.train()
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0

        for batch_bert_embeds, batch_entity_maps, batch_labels in train_loader:
            optimizer.zero_grad()
            outputs = hybrid_model(batch_bert_embeds, pyg_data, batch_entity_maps)
            loss = criterion(outputs, batch_labels)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
            predicted = (outputs > 0.5).float()
            total_predictions += batch_labels.size(0)
            correct_predictions += (predicted == batch_labels).sum().item()
        
        avg_train_loss = total_loss / len(train_loader)
        train_accuracy = correct_predictions / total_predictions * 100

        hybrid_model.eval()
        val_total_loss = 0
        val_correct_predictions = 0
        val_total_predictions = 0

        with torch.no_grad():
            for batch_bert_embeds_val, batch_entity_maps_val, batch_labels_val in test_loader:
                val_outputs = hybrid_model(batch_bert_embeds_val, pyg_data, batch_entity_maps_val)
                val_loss = criterion(val_outputs, batch_labels_val)
                val_total_loss += val_loss.item()
                val_predicted = (val_outputs > 0.5).float()
                val_total_predictions += batch_labels_val.size(0)
                val_correct_predictions += (val_predicted == batch_labels_val).sum().item()

        avg_val_loss = val_total_loss / len(test_loader)
        val_accuracy = val_correct_predictions / val_total_predictions * 100

        print(f"Epoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%")
        print(f"  Validation Loss: {avg_val_loss:.4f}, Validation Accuracy: {val_accuracy:.2f}%")

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(hybrid_model.state_dict(), 'best_hybrid_model.pth')
            print("  -> Saved new best model!")

    print("\nTraining complete.")
    print(f"Best validation accuracy: {best_val_accuracy:.2f}%")


    print("\n--- Step 8: Final Evaluation on Test Set ---")

    final_model = HybridFakeNewsClassifier(
        bert_embedding_dim=bert_embedding_dim,
        gnn_entity_embedding_dim=gnn_entity_embedding_dim,
        num_node_features=num_total_graph_nodes,
        dropout_rate=dropout_rate 
    ).to(device)

    try:
        final_model.load_state_dict(torch.load('best_hybrid_model.pth', map_location=device)) 
        print("Loaded best model from 'best_hybrid_model.pth'")
    except FileNotFoundError:
        print("Error: 'best_hybrid_model.pth' not found. Ensure training completed successfully.")
        exit()

    final_model.eval()
    
    test_correct_predictions = 0
    test_total_predictions = 0
    test_all_labels = []
    test_all_predictions = []

    with torch.no_grad():
        for batch_bert_embeds_test, batch_entity_maps_test, batch_labels_test in test_loader:
            test_outputs = final_model(batch_bert_embeds_test, pyg_data, batch_entity_maps_test)
            test_predicted = (test_outputs > 0.5).float()
            
            test_total_predictions += batch_labels_test.size(0)
            test_correct_predictions += (test_predicted == batch_labels_test).sum().item()

            test_all_labels.extend(batch_labels_test.cpu().numpy())
            test_all_predictions.extend(test_predicted.cpu().numpy())

    final_test_accuracy = test_correct_predictions / test_total_predictions * 100
    print(f"Final Test Accuracy: {final_test_accuracy:.2f}%")

    test_precision = precision_score(test_all_labels, test_all_predictions)
    test_recall = recall_score(test_all_labels, test_all_predictions)
    test_f1 = f1_score(test_all_labels, test_all_predictions)
    conf_matrix = confusion_matrix(test_all_labels, test_all_predictions)

    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall: {test_recall:.4f}")
    print(f"Test F1-Score: {test_f1:.4f}")
    print("Confusion Matrix:")
    print(conf_matrix)
    print("  [[True Negatives  False Positives]")
    print("   [False Negatives True Positives]]")
    print("\nPipeline finished successfully!")

