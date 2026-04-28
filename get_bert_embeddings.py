# scripts/get_bert_embeddings.py

import torch
from transformers import AutoTokenizer, AutoModel
import pandas as pd # Needed to process the DataFrame
from tqdm import tqdm # For progress bar

# Load BERT tokenizer and model (similar to preprocess_data, but for getting embeddings)
# We can make this configurable or pass it from main if performance is critical
tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
model = AutoModel.from_pretrained("bert-base-multilingual-cased")

# Move model to GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval() # Set model to evaluation mode for inference

def get_bert_article_embeddings(df, text_column='title', batch_size=32):
    """
    Generates BERT [CLS] token embeddings for each article in the DataFrame.

    Args:
        df (pd.DataFrame): The input DataFrame containing the text.
        text_column (str): The name of the column containing the text to embed.
        batch_size (int): Number of texts to process in each batch for efficiency.

    Returns:
        torch.Tensor: A tensor of BERT embeddings for each article (num_articles, embedding_dim).
        list: A list of the original article indices, corresponding to the embeddings.
    """
    print(f"Extracting BERT embeddings from '{text_column}' column...")
    if text_column not in df.columns:
        print(f"Error: '{text_column}' column not found in DataFrame for BERT embedding extraction.")
        return torch.empty(0), []

    all_embeddings = []
    article_indices = []

    # Use tqdm for a progress bar
    for i in tqdm(range(0, len(df), batch_size), desc="BERT Embedding"):
        batch_df = df.iloc[i : i + batch_size]
        texts = batch_df[text_column].astype(str).tolist() # Ensure text is string

        if not texts: # Skip empty batches
            continue

        # Tokenize and move to device
        inputs = tokenizer(texts, return_tensors='pt', padding=True, truncation=True, max_length=128)
        inputs = {key: val.to(device) for key, val in inputs.items()}

        with torch.no_grad(): # Disable gradient calculation for inference
            outputs = model(**inputs)

        # Get the [CLS] token embeddings (first token, last hidden state)
        # shape: (batch_size, sequence_length, embedding_dim) -> (batch_size, embedding_dim)
        cls_embeddings = outputs.last_hidden_state[:, 0, :]
        all_embeddings.append(cls_embeddings.cpu()) # Move to CPU before appending

        article_indices.extend(batch_df.index.tolist()) # Keep track of original DataFrame indices

    print("BERT embedding extraction complete.")
    if not all_embeddings:
        return torch.empty(0), []
    return torch.cat(all_embeddings, dim=0), article_indices

# This script will primarily be imported by main.py
