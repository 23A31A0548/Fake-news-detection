import pandas as pd
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

def preprocess_data(file_path):
    df = pd.read_csv(file_path)
    texts = df['title'].tolist() 
    encoded_input = tokenizer(texts, padding=True, truncation=True, return_tensors='pt')
    return  df,encoded_input

file_path = 'C:/project/project_news/data/gossipcop_fake.csv'
processed_df, encoded_data = preprocess_data(file_path)
print(encoded_data)
