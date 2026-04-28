# scripts/sentiment_analysis.py

import pandas as pd
from textblob import TextBlob
import spacy # Needed for re-extracting entities to map articles to communities

# Load the English language model globally, as it will be used for entity extraction
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("SpaCy English model 'en_core_web_sm' not found.")
    print("Please run: python -m spacy download en_core_web_sm")
    exit()

def analyze_sentiment_by_cluster(df, partition):
    """
    Analyzes the sentiment of articles and calculates the average sentiment
    for each detected community cluster.
    Args:
        df (pd.DataFrame): The original DataFrame containing article 'title' and 'text'.
        partition (dict): A dictionary mapping entity nodes (from the graph) to their community ID.
    """
    print("Analyzing sentiment per cluster...")

    if df is None or df.empty:
        print("Warning: DataFrame is empty or not loaded. Skipping sentiment analysis.")
        return

    if not partition:
        print("Warning: No communities detected. Skipping sentiment analysis per cluster.")
        # You could choose to calculate overall sentiment here if preferred
        return

    # 1. Calculate sentiment for each article's title (or text if you prefer)
    # Ensure 'title' column exists and convert to string to avoid errors
    if 'title' not in df.columns:
        print("Error: 'title' column not found in DataFrame for sentiment analysis.")
        return

    df['sentiment_polarity'] = df['title'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)
    print("Article sentiments calculated.")

    # 2. Map articles to communities.
    # This is crucial: 'partition' maps *entities* (graph nodes) to communities.
    # We need to link each *article* (row in df) to a community.
    # A simple approach: an article is assigned to the community of its first found entity
    # that exists in the 'partition'.

    article_to_community = {}
    community_sentiments_raw = {} # To store all sentiment scores for each community

    for index, row in df.iterrows():
        title = str(row["title"])
        doc = nlp(title) # Use spaCy again to find entities in this article's title
        assigned_community = -1 # Default if no entities found in partition

        for ent in doc.ents:
            if ent.text in partition:
                assigned_community = partition[ent.text]
                break # Assign to the first entity's community found
        article_to_community[index] = assigned_community

        # Add the article's sentiment to the list for its assigned community
        if assigned_community != -1:
            community_sentiments_raw.setdefault(assigned_community, []).append(row['sentiment_polarity'])

    # 3. Calculate average sentiment per community
    print("\nAverage Sentiment per Cluster (based on article's first entity mapping):")
    if community_sentiments_raw:
        for comm_id in sorted(community_sentiments_raw.keys()): # Sort for consistent output
            sentiments = community_sentiments_raw[comm_id]
            if sentiments:
                avg_sentiment = sum(sentiments) / len(sentiments)
                print(f"Community {comm_id}: Average Sentiment = {avg_sentiment:.3f} (from {len(sentiments)} articles)")
            else:
                print(f"Community {comm_id}: No sentiment data.") # Should not happen if sentiments is not empty

        # Optional: Report communities from 'partition' that had no articles mapped
        mapped_communities = set(community_sentiments_raw.keys())
        all_communities = set(partition.values())
        unmapped_communities = all_communities - mapped_communities
        if unmapped_communities:
            print("\nNote: The following entity clusters exist but had no articles mapped to them for sentiment analysis (or no entities from those clusters were found in titles):")
            for comm_id in sorted(list(unmapped_communities)):
                print(f"- Community {comm_id}")
    else:
        print("No articles could be mapped to any community for sentiment analysis.")

# No direct execution code here. This file just defines the function.
