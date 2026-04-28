import spacy
import pandas as pd
import networkx as nx

# Load the English language model globally, or pass it if you prefer
# Loading it here means it's loaded once when this module is imported
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("SpaCy English model 'en_core_web_sm' not found.")
    print("Please run: python -m spacy download en_core_web_sm")
    exit() # Exit if model is critical and not found

def build_knowledge_graph(df):
    """
    Builds a knowledge graph from the DataFrame's 'title' column.
    Nodes are entities, and edges are based on simplified dependency parsing.
    Args:
        df (pd.DataFrame): The input DataFrame containing a 'title' column.
    Returns:
        nx.DiGraph: The constructed NetworkX directed graph.
    """
    G = nx.DiGraph()
    print("Building knowledge graph from text...")

    if 'title' not in df.columns:
        print("Warning: 'title' column not found in DataFrame. Skipping graph building.")
        return G # Return empty graph

    for index, row in df.iterrows():
        title = str(row["title"])  # Ensure title is a string
        doc = nlp(title)

        # Add entities as nodes
        for ent in doc.ents:
            if ent.text.strip(): # Ensure entity text is not empty or just whitespace
                G.add_node(ent.text, label=ent.label_, source_article_id=index) # Added source_article_id for traceability

        # Add relationships as edges using dependency parsing
        # This is a simplified approach, actual relation extraction is more complex
        for token in doc:
            # Check if both the token and its head are recognized as entities and are in the graph
            # This logic needs to be carefully refined for specific relationship types
            head_text = token.head.text.strip()
            token_text = token.text.strip()

            if head_text and token_text and G.has_node(head_text) and G.has_node(token_text):
                # Avoid self-loops unless specifically desired
                if head_text != token_text:
                    G.add_edge(head_text, token_text, relation=token.dep_, source_article_id=index)
            # You might want more sophisticated rules here, e.g., if a verb connects two entities
            # for ent1 in doc.ents:
            #     for ent2 in doc.ents:
            #         # Check dependency path between ent1 and ent2 and infer relation
            #         # This requires more complex logic than simple token.head
            #         pass

    print(f"Knowledge graph built with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    return G