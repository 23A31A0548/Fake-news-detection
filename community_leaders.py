# scripts/community_leaders.py

import community as community_louvain
import networkx as nx

def get_communities(G):
    """
    Detects communities in a graph G using the Louvain method.
    Args:
        G (nx.Graph): The input NetworkX graph (can be directed, but will be converted to undirected).
    Returns:
        dict: A dictionary mapping node IDs to their community ID.
              Returns an empty dict if the graph has no nodes.
    """
    print("Detecting communities in the graph...")
    if G.number_of_nodes() == 0:
        print("Warning: Graph G has no nodes. Cannot perform community detection.")
        return {} # Return an empty dictionary if no nodes

    # --- IMPORTANT CHANGE HERE ---
    # Convert the directed graph G to an undirected graph G_undirected
    # This sums up edge weights if there are multiple edges between two nodes (e.g., A->B and B->A)
    G_undirected = G.to_undirected()
    # --- END IMPORTANT CHANGE ---

    partition = community_louvain.best_partition(G_undirected) # Use the undirected graph
    print(f"Detected {len(set(partition.values()))} communities.")

    # Optional: You can still print leaders here if you want
    # degrees = dict(G.degree())
    # community_leaders = {}
    # for node, community_id in partition.items():
    #     if community_id not in community_leaders or degrees[node] > degrees[community_leaders[community_id]]:
    #         community_leaders[community_id] = node
    # print("Community Leaders (most connected nodes in this module):")
    # for community_id, leader_node in community_leaders.items():
    #     print(f"Community {community_id}: {leader_node}")

    return partition

# No direct execution code here. This file just defines the function.
