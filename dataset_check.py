import os
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import plotly.graph_objects as go
import random
import time
from pprint import pprint
import math
import numpy as np
from scipy.stats import wasserstein_distance
import json
import tarfile
import ijson
import csv
from pathlib import Path

DIRPATH = os.path.abspath(os.path.dirname(__file__))

#print(df.groupby(["fwd_from_channel_id", "fwd_from_channel_post"]).nunique())
#df.groupby(["fwd_from_channel_id", "fwd_from_channel_post"])["peer_id"].nunique().sort_values(ascending=False).to_csv(DIRPATH + r"\\grouped_nunique.csv"
#df.groupby(["fwd_from_channel_id", "fwd_from_channel_post"])["peer_id"].unique().to_csv(DIRPATH + r"\\grouped_unique.csv")
#print(result.sort_values("weight", ascending=False).head(20))


class DataInitialisation():
    def __init__(self, dataset, limit):
        self.dataset = dataset
        self.limit = limit

    def prepare_datasets(self):
        if self.dataset == "University_of_Helsinki":
            df = pd.read_csv(DIRPATH + r"\University of Helsinki\post_fwd.csv")    # University of Helsinki
            df = df.drop_duplicates(subset=["fwd_from_channel_id", "fwd_from_channel_post", "peer_id"])
            result = df.groupby(["fwd_from_channel_id", "peer_id"]).size()
            
            if self.limit:
                result = result.reset_index(name="weight").sort_values("weight", ascending=False).head(self.limit)

            else:
                result = result.reset_index(name="weight").sort_values("weight", ascending=False)


        elif self.dataset == "Teragram":
            df = pd.read_csv(DIRPATH + r"\TeraGram\normalized_forwards.csv")    # TeraGram

            if self.limit:
                result = df.sort_values("weight", ascending=False).head(self.limit)

            else:
                result = df.sort_values("weight", ascending=False)

        elif self.dataset == "Telegram channels graph dataset":
            df = pd.read_csv(DIRPATH + r"\TelegramChannelsGraphDataset\normalized_forwards.csv")

            if self.limit:
                result = df.sort_values("weight", ascending=False).head(self.limit)

            else:
                result = df.sort_values("weight", ascending=False)

        elif self.dataset == "TGDataset":
            df = pd.read_csv(Path(DIRPATH) / "TGDataset" / "normalized_messages.csv")

            df = df.drop_duplicates(subset=["fwd_from_channel_id", "fwd_from_channel_post", "peer_id"])

            result = df.groupby(["fwd_from_channel_id", "peer_id"]).size().reset_index(name="weight")

            result = result.sort_values("weight", ascending=False)

            if self.limit:
                result = result.head(self.limit)

        else:
            return None

        return df, result

    def build_graph(self, results):
        G = nx.DiGraph()

        for instance in results.itertuples(index=False):
            G.add_edge(instance.fwd_from_channel_id, instance.peer_id, weight=instance.weight)

        return G

    def prepare_tgdataset(self):
        folder = Path(DIRPATH) / "TGDataset"
        columns = ["fwd_from_channel_id", "fwd_from_channel_post", "peer_id"]

        with open(folder / "normalized_messages.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(columns)

            for archive in sorted(folder.glob("TGDataset_*.tar.gz")):
                print(f"Processing: {archive.name}")

                with tarfile.open(archive, "r|gz") as tar:
                    for member in tar:
                        if not member.isfile() or not member.name.endswith(".json"):
                            continue

                        with tar.extractfile(member) as json_file:
                            for peer_id, channel in ijson.kvitems(json_file, ""):
                                metadata = {
                                    "channel_id": int(peer_id),
                                    "username": channel.get("username"),
                                    "title": channel.get("title"),
                                    "description": channel.get("description"),
                                    "n_subscribers": channel.get("n_subscribers")
                                }

                                with open(folder / "channel_metadata.jsonl", "a", encoding="utf-8") as meta_file:
                                    meta_file.write(json.dumps(metadata, ensure_ascii=False) + "\n")
                                
                                for category in ["text_messages", "generic_media"]:
                                    for message in channel.get(category, {}).values():
                                        if not message.get("is_forwarded"):
                                            continue

                                        source = message.get("forwarded_from_id")
                                        post = message.get("forwarded_message_date")

                                        if source is not None and post is not None:
                                            writer.writerow([source, post, peer_id])

        df = pd.read_csv(folder / "normalized_messages.csv")
        df = df.drop_duplicates(subset=columns)

        return df

    def initialise_data(self):
        df, results = self.prepare_datasets()
        G = self.build_graph(results)

        return df, G

class GraphVisualization():
    def __init__(self, G):
        self.G = G

    def visualization(self):
        pos = nx.spring_layout(self.G, dim=3, seed=7)

        # Kanten
        ex, ey, ez = [], [], []
        edge_weights = []

        for a, b, data in self.G.edges(data=True):
            ex.extend([pos[a][0], pos[b][0], None])
            ey.extend([pos[a][1], pos[b][1], None])
            ez.extend([pos[a][2], pos[b][2], None])
            edge_weights.extend([data["weight"]] * 3)

        # Knoten
        nodes = list(self.G.nodes())
        x, y, z = zip(*(pos[n] for n in nodes))

        fig = go.Figure()

        fig.add_trace(go.Scatter3d(
            x=ex, y=ey, z=ez, mode="lines",
            line=dict(
                color=edge_weights,
                colorscale="RdYlBu_r",
                width=3,
                showscale=True,
                colorbar=dict(title="Kantengewicht")
            ),
            hoverinfo="skip"
        ))

        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode="markers",
            text=[str(n) for n in nodes],
            hoverinfo="text",
            marker=dict(
                size=6,
                color=[self.G.degree(n, weight="weight") for n in nodes],
                colorscale="RdYlBu_r",
                showscale=True,
                colorbar=dict(title="Forward Weight")
            )
        ))

        fig.update_layout(
            template="plotly_dark", showlegend=False,
            scene=dict(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False),
            margin=dict(l=0, r=0, t=0, b=0)
        )

        fig.show()

class HillClimbing:
    def __init__(self, G, k, time_limit):
        self.graph = G
        self.k = k
        self.time_limit = time_limit
        self.results = []

    @staticmethod
    def get_random_number(range):
        return random.randrange(range)

    def successors_predecessors(self, direction, current_node, seen):
        directions = ["successors", "predecessors"] if direction == 1 else ["predecessors", "successors"]

        for current_direction in directions:
            if current_direction == "successors":
                neighbors_list = list(self.graph.successors(current_node))
            else:
                neighbors_list = list(self.graph.predecessors(current_node))

            available = [node for node in neighbors_list if node not in seen]

            if not available:
                continue

            next_node = random.choice(available)

            if current_direction == "successors":
                weight = self.graph[current_node][next_node]["weight"]
            else:
                weight = self.graph[next_node][current_node]["weight"]

            return next_node, weight

        return None, None


    def find_starting_group(self, starting_node):
        current_nodes = [{"node": starting_node, "neighbor": None, "weight":None}]
        seen = {starting_node}
        nodes_without_neighbors = set()
        while_counter = 0

        while len(seen) < self.k:
            if not (seen - nodes_without_neighbors):
                return None

            if len(self.graph) < self.k:
                return None

            if while_counter == 0:
                current_node = starting_node

                direction = self.get_random_number(2)
                next_node, weight = self.successors_predecessors(direction, starting_node, seen)

                if next_node is None:
                    return None
    
                seen.add(next_node)

                current_nodes[-1]["neighbor"] = next_node
                current_nodes[-1]["weight"] = weight


            else:
                current_node = random.choice(tuple(seen - nodes_without_neighbors))

                direction = self.get_random_number(2)
                counter = 0
                
                next_node, weight = self.successors_predecessors(direction, current_node, seen)

                if next_node is None:
                    nodes_without_neighbors.add(current_node)
                    while_counter += 1
                    continue

                seen.add(next_node)
                current_nodes.append({"node": current_node, "neighbor": next_node, "weight": weight})

            while_counter += 1

        return current_nodes if len(seen) == self.k else None

    def update_results(self, current_group, n_final_groups):
        current_group_fitness = current_group["fitness"]

        if any(entry["group"]["group"] == current_group["group"] for entry in self.results):    # group already in results?
            return

        if not self.results or len(self.results) < n_final_groups:
            self.results.append({"group": current_group})
            return

        else:
            self.results.sort(key=lambda entry: entry["group"]["fitness"])

            if self.results[0]["group"]["fitness"] < current_group_fitness:
                self.results.pop(0)
                self.results.append({"group": current_group})
                return

        return


    def hill_climbing(self):
        n_final_groups = 20
        start_time = time.perf_counter()
        deadline = start_time + self.time_limit
        nodes = list(self.graph.nodes())
        small_group_starting_nodes = []
        H = self.graph.to_undirected(as_view=True)  # Use the undirected view to find reachable nodes
                                                    # Fitness is evaluated on the original directed graph

        for current_node in nodes:

            if time.perf_counter() >= deadline:
                break

            reachable = nx.single_source_shortest_path_length(H, current_node, cutoff=10)   # max 10 edges

            starting_group = self.find_starting_group(current_node)

            if starting_group is None:
                small_group_starting_nodes.append(current_node)
                continue

            current_group_nodes = [node["node"] for node in starting_group]
            current_group_nodes.extend([node["neighbor"] for node in starting_group])
            current_group_nodes = set(current_group_nodes)
            current_sub_graph = self.graph.subgraph(current_group_nodes)
            current_fitness = current_sub_graph.size("weight")

            while time.perf_counter() < deadline:
                cache = []

                for removable_node in current_group_nodes.copy():
                    if time.perf_counter() >= deadline:
                        break

                    temporary_group_nodes = current_group_nodes.copy()
                    temporary_group_nodes.remove(removable_node)

                    for candidate in reachable:
                        if time.perf_counter() >= deadline:
                            break

                        if candidate not in current_group_nodes and any(H.has_edge(candidate, node) for node in temporary_group_nodes):
                            candidate_group = temporary_group_nodes.copy()
                            candidate_group.add(candidate)

                            temporary_sub_graph = self.graph.subgraph(candidate_group)

                            if not nx.is_weakly_connected(temporary_sub_graph):
                                continue

                            temporary_fitness = temporary_sub_graph.size("weight")

                            if temporary_fitness > current_fitness:
                                cache.append({
                                    "group": candidate_group.copy(),
                                    "candidate_node": candidate,
                                    "removed_node": removable_node,
                                    "fitness": temporary_fitness
                                })

                if not cache:
                    break

                cache.sort(key=lambda entry: entry["fitness"], reverse=True)

                current_group_nodes = cache[0]["group"].copy()
                current_fitness = cache[0]["fitness"]

            self.update_results({
                "group": current_group_nodes.copy(),
                "fitness": current_fitness
            }, n_final_groups)

        self.results.sort(key=lambda entry: entry["group"]["fitness"], reverse=True)
        print("Hillclimbing finished")
        return self.results

class SimulatedAnnealing:
    def __init__(self, G, k, T, T_min, alpha, time_limit):
            self.graph = G
            self.k = k
            self.Temperature = T
            self.T_min = T_min
            self.alpha = alpha
            self.time_limit = time_limit
            self.results = []
    
    @staticmethod
    def get_random_number(range):
        return random.randrange(range)

    def successors_predecessors(self, direction, current_node, seen):
        directions = ["successors", "predecessors"] if direction == 1 else ["predecessors", "successors"]

        for current_direction in directions:
            if current_direction == "successors":
                neighbors_list = list(self.graph.successors(current_node))
            else:
                neighbors_list = list(self.graph.predecessors(current_node))

            available = [node for node in neighbors_list if node not in seen]

            if not available:
                continue

            next_node = random.choice(available)

            if current_direction == "successors":
                weight = self.graph[current_node][next_node]["weight"]
            else:
                weight = self.graph[next_node][current_node]["weight"]

            return next_node, weight

        return None, None


    def find_starting_group(self, starting_node):
        current_nodes = [{"node": starting_node, "neighbor": None, "weight":None}]
        seen = {starting_node}
        nodes_without_neighbors = set()
        while_counter = 0

        while len(seen) < self.k:
            if not (seen - nodes_without_neighbors):
                return None

            if len(self.graph) < self.k:
                return None

            if while_counter == 0:
                current_node = starting_node

                direction = self.get_random_number(2)
                next_node, weight = self.successors_predecessors(direction, starting_node, seen)

                if next_node is None:
                    return None
    
                seen.add(next_node)

                current_nodes[-1]["neighbor"] = next_node
                current_nodes[-1]["weight"] = weight


            else:
                current_node = random.choice(tuple(seen - nodes_without_neighbors))

                direction = self.get_random_number(2)
                counter = 0
                
                next_node, weight = self.successors_predecessors(direction, current_node, seen)

                if next_node is None:
                    nodes_without_neighbors.add(current_node)
                    while_counter += 1
                    continue

                seen.add(next_node)
                current_nodes.append({"node": current_node, "neighbor": next_node, "weight": weight})

            while_counter += 1

        return current_nodes if len(seen) == self.k else None

    def update_results(self, current_group, n_final_groups):
        current_group_fitness = current_group["fitness"]

        if any(entry["group"]["group"] == current_group["group"] for entry in self.results):    # group already in results?
            return

        if not self.results or len(self.results) < n_final_groups:
            self.results.append({"group": current_group})
            return

        else:
            self.results.sort(key=lambda entry: entry["group"]["fitness"])

            if self.results[0]["group"]["fitness"] < current_group_fitness:
                self.results.pop(0)
                self.results.append({"group": current_group})
                return

        return

    @staticmethod
    def decide(delta_fitness, Tempterature):
        nonce = random.random()
        acceptance_probability = math.exp(delta_fitness / Tempterature)

        if nonce < acceptance_probability:
            return "accept"

        else:
            return "reject"

    def evaluate_fitness(self, group):
        sub_graph = self.graph.subgraph(group)
        fitness = sub_graph.size("weight")

        return fitness


    def simulated_annealing(self):
        n_final_groups = 20
        start_time = time.perf_counter()
        deadline = start_time + self.time_limit
        nodes = list(self.graph.nodes())
        random.shuffle(nodes)
        small_group_starting_nodes = []
        H = self.graph.to_undirected(as_view=True)

        for current_node in nodes:
            Temperature = self.Temperature
        
            if time.perf_counter() >= deadline:
                break

            reachable = nx.single_source_shortest_path_length(H, current_node, cutoff=10)   # max 10 edges

            starting_group = self.find_starting_group(current_node)


            if starting_group is None:
                small_group_starting_nodes.append(current_node)
                continue


            current_group_nodes = [node["node"] for node in starting_group]
            current_group_nodes.extend([node["neighbor"] for node in starting_group])
            current_group_nodes = set(current_group_nodes)
            current_fitness = self.evaluate_fitness(current_group_nodes)

            best_group = current_group_nodes.copy()
            best_fitness = current_fitness
            #######################################

            while time.perf_counter() < deadline and Temperature > self.T_min:

                random_node = random.choice(tuple(current_group_nodes))
                temporary_group = {node for node in current_group_nodes if node != random_node}#

                random_reachable_node = None
                available_nodes = set(reachable) - current_group_nodes

                if not available_nodes:
                    break

                available_nodes = {
                    node for node in available_nodes
                    if any(H.has_edge(node, temp_node) for temp_node in temporary_group)
                }

                if not available_nodes:
                    Temperature *= self.alpha
                    continue

                random_reachable_node = random.choice(tuple(available_nodes))
                
                temporary_group.add(random_reachable_node)

                temporary_sub_graph = self.graph.subgraph(temporary_group)

                if not nx.is_weakly_connected(temporary_sub_graph):
                    Temperature *= self.alpha
                    continue

                temporary_fitness = self.evaluate_fitness(temporary_group)

                if temporary_fitness > current_fitness:
                    current_group_nodes = temporary_group
                    current_fitness = temporary_fitness

                else:
                    delta_fitness =  temporary_fitness - current_fitness
                    decision = self.decide(delta_fitness, Temperature)

                    if decision == "accept":
                        current_group_nodes = temporary_group
                        current_fitness = temporary_fitness

                if temporary_fitness > best_fitness:
                    best_group = temporary_group
                    best_fitness = temporary_fitness

                Temperature = Temperature * self.alpha

            self.update_results({
                    "group": best_group.copy(),
                    "fitness": best_fitness
                }, n_final_groups)

        self.results.sort(key=lambda entry: entry["group"]["fitness"], reverse=True)
        print("Simulated Annealing finished")
        return self.results

class PatternIdentification:
    def __init__(self, cluster_results, df, G, k):
        self.cluster_results = cluster_results
        self.df = df
        self.G = G
        self.k = k
        self.external_forwarding = {}

    def relevant_message_extraction(self, clusters):   # Messages responsible for the weight of edges are being extracted
        df_clusters = self.df.loc[(self.df["fwd_from_channel_id"].isin(clusters)) & (self.df["peer_id"].isin(clusters)), :]
        relevant_messages_dicts = {}

        for instance in df_clusters.itertuples(index=False):

            if not self.G.has_edge(instance.fwd_from_channel_id, instance.peer_id):
                continue

            key = (
                instance.fwd_from_channel_id,
                instance.fwd_from_channel_post
            )

            if key in relevant_messages_dicts:
                relevant_messages_dicts[key]["peers"].add(instance.peer_id)
                continue

            relevant_messages_dicts[key] = {
                    "peers": {instance.peer_id}
            }

        return relevant_messages_dicts

    def calculate_relation(self, group, cluster_fitness, relevant_messages, relevant_counts):
        n_cluster_relevant_messages = len(relevant_messages)

        if not n_cluster_relevant_messages:
            return None
        
        R_cluster = cluster_fitness / (n_cluster_relevant_messages * self.k)

        n_group_relevant_messages = relevant_counts.get(group, 0)

        if not R_cluster:
            return None

        R_group = n_group_relevant_messages / n_cluster_relevant_messages

        Rel_group_cluster = R_group / R_cluster

        return Rel_group_cluster

    def find_external_peers(self, cluster_id, cluster_fitness, clusters, relevant_messages, current_relevant_messages, threshold, relevant_counts):
        found = 0

        for cluster_group in clusters:
            relevant_messages_keys = list(current_relevant_messages.keys())
            specific_group_messages = [key[1] for key in relevant_messages_keys if key[0] == cluster_group]

            forwarding_sequence = self.df.loc[(self.df["fwd_from_channel_post"].isin(specific_group_messages)) & (self.df["fwd_from_channel_id"] == cluster_group) & (~self.df["peer_id"].isin(clusters))]

            if not forwarding_sequence.empty:
                successors = forwarding_sequence["peer_id"].unique()

                for successor in successors:
                    Rel_group_cluster = self.calculate_relation(successor, cluster_fitness, relevant_messages, relevant_counts)

                    if not Rel_group_cluster:
                        continue

                    if Rel_group_cluster < threshold:
                        continue

                    found += 1

                    external_forwarding_sequence = {
                        "source_id": cluster_group,
                        "message": forwarding_sequence.loc[forwarding_sequence["peer_id"] == successor, "fwd_from_channel_post"].to_list(),
                        "Rel_group_cluster": Rel_group_cluster
                    }

                    if successor in self.external_forwarding[cluster_id]:
                        self.external_forwarding[cluster_id][successor].append(external_forwarding_sequence)
                        continue

                    self.external_forwarding[cluster_id][successor] = [external_forwarding_sequence]

        return found


    def pattern_identifier(self, threshold=0.1):
        for cluster_id, entry in enumerate(self.cluster_results):            
            self.external_forwarding[cluster_id] = {}
            cluster_fitness = entry["group"]["fitness"]
            cluster = entry["group"]["group"].copy()

            relevant_messages = self.relevant_message_extraction(cluster)
            current_relevant_messages = self.relevant_message_extraction(cluster).copy()

            keys = ["fwd_from_channel_id", "fwd_from_channel_post"]
            relevant_df = pd.DataFrame(relevant_messages.keys(), columns=keys)
            matched = self.df.merge(relevant_df, on=keys, how="inner")
            relevant_counts = matched.groupby("peer_id").size().to_dict()

            while True:
                found = self.find_external_peers(cluster_id, cluster_fitness, cluster, relevant_messages, current_relevant_messages, threshold, relevant_counts)
                if found == 0:
                    break

                cluster.update(self.external_forwarding[cluster_id].keys())
                current_relevant_messages = self.relevant_message_extraction(cluster)

        return self.external_forwarding

class FingerprintGeneration():
    def __init__(self, df, G, external_forwarding, cluster_results, k):
        self.df = df
        self.G = G
        self.fingerprint = {}
        self.external_forwarding = external_forwarding
        self.pattern_graphs = {}
        self.cluster_results = cluster_results
        self.k = k

    def graph_generator(self, cluster_id, external_peers):
        cluster = self.cluster_results[cluster_id]["group"]["group"]
        pattern_graph = self.pattern_graphs[cluster_id]
        pattern_graph.add_nodes_from(cluster, relation=1.0)

        for peer in external_peers:
            Rel_group_cluster = external_peers[peer][0]["Rel_group_cluster"]
            pattern_graph.add_node(peer, relation=Rel_group_cluster)

        pattern_graph.add_edges_from(
            self.G.subgraph(pattern_graph.nodes()).edges(data=True)
        )

    def group_amount(self, cluster_id): # just metadata
        self.fingerprint[cluster_id]["amount_of_nodes"] = self.pattern_graphs[cluster_id].number_of_nodes()

    def relations_each_group(self, cluster_id, external_peers):
        self.fingerprint[cluster_id]["relations_each_group"] = []

        for peer in external_peers:
            self.fingerprint[cluster_id]["relations_each_group"].append(external_peers[peer][0]["Rel_group_cluster"])

    def mean_decreasing_factor(self, cluster_id):
        count_decreasing_difference = 0
        count_drecreasing_edges = 0
        relation_reductions = []
        mean_decreasing_factor = None

        for source, target in self.pattern_graphs[cluster_id].edges():
            difference = self.pattern_graphs[cluster_id].nodes[source]["relation"] - self.pattern_graphs[cluster_id].nodes[target]["relation"]

            if difference > 0:
                count_decreasing_difference += difference
                count_drecreasing_edges += 1
                relation_reductions.append(difference)

        if count_drecreasing_edges > 0:
            mean_decreasing_factor = count_decreasing_difference / count_drecreasing_edges

        self.fingerprint[cluster_id]["mean_decreasing_factor"] = mean_decreasing_factor
        return relation_reductions

    def variance_decreasing_factor(self, cluster_id, relation_reductions): # Wassersteindistance -> the cost of an optimal transport plan to convert one distribution into the other

        if not relation_reductions:
            self.fingerprint[cluster_id]["variance_decreasing_factor"] = None
            self.fingerprint[cluster_id]["deviations_decreasing_factor"] = []
            return
        
        variance = pd.Series(relation_reductions).var(ddof=0)
        deviations = (pd.Series(relation_reductions) - pd.Series(relation_reductions).mean()).abs().to_list()

        self.fingerprint[cluster_id]["variance_decreasing_factor"] = variance   # relative similarity
        self.fingerprint[cluster_id]["deviations_decreasing_factor"] = deviations # Wassersteindistance

    def message_fanout(self, cluster_id, external_forwarding):   # Wassersteindistance
        external_forwarding_keys = {}

        for peer, entries in external_forwarding[cluster_id].items():
            for entry in entries:
                for message_id in entry["message"]:
                    key = (entry["source_id"], message_id)

                    if key not in external_forwarding_keys:
                        external_forwarding_keys[key] = set()

                    external_forwarding_keys[key].add(peer)
        
        message_fanout = [len(peers) for peers in external_forwarding_keys.values() if peers]
        message_fanout = np.log1p(message_fanout).tolist()
        self.fingerprint[cluster_id]["message_fanout"] = message_fanout

    def threshold_sensitivity(self, cluster_id, external_forwardning_trheshold_sens):

        retentions = []

        relations = [external_forwardning_trheshold_sens[cluster_id][peer][0]["Rel_group_cluster"] for peer in external_forwardning_trheshold_sens[cluster_id].keys()]
        total_relations = sum(relations)

        if total_relations == 0:
            self.fingerprint[cluster_id]["Threshold_sensitivity"] = []
            return

        thresholds = [0.025, 0.05, 0.1, 0.15, 0.25, 0.5]

        for threshold in thresholds:
            retained = sum(r for r in relations if r >= threshold)
            retention = retained / total_relations
            retentions.append(retention)

        self.fingerprint[cluster_id]["Threshold_sensitivity"] = retentions
        

    def general(self):
        pattern_identification = PatternIdentification(self.cluster_results, self.df, self.G, self.k)
        external_forwardning_trheshold_sens = pattern_identification.pattern_identifier(threshold=0)

        for cluster_id, external_peers in self.external_forwarding.items():
            self.fingerprint[cluster_id] = {}
            self.pattern_graphs[cluster_id] = nx.DiGraph()
            self.graph_generator(cluster_id, external_peers)
            self.group_amount(cluster_id)
            self.relations_each_group(cluster_id, external_peers)
            relation_reductions = self.mean_decreasing_factor(cluster_id)
            self.variance_decreasing_factor(cluster_id, relation_reductions)
            self.message_fanout(cluster_id, external_forwardning_trheshold_sens)
            self.threshold_sensitivity(cluster_id, external_forwardning_trheshold_sens)

        return self.fingerprint

class Fingerprintmatching():
    def __init__(self):
        with open(DIRPATH + r"\\fingerprints\\fingerprints.jsonl", "r") as file:
            self.fingerprints = [json.loads(line) for line in file]

    def wasserstein_dist(self, value_to_match, data_value):     # -> less distance - more similar (cheaper cost to transform one into another)
        if not value_to_match or not data_value:
            return None

        wasserstein_dist = wasserstein_distance(value_to_match, data_value)
        wasserstein_dist_normalized = 1 / (1 + wasserstein_dist)      # SA: higher value is an improvement

        return wasserstein_dist_normalized

    def relative_similarity(self, value_to_match, data_value):

        if value_to_match is None or data_value is None:
            return None

        if value_to_match == 0 and data_value == 0:
            return 1

        relative_similarity = abs(value_to_match - data_value) / max(value_to_match, data_value)
        relative_similarity_normalized = 1- relative_similarity

        return relative_similarity_normalized

    def mean_absolute_difference(self, value_array_to_match, value_array_data):
        if not value_array_to_match or not value_array_data:
            return None
        
        mean_absolute_difference = sum(abs(m - d) for m, d in zip(value_array_to_match, value_array_data)) / len(value_array_to_match)
        mean_absolute_difference_normalized = 1 - mean_absolute_difference

        return mean_absolute_difference_normalized

    def match(self, fingerprint_to_match):
        fingerprint_matches = []
        fingerprint_matches_evaluation = []
        wasserstein_keys = ["relations_each_group", "deviations_decreasing_factor", "message_fanout"]
        relative_similarity_keys = ["mean_decreasing_factor", "variance_decreasing_factor"]

        for index, fingerprint_data in enumerate(self.fingerprints):
            fingerprint_matches.append({})
            for key, value in fingerprint_to_match.items():
                if key in wasserstein_keys:
                    wasserstein_dist = self.wasserstein_dist(fingerprint_to_match[key], fingerprint_data[key])
                    fingerprint_matches[index][key] = wasserstein_dist

                elif key in relative_similarity_keys:
                    relative_similarity = self.relative_similarity(fingerprint_to_match[key], fingerprint_data[key])
                    fingerprint_matches[index][key] = relative_similarity

                elif key == "Threshold_sensitivity":
                    mean_absolute_difference = self.mean_absolute_difference(fingerprint_to_match[key], fingerprint_data[key])
                    fingerprint_matches[index][key] = mean_absolute_difference

        for fingerprint_match in fingerprint_matches:
            if None in fingerprint_match.values():
                continue

            similarity = sum(fingerprint_match.values()) / len(fingerprint_match)
            fingerprint_matches_evaluation.append(similarity)

        return max(fingerprint_matches_evaluation, default=0.0)

class FingerprintBasedSA(SimulatedAnnealing):
    def __init__(self, G, k, T, T_min, alpha, time_limit, df):
        super().__init__(G, k, T, T_min, alpha, time_limit)
        self.candidate_counter = 0

        self.df = df
        self.fingerprint_matching = Fingerprintmatching()

    def generate_fingerprint(self, group):
        internal_fitness = super().evaluate_fitness(group)      # -> inherited method

        cluster_results = [{
            "group": {
                "group": group,
                "fitness": internal_fitness
            }
        }]

        pattern_identification = PatternIdentification(
            cluster_results, self.df, self.graph, self.k
        )

        external_forwarding = pattern_identification.pattern_identifier()

        fingerprint_generation = FingerprintGeneration(
            self.df, self.graph, external_forwarding, cluster_results, self.k
        )

        fingerprints = fingerprint_generation.general()

        return fingerprints[0]

    def evaluate_fitness(self, group):
        start_time = time.perf_counter()

        fingerprint = self.generate_fingerprint(group)
        similarity = self.fingerprint_matching.match(fingerprint)

        self.candidate_counter += 1

        print(
            f"Candidate: {self.candidate_counter} | "
            f"Similarity: {similarity:.4f} | "
            f"Time: {time.perf_counter() - start_time:.2f}s",
            flush=True
        )

        if similarity >= 0.8:
            result = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "group": list(group),
                "similarity": similarity,
                "internal_fitness": super().evaluate_fitness(group),
                "fingerprint": fingerprint,
                "candidate_number": self.candidate_counter,
                "evaluation_time": time.perf_counter() - start_time,
            }

            print(60 * "=")
            print("Fingerprint Match detected!")
            print(f"Similarity: {similarity:.4f}")
            print(f"Cluster: {group}")
            print(f"Internal Fitness: {result['internal_fitness']}")
            print(60 * "=")

            with open(DIRPATH + r"\fingerprints\detection_results.jsonl", "a") as file:     # Could be edited without threshold for test reasons
                file.write(json.dumps(result) + "\n")

        return similarity

def main():
    # general settings
    mode = "generation"  # "generation" or "detection"
    reference_data_set = "University_of_Helsinki"       # ["University_of_Helsinki", "Teragram", "Telegram channels graph dataset"]
    test_dataset = "TGDataset"
    k = 10      # Number of channels per cluster
    limit = 500        # Keep the 500 highest-weighted directed edges (None: complete graph)
    time_limit = 120

    # Simulated Annealing
    T = 20000
    T_min = 1
    alpha = 0.95

    # Fingerprinting
    similarity_threshold = 0.8

    if mode == "generation":
        data_initialisation = DataInitialisation(reference_data_set, limit)
        df, G = data_initialisation.initialise_data()


        r"""
        graph_visualization = GraphVisualization
        graph_visualization.visualization(results)
        """

        print(f"Nodes: {G.number_of_nodes()}")
        print(f"Edges: {G.number_of_edges()}")

        hillclimbing = HillClimbing(G, k, time_limit)
        cluster_results = hillclimbing.hill_climbing()
        print(60*"=")
        print("Hillclimbing")
        pprint(cluster_results)
        print(60*"=")

        simulated_annealing = SimulatedAnnealing(G, k, T, T_min, alpha, time_limit)
        cluster_results = simulated_annealing.simulated_annealing()

        pprint(cluster_results)

        pattern_identification = PatternIdentification(cluster_results, df, G, k)

        external_forwarding = pattern_identification.pattern_identifier()

        print(6*"=")
        print("Simulated Annealing")
        pprint(cluster_results)
        print(60*"=")
        print("External Forwarding")
        pprint(external_forwarding)
        print(60*"=")

        r"""        # Reference fingerprints already generated
        fingerprint_generation = FingerprintGeneration(df, G, external_forwarding, cluster_results, k)
        fingerprints = fingerprint_generation.general()

        with open(DIRPATH + r"\\fingerprints\\fingerprints.jsonl", "w") as file:
            for fingerprint in fingerprints.values():
                file.write(json.dumps(fingerprint) + "\n")
        """

    elif mode == "detection":
        data_initialisation = DataInitialisation(test_dataset, limit)
        df, G = data_initialisation.initialise_data()

        fingerprint_based_sa = FingerprintBasedSA(G, k, 0.1, 0.001, alpha, time_limit, df)
        fingerprint_matching_results = fingerprint_based_sa.simulated_annealing()

        detected_clusters = [entry for entry in fingerprint_matching_results if entry["group"]["fitness"] >= similarity_threshold]

        pprint(detected_clusters)

if __name__ == "__main__":
    main()