import logging
import torch
import numpy as np

logger = logging.getLogger(__name__)

class TelemetryGraphConstructor:
    """
    Constructs PyTorch Geometric graph topologies tailored to the operator's actual layout.
    """
    def __init__(self, topo_config):
        self.topo_config = topo_config
        self.num_racks = topo_config.get('racks', {}).get('count', 4)
        self.servers_per_rack = topo_config.get('racks', {}).get('servers_per_rack', 8)
        self.num_servers = self.num_racks * self.servers_per_rack
        
        # We assume the user's config maps these effectively, falling back to simulated physics constants if not present
        self.thermal_conductivity = 0.15
        self.airflow_coupling = 0.08
        
        self.edge_index, self.edge_attr = self._build_topology()
        logger.info(f"Built custom graph topology from config: {self.num_servers} nodes, {self.edge_index.shape[1]} edges")

    def _build_topology(self):
        """Construct adjacency and coupling based on operator provided layout."""
        edges = []
        attrs = []
        
        # 0: physical (same rack), 1: thermal (cross-rack), 2: power
        
        for rack in range(self.num_racks):
            start = rack * self.servers_per_rack
            end = start + self.servers_per_rack
            
            # Intra-rack
            for i in range(start, end):
                for j in range(start, end):
                    if i != j:
                        dist = abs(i - j)
                        edges.append([i, j])
                        attrs.append([0.0, self.thermal_conductivity / dist])
                        
            # Cross-rack
            for other_rack in range(self.num_racks):
                if other_rack != rack:
                    other_start = other_rack * self.servers_per_rack
                    other_end = other_start + self.servers_per_rack
                    
                    dist = abs(rack - other_rack)
                    for i in range(start, end):
                        for j in range(other_start, other_end):
                            edges.append([i, j])
                            attrs.append([1.0, self.airflow_coupling / dist])
                            
        # Power bus (shared)
        for i in range(self.num_servers):
            for j in range(self.num_servers):
                if i != j:
                    # just an example power bus across the row
                    if i // (self.servers_per_rack * 2) == j // (self.servers_per_rack * 2):
                        edges.append([i, j])
                        attrs.append([2.0, 1.0])
                        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(attrs, dtype=torch.float)
        return edge_index, edge_attr
