"""Smoke test for all project components."""
import sys
sys.path.insert(0, '.')

print('=' * 60)
print('SMOKE TEST: GNN+RL Datacenter Energy Optimizer')
print('=' * 60)

# 1. Config & Utils
print('\n--- 1. Config & Utils ---')
from src.utils import load_config, set_seed, get_device, calculate_pue, calculate_wue
config = load_config('config.yaml')
set_seed(42)
device = get_device()
print(f'   PUE test: {calculate_pue(20, 15):.3f}')
print(f'   WUE test: {calculate_wue(30, 15):.3f}')

# 2. Data Processor
print('\n--- 2. Data Processor ---')
from src.data_processor import DatacenterSimulator, GraphConstructor
sim = DatacenterSimulator(config)
state = sim.reset('diurnal')
temps = state['inlet_temp'][:4]
print(f'   Initial temps: {[round(t,1) for t in temps]}')

gc = GraphConstructor(config)
graph = gc.state_to_graph(state)
print(f'   Graph: {graph.num_nodes} nodes, {graph.edge_index.shape[1]} edges, x={graph.x.shape}')

state, metrics = sim.step()
print(f'   Step: PUE={metrics["pue"]:.3f}, WUE={metrics["wue"]:.3f}, Power={metrics["total_power_kw"]:.2f}kW')

# 3. GNN Model
print('\n--- 3. GNN Model ---')
import torch
from src.gnn_model import DatacenterGATv2, GNNEncoder, AttentionVisualizer

gnn = DatacenterGATv2(config)
graph_dev = gc.state_to_graph(state).to(device)
with torch.no_grad():
    t, p, r = gnn(graph_dev.x, graph_dev.edge_index, graph_dev.edge_attr)
print(f'   GNN output: temp={t.shape}, power={p.shape}, risk={r.shape}')

enc = GNNEncoder(config)
with torch.no_grad():
    emb = enc(graph_dev.x, graph_dev.edge_index, graph_dev.edge_attr)
print(f'   Encoder output: {emb.shape}')

# Attention test
with torch.no_grad():
    gnn(graph_dev.x, graph_dev.edge_index, graph_dev.edge_attr, return_attention=True)
attn = gnn.get_attention_weights()
print(f'   Attention weights: {len(attn)} layers, shape={attn[0].shape}')

importance = AttentionVisualizer.get_node_importance(gnn, gc.state_to_graph(state), device)
print(f'   Node importance: min={importance.min():.3f}, max={importance.max():.3f}')

rack_attn = AttentionVisualizer.get_rack_attention_matrix(gnn, gc.state_to_graph(state), config, device)
print(f'   Rack attention matrix: {rack_attn.shape}')

# 4. Forecasting
print('\n--- 4. Forecasting ---')
from src.forecasting import TemporalGNN
forecaster = TemporalGNN(config)
graphs = []
for _ in range(12):
    state, _ = sim.step()
    graphs.append(gc.state_to_graph(state))
with torch.no_grad():
    pred = forecaster(graphs)
print(f'   Forecast output: {pred.shape} (horizon x features)')

# 5. Environment
print('\n--- 5. Environment ---')
from src.environment import DatacenterEnv, RuleBasedPolicy, RandomPolicy, StaticPolicy
env = DatacenterEnv(config)
obs, info = env.reset()
print(f'   Obs shape: {obs.shape}')
action = env.action_space.sample()
obs, reward, term, trunc, info = env.step(action)
print(f'   Step: reward={reward:.2f}, PUE={info["pue"]:.3f}, Power={info["total_power_kw"]:.2f}kW')

# 6. Baseline Policies
print('\n--- 6. Baseline Policies ---')
rule = RuleBasedPolicy(config)
a, _ = rule.predict(obs)
print(f'   Rule-based: {[round(x,2) for x in a]}')

rand = RandomPolicy()
a, _ = rand.predict(obs)
print(f'   Random: {[round(x,2) for x in a]}')

static = StaticPolicy()
a, _ = static.predict(obs)
print(f'   Static: {[round(x,2) for x in a]}')

# 7. RL Agent (quick init test)
print('\n--- 7. RL Agent ---')
from src.rl_agent import DatacenterRLAgent
agent = DatacenterRLAgent(config)
print(f'   PPO agent initialized successfully')

print('\n' + '=' * 60)
print('ALL SMOKE TESTS PASSED!')
print('=' * 60)
