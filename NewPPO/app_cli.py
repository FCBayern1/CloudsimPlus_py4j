import json
import os
import numpy as np
import argparse
from datetime import datetime
from flask import Flask, request, jsonify
from new_ppo_agent import PPOAgent
import threading
import time
import torch


def parse_args():
    parser = argparse.ArgumentParser(description='Federated RL Green Energy Scheduling Server')

    parser.add_argument('--port', type=int, default=5001, help='Flask server port (default: 5001)')
    parser.add_argument('--dc-num', type=int, default=10, help='Number of data centers (default: 10)')
    parser.add_argument('--hosts', type=int, default=25, help='Number of hosts per data center (default: 4)')
    parser.add_argument('--episodes', type=int, default=10, help='Number of episodes to run (default: 20)')

    # PPO hyperparameters
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate (default: 1e-4)')
    parser.add_argument('--global-lr', type=float, default=None,
                        help='Global agent learning rate (default: same as --lr)')
    parser.add_argument('--local-lr', type=float, default=None,
                        help='Local agents learning rate (default: same as --lr)')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor (default: 0.99)')
    parser.add_argument('--clip-eps', type=float, default=0.1, help='PPO clip epsilon (default: 0.1)')
    parser.add_argument('--update-epochs', type=int, default=10, help='PPO update epochs (default: 10)')
    parser.add_argument('--gae-lambda', type=float, default=0.95, help='GAE lambda (default: 0.95)')
    parser.add_argument('--value-coef', type=float, default=0.1, help='Value loss coefficient (default: 0.5)')
    parser.add_argument('--entropy-coef', type=float, default=0.01, help='Entropy coefficient (default: 0.01)')
    parser.add_argument('--max-grad-norm', type=float, default=0.5, help='Max gradient norm (default: 0.5)')

    # Training Configuration
    parser.add_argument('--global-train-threshold', type=int, default=256,
                        help='Global agent training threshold (default: 1024)')
    parser.add_argument('--local-train-threshold', type=int, default=128,
                        help='Local agents training threshold (default: 512)')

    # Environment Configuration
    parser.add_argument('--carbon-factor', type=float, default=0.5,
                        help='Carbon emission factor kg CO2/kWh (default: 0.5)')

    # Model Management
    parser.add_argument('--load-models', action='store_true', help='Load existing models on startup')
    parser.add_argument('--model-dir', type=str, default='model_ppo', help='Model directory (default: model_ppo)')
    parser.add_argument('--metrics-dir', type=str, default='metrics', help='Metrics directory (default: metrics)')

    # other option
    parser.add_argument('--background-training', action='store_true', help='Enable background training')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--clear-logs', action='store_true', help='Clear logs on startup')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Flask server host (default: 0.0.0.0)')

    return parser.parse_args()


# phrase the args
args = parse_args()

# CLI args
DC_NUM = args.dc_num
HOSTS = args.hosts
EPISODE_LIMIT = args.episodes
MODEL_DIR = args.model_dir
METRICS_DIR = args.metrics_dir

# STATE DIM
STATE_DIM_GLOBAL = DC_NUM * 5 + 2 + 2
STATE_DIM_LOCAL = HOSTS * 7 + 4 + 2
ACTION_DIM_GLOBAL = DC_NUM
ACTION_DIM_LOCAL = HOSTS

# Learning rate
GLOBAL_LR = args.global_lr if args.global_lr is not None else args.lr
LOCAL_LR = args.local_lr if args.local_lr is not None else args.lr

# Create a Flask Application
app = Flask(__name__)


# MetricsCollector class
class MetricsCollector:
    def __init__(self, carbon_factor=0.5, num_local_agents=10):
        self.episode_metrics = []
        # Create metrics collector for global agent
        self.training_metrics = {
            'global': {'policy_loss': [], 'value_loss': [], 'entropy': []},
        }
        # Create metrics collector for local agents
        for i in range(num_local_agents):
            self.training_metrics[f'local_{i}'] = {
                'policy_loss': [], 'value_loss': [], 'entropy': []
            }
        self.carbon_emission_factor = carbon_factor
        self.num_local_agents = num_local_agents

    def add_episode_metric(self, data):
        green_utilization = 0
        if 'totalGreenEnergyResource' in data and data['totalGreenEnergyResource'] > 0:
            green_utilization = (data['greenUsed'] / data['totalGreenEnergyResource']) * 100

        brown_energy_j = data['totalUsed'] - data['greenUsed']
        brown_energy_kwh = brown_energy_j * 2.78e-7
        carbon_emission = brown_energy_kwh * self.carbon_emission_factor

        metric = {
            'episode': data['episode'],
            'total_reward': data['totalReward'],
            'green_ratio': data['greenRatio'],
            'green_utilization': green_utilization,
            'green_used': data['greenUsed'],
            'brown_used': brown_energy_j,
            'total_used': data['totalUsed'],
            'total_green': data.get('totalGreenEnergyResource', 0),
            'carbon_emission_kg': carbon_emission,
            'makespan': data.get('makespan', 0),
            'timestamp': datetime.now().isoformat()
        }

        self.episode_metrics.append(metric)
        self.save_metrics()

    def add_training_metric(self, agent_type, policy_loss, value_loss, entropy):
        self.training_metrics[agent_type]['policy_loss'].append(policy_loss)
        self.training_metrics[agent_type]['value_loss'].append(value_loss)
        self.training_metrics[agent_type]['entropy'].append(entropy)

        self.save_metrics()

    def save_metrics(self):
        with open(f"{METRICS_DIR}/episode_metrics.json", "w") as f:
            json.dump(self.episode_metrics, f, indent=2)
        with open(f"{METRICS_DIR}/training_metrics.json", "w") as f:
            json.dump(self.training_metrics, f, indent=2)

    def clear_metrics(self):
        self.episode_metrics = []
        for key in self.training_metrics:
            self.training_metrics[key] = {
                'policy_loss': [], 'value_loss': [], 'entropy': []
            }
        self.save_metrics()

    def get_agent_summary(self):
        summary = {}
        for agent_id, metrics in self.training_metrics.items():
            if metrics['policy_loss']:
                summary[agent_id] = {
                    'total_updates': len(metrics['policy_loss']),
                    'latest_policy_loss': metrics['policy_loss'][-1] if metrics['policy_loss'] else 0,
                    'latest_value_loss': metrics['value_loss'][-1] if metrics['value_loss'] else 0,
                    'latest_entropy': metrics['entropy'][-1] if metrics['entropy'] else 0,
                    'avg_policy_loss': np.mean(metrics['policy_loss'][-100:]) if metrics['policy_loss'] else 0,
                    'avg_value_loss': np.mean(metrics['value_loss'][-100:]) if metrics['value_loss'] else 0,
                    'avg_entropy': np.mean(metrics['entropy'][-100:]) if metrics['entropy'] else 0,
                }
            else:
                summary[agent_id] = {
                    'total_updates': 0,
                    'latest_policy_loss': 0,
                    'latest_value_loss': 0,
                    'latest_entropy': 0,
                    'avg_policy_loss': 0,
                    'avg_value_loss': 0,
                    'avg_entropy': 0,
                }
        return summary


os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

metrics_collector = MetricsCollector(
    carbon_factor=args.carbon_factor,
    num_local_agents=DC_NUM
)

if args.clear_logs:
    metrics_collector.clear_metrics()
    legacy_log_file = "episode_metrics_log.jsonl"
    if os.path.exists(legacy_log_file):
        os.remove(legacy_log_file)
    print("Logs cleared")

print("\n" + "=" * 70)
print("FEDERATED RL GREEN ENERGY SCHEDULING SERVER")
print("=" * 70)
print(f"Configuration:")
print(f"  Data Centers: {DC_NUM}")
print(f"  Hosts per DC: {HOSTS}")
print(f"  Episodes: {EPISODE_LIMIT}")
print(f"  Global State Dim: {STATE_DIM_GLOBAL}")
print(f"  Local State Dim: {STATE_DIM_LOCAL}")
print(f"  Global Action Dim: {ACTION_DIM_GLOBAL}")
print(f"  Local Action Dim: {ACTION_DIM_LOCAL}")
print(f"\nPPO Parameters:")
print(f"  Global Learning Rate: {GLOBAL_LR}")
print(f"  Local Learning Rate: {LOCAL_LR}")
print(f"  Gamma: {args.gamma}")
print(f"  Clip Epsilon: {args.clip_eps}")
print(f"  Update Epochs: {args.update_epochs}")
print(f"  GAE Lambda: {args.gae_lambda}")
print(f"  Value Coefficient: {args.value_coef}")
print(f"  Entropy Coefficient: {args.entropy_coef}")
print(f"  Max Gradient Norm: {args.max_grad_norm}")
print(f"\nTraining Configuration:")
print(f"  Global Train Threshold: {args.global_train_threshold}")
print(f"  Local Train Threshold: {args.local_train_threshold}")
print(f"  Background Training: {args.background_training}")
print(f"\nEnvironment:")
print(f"  Carbon Factor: {args.carbon_factor} kg CO2/kWh")
print(f"  Model Directory: {MODEL_DIR}")
print(f"  Metrics Directory: {METRICS_DIR}")
print(f"\nServer:")
print(f"  Host: {args.host}")
print(f"  Port: {args.port}")
print("=" * 70 + "\n")

EPISODE_COUNTER = 0

# 初始化PPO agents
global_agent = PPOAgent(
    name="global_agent",
    state_dim=STATE_DIM_GLOBAL,
    action_dim=ACTION_DIM_GLOBAL,
    lr=GLOBAL_LR,
    gamma=args.gamma,
    clip_eps=args.clip_eps,
    update_epochs=args.update_epochs,
    gae_lambda=args.gae_lambda,
    value_coef=args.value_coef,
    entropy_coef=args.entropy_coef,
    train_threshold=args.global_train_threshold,
    max_grad_norm=args.max_grad_norm
)

local_agents = [
    PPOAgent(
        name=f"local_agent_{n}",
        state_dim=STATE_DIM_LOCAL,
        action_dim=ACTION_DIM_LOCAL,
        lr=LOCAL_LR,
        gamma=args.gamma,
        clip_eps=args.clip_eps,
        update_epochs=args.update_epochs,
        gae_lambda=args.gae_lambda,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        train_threshold=args.local_train_threshold,
        max_grad_norm=args.max_grad_norm
    ) for n in range(DC_NUM)
]


# if previous models exist, then load the old model
if args.load_models:
    try:
        global_agent.load(f"{MODEL_DIR}/global_agent")
        print("Loaded global agent model")
        for i, agent in enumerate(local_agents):
            agent.load(f"{MODEL_DIR}/local_agent_{i}")
            print(f"Loaded local agent {i} model")
    except Exception as e:
        print(f"Failed to load models: {e}")

# Save the experiment configuration
config = {
    'dc_num': DC_NUM,
    'hosts': HOSTS,
    'episodes': EPISODE_LIMIT,
    'state_dim_global': STATE_DIM_GLOBAL,
    'state_dim_local': STATE_DIM_LOCAL,
    'action_dim_global': ACTION_DIM_GLOBAL,
    'action_dim_local': ACTION_DIM_LOCAL,
    'ppo_params': {
        'global_lr': GLOBAL_LR,
        'local_lr': LOCAL_LR,
        'gamma': args.gamma,
        'clip_eps': args.clip_eps,
        'update_epochs': args.update_epochs,
        'gae_lambda': args.gae_lambda,
        'value_coef': args.value_coef,
        'entropy_coef': args.entropy_coef,
        'max_grad_norm': args.max_grad_norm,
        'global_train_threshold': args.global_train_threshold,
        'local_train_threshold': args.local_train_threshold
    },
    'carbon_factor': args.carbon_factor,
    'timestamp': datetime.now().isoformat()
}

with open(f"{METRICS_DIR}/experiment_config.json", "w") as f:
    json.dump(config, f, indent=2)


# === Flask routing ===

@app.route("/select_action", methods=["POST"])
def select_action():
    state = request.get_json()
    if len(state) != STATE_DIM_GLOBAL:
        print(f"WARNING: Expected state dim {STATE_DIM_GLOBAL}, got {len(state)}")
    action, log_prob, value = global_agent.select_action(state)
    return jsonify({
        "action": action,
        "log_prob": log_prob,
        "value": value
    })


@app.route("/select_action_local", methods=["POST"])
def select_action_local():
    """本地代理选择动作"""
    data = request.get_json()
    broker_id = int(str(data['broker_id']).replace("local_", ""))
    state = data['state']

    if len(state) != STATE_DIM_LOCAL:
        print(f"WARNING: Local state dim expected {STATE_DIM_LOCAL}, got {len(state)}")

    action, log_prob, value = local_agents[broker_id].select_action(state)
    return jsonify({
        "action": action,
        "log_prob": log_prob,
        "value": value
    })


@app.route("/store_experience", methods=["POST"])
def store_experience():
    """存储全局代理经验"""
    data = request.get_json()
    global_agent.store_transition(
        data['state'], data['action'], data['reward'],
        data['nextState'], data['done'], data['log_prob'], data['value']
    )
    return "OK"


@app.route("/store_experience_local", methods=["POST"])
def store_experience_local():
    """存储本地代理经验"""
    data = request.get_json()
    broker_id = int(str(data['broker_id']).replace("local_", ""))
    local_agents[broker_id].store_transition(
        data['state'], data['action'], data['reward'],
        data['nextState'], data['done'], data['log_prob'], data['value']
    )
    return "OK"


@app.route("/start_episode", methods=["POST"])
def start_episode():
    """start a new episode"""
    global EPISODE_COUNTER
    print(f"\n{'=' * 70}")
    print(f"Episode {EPISODE_COUNTER + 1} started.")
    print(f"{'=' * 70}")

    # Reset LSTM hidden states for all agents
    global_agent.reset_hidden()
    for agent in local_agents:
        agent.reset_hidden()

    return "OK"


@app.route("/end_episode", methods=["POST"])
def end_episode():
    global EPISODE_COUNTER
    EPISODE_COUNTER += 1
    print(f"\n{'=' * 70}")
    print(f"Episode {EPISODE_COUNTER} ended.")
    print(f"{'=' * 70}")

    print("\n=== Training Metrics Collection ===")

    # Global agent training metrics
    global_losses = global_agent.get_recent_losses(window=100)
    if global_losses['num_updates'] > 0:
        metrics_collector.add_training_metric(
            'global',
            global_losses['policy_loss'],
            global_losses['value_loss'],
            global_losses['entropy']
        )
        print(f"Global Agent - Updates: {global_losses['num_updates']}, "
              f"Policy: {global_losses['policy_loss']:.4f}, "
              f"Value: {global_losses['value_loss']:.4f}, "
              f"Entropy: {global_losses['entropy']:.4f}")
    else:
        print("Global Agent - No updates yet")

    # 记录每个local agent的训练指标
    local_policy_losses = []
    local_value_losses = []
    local_entropies = []

    print("\nLocal Agents:")
    for i, agent in enumerate(local_agents):
        local_losses = agent.get_recent_losses(window=100)
        buffer_size = len(agent.buffer['rewards'])

        if local_losses['num_updates'] > 0:
            # save the individual metrics of each local agent
            metrics_collector.add_training_metric(
                f'local_{i}',
                local_losses['policy_loss'],
                local_losses['value_loss'],
                local_losses['entropy']
            )

            # calculate the average losses of each local agent
            local_policy_losses.append(local_losses['policy_loss'])
            local_value_losses.append(local_losses['value_loss'])
            local_entropies.append(local_losses['entropy'])

            # 打印每个local agent的信息
            print(f"  Agent {i:2d} - Updates: {local_losses['num_updates']:4d}, "
                  f"Buffer: {buffer_size:4d}, "
                  f"Policy: {local_losses['policy_loss']:7.4f}, "
                  f"Value: {local_losses['value_loss']:7.4f}, "
                  f"Entropy: {local_losses['entropy']:7.4f}")
        else:
            print(f"  Agent {i:2d} - No updates yet, Buffer: {buffer_size:4d}")

    if EPISODE_COUNTER % 5 == 0:
        print("\n" + "=" * 70)
        print("TRAINING SUMMARY (Episode {})".format(EPISODE_COUNTER))
        print("=" * 70)
        summary = metrics_collector.get_agent_summary()

        print(f"{'Agent':<12} {'Updates':<10} {'Avg Policy':<12} {'Avg Value':<12} {'Avg Entropy':<12}")
        print("-" * 70)

        for agent_id in ['global'] + [f'local_{i}' for i in range(DC_NUM)] + ['central']:
            if agent_id in summary:
                s = summary[agent_id]
                print(f"{agent_id:<12} {s['total_updates']:<10} "
                      f"{s['avg_policy_loss']:<12.4f} "
                      f"{s['avg_value_loss']:<12.4f} "
                      f"{s['avg_entropy']:<12.4f}")
        print("=" * 70 + "\n")

    # 检查是否完成所有episodes
    if EPISODE_COUNTER >= EPISODE_LIMIT:

        global_agent.save(f"{MODEL_DIR}/{global_agent.name}")

        # save local agent model
        for i, agent in enumerate(local_agents):
            agent.save(f"{MODEL_DIR}/local_agent_{i}")

        print("\n" + "=" * 70)
        print("All episodes finished!")
        print("Generating visualizations...")
        print("=" * 70)

        # plotting curves
        global_agent.plot_training_curve()
        for i in range(min(3, len(local_agents))):  # 只画前3个local agents
            local_agents[i].plot_training_curve()

        # 保存最终统计
        final_summary = metrics_collector.get_agent_summary()
        with open(f"{METRICS_DIR}/final_summary.json", "w") as f:
            json.dump(final_summary, f, indent=2)

        print("\nFinal models and metrics saved.")
        print("To generate comprehensive metrics visualization, run:")
        print("  python visualize_metrics.py")
        print("  python visualize_individual_agents.py")

    return "OK"


@app.route("/load_model", methods=["POST"])
def load_model():
    """loading the model"""
    try:
        data = request.get_json()
        agent_id = data.get("agent_id", "")

        if agent_id == "global":
            global_agent.load(f"{MODEL_DIR}/global_agent")
            return jsonify({"status": "Global agent loaded successfully"}), 200

        elif agent_id.startswith("local_"):
            index = int(agent_id.replace("local_", ""))
            if 0 <= index < len(local_agents):
                local_agents[index].load(f"{MODEL_DIR}/local_agent_{index}")
                return jsonify({"status": f"Local agent {index} loaded successfully"}), 200
            else:
                return jsonify({"error": "Invalid local agent index"}), 400

        else:
            return jsonify({"error": "Invalid agent_id"}), 400

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/log_episode_metrics", methods=["POST"])
def log_episode_metrics():
    """记录episode指标"""
    data = request.get_json()

    # 添加到metrics collector
    metrics_collector.add_episode_metric(data)

    # 打印美化的摘要
    print(f"\n{'=' * 70}")
    print(f"Episode {data['episode']} Summary:")
    print(f"  Total Reward: {data['totalReward']:.3f}")
    print(f"  Green Energy Ratio: {data['greenRatio']:.2f}%")

    # 计算并显示额外指标
    if metrics_collector.episode_metrics:
        latest = metrics_collector.episode_metrics[-1]
        print(f"  Green Utilization: {latest['green_utilization']:.2f}%")
        print(f"  Carbon Emission: {latest['carbon_emission_kg']:.3f} kg CO2")

    print(f"  Makespan: {data.get('makespan', 0):.2f}s")
    print(f"{'=' * 70}\n")

    with open("episode_metrics_log.jsonl", "a") as f:
        f.write(json.dumps(data) + "\n")

    return "OK"


@app.route("/clear_log", methods=["POST"])
def clear_log():
    """清空日志"""
    # 清空所有日志
    metrics_collector.clear_metrics()

    # 清空旧格式文件
    with open("episode_metrics_log.jsonl", "w") as f:
        f.truncate(0)

    # 重置episode计数器
    global EPISODE_COUNTER
    EPISODE_COUNTER = 0

    print("All logs and metrics cleared")
    return "OK"


@app.route("/trigger_train", methods=["POST"])
def trigger_train():
    """手动触发训练（用于测试）"""
    try:
        # 训练全局代理
        if len(global_agent.buffer['rewards']) > 0:
            global_agent.learn()
            print("Global agent training triggered")

        # 训练本地代理
        for i, agent in enumerate(local_agents):
            if len(agent.buffer['rewards']) > 0:
                agent.learn()
                print(f"Local agent {i} training triggered")

        return "Training triggered", 200
    except Exception as e:
        return f"Training error: {str(e)}", 500


@app.route("/get_metrics", methods=["GET"])
def get_metrics():
    """获取所有指标用于外部分析"""
    return jsonify({
        'episode_metrics': metrics_collector.episode_metrics,
        'training_metrics': metrics_collector.training_metrics,
        'current_episode': EPISODE_COUNTER,
        'config': config
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "episode": EPISODE_COUNTER,
        "agents": {
            "global": "loaded" if hasattr(global_agent, 'policy') else "not loaded",
            "local": len(local_agents),
        },
        "config": {
            "dc_num": DC_NUM,
            "hosts": HOSTS,
            "episodes": EPISODE_LIMIT
        }
    })




# === 后台训练（可选）===
def background_training():
    """后台训练线程"""
    while True:
        try:
            # Global agent训练
            if len(global_agent.buffer['rewards']) > 0:
                global_agent.learn()
                global_agent.save(f"{MODEL_DIR}/global_agent")
                print(f"[Background] Global agent trained and saved")

            # Local agents训练
            for i, agent in enumerate(local_agents):
                if len(agent.buffer['rewards']) > 0:
                    agent.learn()
                    agent.save(f"{MODEL_DIR}/local_agent_{i}")
                    print(f"[Background] Local agent {i} trained and saved")

            time.sleep(10)  # 每10秒检查一次
        except Exception as e:
            print(f"[Background] Training error: {e}")
            time.sleep(30)  # 错误后等待更长时间


if args.background_training:
    print("Starting background training thread...")
    threading.Thread(target=background_training, daemon=True).start()

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Federated RL Server Started")
    print("=" * 70)
    print(f"Listening on http://{args.host}:{args.port}")
    print(f"Metrics will be saved to: ./{METRICS_DIR}/")
    print(f"Models will be saved to: ./{MODEL_DIR}/")
    print("\nEndpoints:")
    print("  - /select_action (POST)")
    print("  - /select_action_local (POST)")
    print("  - /store_experience (POST)")
    print("  - /store_experience_local (POST)")
    print("  - /log_episode_metrics (POST)")
    print("  - /get_metrics (GET)")
    print("  - /health (GET)")
    print("  - /trigger_train (POST)")
    print("  - /clear_log (POST)")
    print("=" * 70 + "\n")

    app.run(host=args.host, port=args.port, debug=args.debug)