from flask import Flask, request, jsonify
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

app = Flask(__name__)
NUM_BROKERS = 25
BATCH_SIZE = 32
MEMORY_CAPACITY = 10000
GAMMA = 0.95


class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim))

    def forward(self, x):
        return self.fc(x)


class DQNAgent:
    def __init__(self, input_dim, output_dim):
        self.eval_net = DQN(input_dim, output_dim)
        self.target_net = DQN(input_dim, output_dim)
        self.optimizer = optim.Adam(self.eval_net.parameters(), lr=0.001)
        self.memory = deque(maxlen=MEMORY_CAPACITY)
        self.loss_fn = nn.MSELoss()
        self.update_target()
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

    def update_target(self):
        self.target_net.load_state_dict(self.eval_net.state_dict())

    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return random.randint(0, NUM_BROKERS - 1)
        state_tensor = torch.FloatTensor(state)
        q_values = self.eval_net(state_tensor)
        return torch.argmax(q_values).item()

    def store_transition(self, state, action, reward, next_state):
        self.memory.append((state, action, reward, next_state))

    def train(self):
        if len(self.memory) < BATCH_SIZE:
            return
        batch = random.sample(self.memory, BATCH_SIZE)
        states, actions, rewards, next_states = zip(*batch)

        states = torch.FloatTensor(np.array(states))
        next_states = torch.FloatTensor(np.array(next_states))
        q_eval = self.eval_net(states)
        q_next = self.target_net(next_states).detach()

        q_target = q_eval.clone()
        batch_indices = np.arange(BATCH_SIZE)
        q_target[batch_indices, actions] = rewards + GAMMA * q_next.max(1)[0]

        loss = self.loss_fn(q_eval, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)


# 初始化Agent（假设状态维度为25个Broker*5个特征+3个Cloudlet特征=128）
agent = DQNAgent(input_dim=25 * 5 + 3, output_dim=NUM_BROKERS)


@app.route('/get_action', methods=['POST'])
def get_action():
    data = request.get_json()
    state = np.array(data.get('state', []))
    action = agent.choose_action(state)
    return jsonify(int(action))


@app.route('/add_experience', methods=['POST'])
def add_experience():
    data = request.get_json()
    agent.store_transition(
        data['state'],
        data['action'],
        data['reward'],
        data['next_state']
    )
    agent.train()  # 每次添加经验后训练
    return jsonify({"status": "success"})


if __name__ == '__main__':
    app.run(port=5000)