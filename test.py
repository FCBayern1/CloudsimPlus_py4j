from flask import Flask, request, jsonify
import numpy as np
import random

app = Flask(__name__)

NUM_BROKERS = 25

@app.route('/get_action', methods =['POST'])
def get_action():
    data = request.get_json()
    state = np.array(data.get('state', []))
    print(f"[Python] Received state vector of length {len(state)}")

    action = random.randint(0, NUM_BROKERS - 1)
    print(f"[Python] Select action {action}")

    return jsonify(action)

if __name__ == '__main__':
    print("RL server running at http://localhost:5000")
    app.run(port=5000)