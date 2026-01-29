"""
my_agent.py
Agent Q-Learning tabulaire pour Corridor (Quoridor simplifié).
"""

import random
import pickle
from typing import Dict, List
from corridor import Corridor, Action
from corridor_starter import BaseAgent


class QLearningAgent(BaseAgent):
    def __init__(
        self,
        name: str = "QLearningAgent",
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 0.3,
        epsilon_decay: float = 0.999,
        min_epsilon: float = 0.05,
    ):
        super().__init__(name=name)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        # q_table[state_key][action_key] = value
        self.q_table: Dict[str, Dict[str, float]] = {}

        self.training_stats = {
            "episodes": 0,
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "total_reward": 0.0,
            "game_lengths": [],
        }

    def _state_to_key(self, obs: Dict) -> str:
        """
        Représentation compacte de l'état (réduction de l'espace):
          - positions pions
          - joueur courant
          - murs restants (les deux joueurs)
          - distance Manhattan à la ligne but (pour joueur courant)
          - murs proches du pion courant (top-k)
        """
        N = obs["N"]
        p1 = obs["p1"]
        p2 = obs["p2"]
        to_play = obs["to_play"]

        wl1 = obs["walls_left"][1]
        wl2 = obs["walls_left"][2]

        current_pos = p1 if to_play == 1 else p2
        target_row = N - 1 if to_play == 1 else 0
        dist = abs(current_pos[0] - target_row)

        H = obs["H"]
        V = obs["V"]

        walls_nearby = []
        r0, c0 = current_pos
        for r in range(max(0, r0 - 2), min(N, r0 + 3)):
            for c in range(max(0, c0 - 2), min(N, c0 + 3)):
                if (r, c) in H:
                    walls_nearby.append(f"H{r},{c}")
                if (r, c) in V:
                    walls_nearby.append(f"V{r},{c}")
        walls_nearby = sorted(walls_nearby)[:6]

        return f"{to_play}|{p1}|{p2}|wl{wl1},{wl2}|d{dist}|{'.'.join(walls_nearby)}"

    def _action_to_key(self, action: Action) -> str:
        return str(action)

    def select_action(self, env: Corridor, obs: Dict) -> Action:
        legal_actions = env.legal_actions()
        if not legal_actions:
            raise RuntimeError("Aucune action légale disponible.")

        state_key = self._state_to_key(obs)

        # Exploration
        if random.random() < self.epsilon:
            return self._explore_action(legal_actions, env, obs)

        # Exploitation
        best_action = None
        best_value = -float("inf")

        state_actions = self.q_table.get(state_key, {})
        for a in legal_actions:
            v = state_actions.get(self._action_to_key(a), None)
            if v is not None and v > best_value:
                best_value = v
                best_action = a

        if best_action is None:
            return self._heuristic_action(legal_actions, env, obs)

        return best_action

    def _explore_action(self, legal_actions: List[Action], env: Corridor, obs: Dict) -> Action:
        # Exploration mixée (pour éviter exploration totalement stupide)
        if random.random() < 0.7:
            return random.choice(legal_actions)
        return self._heuristic_action(legal_actions, env, obs)

    def _heuristic_action(self, legal_actions: List[Action], env: Corridor, obs: Dict) -> Action:
        """
        Heuristique:
          - si l'adversaire est plus proche: tentative de mur utile
          - sinon: meilleur déplacement via shortest_path_length
        """
        me = obs["to_play"]
        opp = 2 if me == 1 else 1

        move_actions = [a for a in legal_actions if a[0] == "M"]
        wall_actions = [a for a in legal_actions if a[0] == "W"]

        my_d = env.shortest_path_length(me) or (env.N * 2)
        opp_d = env.shortest_path_length(opp) or (env.N * 2)

        # Mur si l'adversaire menace (probabilité modérée)
        if wall_actions and opp_d < my_d and obs["walls_left"][me] > 0 and random.random() < 0.4:
            best_wall = None
            best_inc = 0
            for w in wall_actions:
                e2 = env.clone()
                e2.step(w)
                new_opp_d = e2.shortest_path_length(opp) or (env.N * 2)
                inc = new_opp_d - opp_d
                if inc > best_inc:
                    best_inc = inc
                    best_wall = w
            if best_wall and best_inc > 0:
                return best_wall

        # Sinon meilleur move
        if move_actions:
            best_move = None
            best_new_d = float("inf")
            for m in move_actions:
                e2 = env.clone()
                e2.step(m)
                new_d = e2.shortest_path_length(me) or (env.N * 2)
                if new_d < best_new_d:
                    best_new_d = new_d
                    best_move = m
            if best_move:
                return best_move

        return random.choice(legal_actions)

    def update(self, state_key: str, action: Action, reward: float, next_state_key: str, next_legal_actions: List[Action]):
        a_key = self._action_to_key(action)
        self.q_table.setdefault(state_key, {}).setdefault(a_key, 0.0)

        # max_a' Q(s', a')
        max_next_q = 0.0
        next_dict = self.q_table.get(next_state_key, {})
        for a in next_legal_actions:
            max_next_q = max(max_next_q, next_dict.get(self._action_to_key(a), 0.0))

        q = self.q_table[state_key][a_key]
        self.q_table[state_key][a_key] = q + self.alpha * (reward + self.gamma * max_next_q - q)

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def save(self, filename: str = "my_agent_trained.pkl"):
        with open(filename, "wb") as f:
            pickle.dump(
                {
                    "q_table": self.q_table,
                    "alpha": self.alpha,
                    "gamma": self.gamma,
                    "epsilon": self.epsilon,
                    "training_stats": self.training_stats,
                },
                f,
            )

    def load(self, filename: str = "my_agent_trained.pkl"):
        with open(filename, "rb") as f:
            data = pickle.load(f)
        self.q_table = data.get("q_table", {})
        self.alpha = data.get("alpha", self.alpha)
        self.gamma = data.get("gamma", self.gamma)
        self.epsilon = data.get("epsilon", self.epsilon)
        self.training_stats = data.get("training_stats", self.training_stats)


class MyAgent(QLearningAgent):
    def __init__(self, name: str = "MyAgent", use_trained: bool = False, **kwargs):
        super().__init__(name=name, **kwargs)
        self.use_trained = use_trained

        if use_trained:
            try:
                self.load("my_agent_trained.pkl")
                print(f"{name}: chargé ({len(self.q_table)} états)")
            except Exception:
                print(f"{name}: modèle entraîné introuvable, heuristique utilisée")

    def get_stats(self) -> Dict:
        return {
            "q_table_size": len(self.q_table),
            "epsilon": self.epsilon,
            **self.training_stats,
        }
