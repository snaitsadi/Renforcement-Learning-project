"""
train.py
Entraînement et évaluation pour l'agent Q-Learning sur Corridor (jeu à tours).
Correction principale: MDP centré sur l'agent (agent joue puis adversaire joue).
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import Dict, List, Tuple

from corridor import Corridor, Action
from my_agent import MyAgent, QLearningAgent
from corridor_starter import RandomAgent, GreedyPathAgent, play_game


def _manhattan_to_goal(obs: Dict, player: int) -> int:
    """Distance simple à la ligne but (sans tenir compte des murs)."""
    N = obs["N"]
    pos = obs["p1"] if player == 1 else obs["p2"]
    target_row = N - 1 if player == 1 else 0
    return abs(pos[0] - target_row)


def train_agent(
    agent: QLearningAgent,
    opponent,
    env_size: int = 5,
    walls_per_player: int = 5,
    episodes: int = 2000,
    eval_interval: int = 100,
    max_moves: int = 200,
) -> Dict:
    """
    Entraînement "agent-centric" :
      - l'agent joue une action
      - puis l'adversaire joue une action (si la partie continue)
      - mise à jour Q-learning sur (s, a, r, s') où s' est le prochain état où l'agent rejoue.

    Cela évite le bug classique "next actions = actions de l'adversaire".
    """

    print("=== DÉBUT DE L'ENTRAÎNEMENT ===")
    print(f"Plateau: {env_size}x{env_size} | Murs/joueur: {walls_per_player}")
    print(f"Épisodes: {episodes} | max_moves: {max_moves}")
    print(f"Hyperparamètres: alpha={agent.alpha}, gamma={agent.gamma}, epsilon={agent.epsilon}")

    stats = {
        "episodes": [],
        "win_rates": [],
        "avg_rewards": [],
        "epsilon_values": [],
        "q_table_sizes": [],
        "avg_lengths": [],
    }

    for ep in tqdm(range(episodes), desc="Entraînement"):
        env = Corridor(N=env_size, walls_per_player=walls_per_player)
        obs = env.reset()
        done = False
        moves = 0
        ep_reward = 0.0

        # Alternance: qui contrôle P1/P2 ?
        if ep % 2 == 0:
            agents = {1: agent, 2: opponent}
            agent_player = 1
        else:
            agents = {1: opponent, 2: agent}
            agent_player = 2

        while not done and moves < max_moves:
            # Si ce n'est pas le tour de l'agent, on laisse l'adversaire jouer jusqu'au tour agent
            while not done and obs["to_play"] != agent_player and moves < max_moves:
                opp_action = agents[obs["to_play"]].select_action(env, obs)
                obs, _, done, info = env.step(opp_action)
                moves += 1

            if done or moves >= max_moves:
                break

            # ----- Tour de l'agent -----
            state_key = agent._state_to_key(obs)
            legal_actions = env.legal_actions()
            action = agent.select_action(env, obs)

            # Mesure distance avant action (pour shaping)
            old_d = _manhattan_to_goal(obs, agent_player)

            next_obs, _, done, info = env.step(action)
            moves += 1

            # Reward shaping
            if done:
                if info.get("winner") == agent_player:
                    reward = 1.0
                    agent.training_stats["wins"] += 1
                else:
                    reward = -1.0
                    agent.training_stats["losses"] += 1
                ep_reward += reward

                # Update terminal
                next_state_key = agent._state_to_key(next_obs)
                agent.update(state_key, action, reward, next_state_key, next_legal_actions=[])
                obs = next_obs
                break

            # Si pas terminal: laisser l'adversaire jouer une fois (ou jusqu'au prochain tour agent)
            obs_after_agent = next_obs
            while not done and obs_after_agent["to_play"] != agent_player and moves < max_moves:
                opp_action = agents[obs_after_agent["to_play"]].select_action(env, obs_after_agent)
                obs_after_agent, _, done, info = env.step(opp_action)
                moves += 1

            # Reward intermédiaire basé sur progression (sur l'action agent)
            new_d = _manhattan_to_goal(obs_after_agent, agent_player)
            reward = 0.1 * (old_d - new_d)
            ep_reward += reward

            next_state_key = agent._state_to_key(obs_after_agent)
            next_legal_actions = env.legal_actions() if (not done and obs_after_agent["to_play"] == agent_player) else []

            agent.update(state_key, action, reward, next_state_key, next_legal_actions)
            obs = obs_after_agent

        agent.training_stats["episodes"] += 1
        agent.training_stats["total_reward"] += ep_reward
        agent.training_stats["game_lengths"].append(moves)
        if not done:
            agent.training_stats["draws"] += 1

        agent.decay_epsilon()

        if (ep + 1) % eval_interval == 0:
            eval_res = evaluate_agent(agent, opponent, env_size, walls_per_player, n_games=30)
            stats["episodes"].append(ep + 1)
            stats["win_rates"].append(eval_res["agent_win_rate"])
            stats["avg_rewards"].append(ep_reward / max(1, moves))
            stats["epsilon_values"].append(agent.epsilon)
            stats["q_table_sizes"].append(len(agent.q_table))
            last_k = agent.training_stats["game_lengths"][-50:]
            stats["avg_lengths"].append(float(np.mean(last_k)) if last_k else 0.0)

            print(f"\nÉpisode {ep+1}: win={eval_res['agent_win_rate']:.1f}% | eps={agent.epsilon:.3f} | Q={len(agent.q_table)} | len={stats['avg_lengths'][-1]:.1f}")

    agent.save("my_agent_trained.pkl")
    print("\n=== ENTRAÎNEMENT TERMINÉ ===")
    print("Agent sauvegardé: my_agent_trained.pkl")
    return stats


def evaluate_agent(agent, opponent, env_size: int = 5, walls_per_player: int = 5, n_games: int = 50) -> Dict:
    """
    Évalue l'agent (peu importe s'il est P1 ou P2).
    Retourne le taux de victoire de l'agent.
    """
    env = Corridor(N=env_size, walls_per_player=walls_per_player)
    agent_wins = 0
    opp_wins = 0
    draws = 0
    lengths: List[int] = []

    for g in range(n_games):
        # Alterner qui commence
        if g % 2 == 0:
            a1, a2 = agent, opponent
            agent_is_p1 = True
        else:
            a1, a2 = opponent, agent
            agent_is_p1 = False

        out = play_game(env, a1, a2, render=False, max_moves=200)
        lengths.append(out["move_count"])
        w = out["winner"]

        if w is None:
            draws += 1
        elif (w == 1 and agent_is_p1) or (w == 2 and not agent_is_p1):
            agent_wins += 1
        else:
            opp_wins += 1

    total = n_games
    return {
        "agent_wins": agent_wins,
        "opponent_wins": opp_wins,
        "draws": draws,
        "agent_win_rate": agent_wins / total * 100,
        "avg_length": float(np.mean(lengths)) if lengths else 0.0,
    }


def plot_training_results(stats: Dict, filename: str = "training_results.png"):
    """Graphes simples pour le rapport."""
    if not stats["episodes"]:
        print("Aucune stat à tracer.")
        return

    plt.figure(figsize=(8, 5))
    plt.plot(stats["episodes"], stats["win_rates"])
    plt.xlabel("Épisodes")
    plt.ylabel("Taux de victoire agent (%)")
    plt.title("Progression du taux de victoire")
    plt.grid(True, alpha=0.3)
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(stats["episodes"], stats["q_table_sizes"])
    plt.xlabel("Épisodes")
    plt.ylabel("Taille Q-table (nb états)")
    plt.title("Croissance de la Q-table")
    plt.grid(True, alpha=0.3)
    plt.savefig("qtable_" + filename, dpi=150, bbox_inches="tight")
    plt.show()


def run_complete_training():
    print("=" * 60)
    print("ENTRAÎNEMENT COMPLET - CORRIDOR RL")
    print("=" * 60)

    for size, walls, eps in [(5, 5, 2000), (7, 7, 1200)]:
        print("\n" + "=" * 50)
        print(f"Phase: plateau {size}x{size}, murs={walls}, episodes={eps}")
        print("=" * 50)

        agent = MyAgent(
            name=f"MyAgent_{size}x{size}",
            alpha=0.1,
            gamma=0.95,
            epsilon=0.4,
            epsilon_decay=0.999,
            min_epsilon=0.05,
        )

        opponent = RandomAgent(name="RandomOpponent")

        stats = train_agent(
            agent=agent,
            opponent=opponent,
            env_size=size,
            walls_per_player=walls,
            episodes=eps,
            eval_interval=100,
            max_moves=200,
        )

        plot_training_results(stats, filename=f"training_results_{size}x{size}.png")

        print(f"\nÉvaluation finale {size}x{size}:")
        for opp_name, opp_agent in [
            ("Random", RandomAgent("Random")),
            ("Greedy", GreedyPathAgent("Greedy", wall_prob=0.1)),
        ]:
            res = evaluate_agent(agent, opp_agent, env_size=size, walls_per_player=walls, n_games=50)
            print(f"  vs {opp_name}: {res['agent_win_rate']:.1f}% | longueur moyenne: {res['avg_length']:.1f}")

    print("\n" + "=" * 60)
    print("TERMINÉ")
    print("=" * 60)


if __name__ == "__main__":
    run_complete_training()
