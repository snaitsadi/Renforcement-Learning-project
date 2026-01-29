"""
corridor_starter.py
Point d'entrée principal du projet Corridor RL.
"""

import random
from typing import Dict, Tuple, List
from corridor import Corridor, Action


class BaseAgent:
    def __init__(self, name: str = "BaseAgent", seed: int | None = None):
        self.name = name
        if seed is not None:
            random.seed(seed)

    def select_action(self, env: Corridor, obs: Dict) -> Action:
        raise NotImplementedError


class RandomAgent(BaseAgent):
    def select_action(self, env: Corridor, obs: Dict) -> Action:
        actions = env.legal_actions()
        if not actions:
            raise RuntimeError("Aucune action légale disponible.")
        return random.choice(actions)


class GreedyPathAgent(BaseAgent):
    def __init__(self, name: str = "GreedyPathAgent", wall_prob: float = 0.0, seed: int | None = None):
        super().__init__(name=name, seed=seed)
        self.wall_prob = wall_prob

    def select_action(self, env: Corridor, obs: Dict) -> Action:
        actions = env.legal_actions()
        move_actions = [(a, dst) for (a, dst) in actions if a == "M"]
        if not move_actions:
            return random.choice(actions)

        me = 1 if obs["to_play"] == 1 else 2
        target_row = env.N - 1 if me == 1 else 0

        def score_move(dst: Tuple[int, int]) -> int:
            r, _ = dst
            return abs(target_row - r)

        best = min(move_actions, key=lambda x: score_move(x[1]))

        if self.wall_prob > 0 and random.random() < self.wall_prob:
            wall_actions = [(a, w) for (a, w) in actions if a == "W"]
            if wall_actions:
                return random.choice([("W", w) for (_, w) in wall_actions])

        return ("M", best[1])


def play_game(env: Corridor, agent1: BaseAgent, agent2: BaseAgent, render: bool = False, max_moves: int = 500) -> dict:
    obs = env.reset()
    if render:
        env.render()

    agents = {1: agent1, 2: agent2}
    history: List[dict] = []

    for _ in range(max_moves):
        player = obs["to_play"]
        agent = agents[player]
        action = agent.select_action(env, obs)
        obs, reward, done, info = env.step(action)

        history.append({"player": player, "action": action, "reward": reward, "done": done, "info": info})

        if render:
            env.render()

        if done:
            return {"winner": info.get("winner"), "move_count": env.move_count, "history": history}

    return {"winner": None, "move_count": env.move_count, "history": history}


def evaluate_agents(agent1: BaseAgent, agent2: BaseAgent, n_games: int = 50, env_size: int = 5) -> Dict:
    env = Corridor(N=env_size, walls_per_player=env_size)
    results = {"agent1_wins": 0, "agent2_wins": 0, "draws": 0, "lengths": []}

    for g in range(n_games):
        if g % 2 == 0:
            a1, a2 = agent1, agent2
        else:
            a1, a2 = agent2, agent1

        out = play_game(env, a1, a2, render=False, max_moves=200)
        results["lengths"].append(out["move_count"])
        winner = out["winner"]

        if g % 2 == 0:
            if winner == 1:
                results["agent1_wins"] += 1
            elif winner == 2:
                results["agent2_wins"] += 1
            else:
                results["draws"] += 1
        else:
            if winner == 1:
                results["agent2_wins"] += 1
            elif winner == 2:
                results["agent1_wins"] += 1
            else:
                results["draws"] += 1

    total = n_games
    results["agent1_win_rate"] = results["agent1_wins"] / total * 100
    results["agent2_win_rate"] = results["agent2_wins"] / total * 100
    results["draw_rate"] = results["draws"] / total * 100
    results["avg_length"] = sum(results["lengths"]) / len(results["lengths"])
    return results


def benchmark_all_agents(n_games: int = 30):
    print("\n" + "=" * 60)
    print("BENCHMARK DES AGENTS")
    print("=" * 60)

    from my_agent import MyAgent

    agents = {
        "Random": RandomAgent("Random"),
        "Greedy": GreedyPathAgent("Greedy", wall_prob=0.1),
        "MyAgent (heuristique)": MyAgent("MyAgent_Heuristic", use_trained=False),
    }

    try:
        agents["MyAgent (entraîné)"] = MyAgent("MyAgent_Trained", use_trained=True)
    except Exception:
        print("Agent entraîné non disponible (my_agent_trained.pkl absent).")

    names = list(agents.keys())
    for i, n1 in enumerate(names):
        for n2 in names[i + 1 :]:
            print(f"\n{n1} vs {n2}:")
            res = evaluate_agents(agents[n1], agents[n2], n_games=n_games)
            print(f"  Victoires {n1}: {res['agent1_wins']} ({res['agent1_win_rate']:.1f}%)")
            print(f"  Victoires {n2}: {res['agent2_wins']} ({res['agent2_win_rate']:.1f}%)")
            print(f"  Nuls: {res['draws']} ({res['draw_rate']:.1f}%)")
            print(f"  Longueur moyenne: {res['avg_length']:.1f} coups")


def main_menu():
    while True:
        print("\n" + "=" * 60)
        print("PROJET CORRIDOR - RL")
        print("=" * 60)
        print("1. Jouer une partie (rendu ASCII)")
        print("2. Évaluer Random vs Greedy")
        print("3. Lancer l'entraînement RL")
        print("4. Tester MyAgent entraîné")
        print("5. Benchmark complet")
        print("6. Quitter")
        print("=" * 60)

        choice = input("\nChoix (1-6): ").strip()

        if choice == "1":
            size = int(input("Taille du plateau (5,7,9): ") or "5")
            walls = int(input(f"Murs par joueur (recommandé: {size}): ") or str(size))

            print("\nAgents:")
            print("1. Random vs Random")
            print("2. Random vs Greedy")
            print("3. Random vs MyAgent entraîné")

            agent_choice = input("Choix (1-3): ").strip()

            env = Corridor(N=size, walls_per_player=walls)
            if agent_choice == "1":
                a1, a2 = RandomAgent("Random1"), RandomAgent("Random2")
            elif agent_choice == "2":
                a1, a2 = RandomAgent("Random"), GreedyPathAgent("Greedy", wall_prob=0.1)
            else:
                from my_agent import MyAgent
                a1, a2 = RandomAgent("Random"), MyAgent("MyAgent", use_trained=True)

            out = play_game(env, a1, a2, render=True, max_moves=200)
            if out["winner"] is None:
                print(f"\nMatch nul après {out['move_count']} coups.")
            else:
                w = out["winner"]
                print(f"\nVainqueur: joueur {w} ({a1.name if w == 1 else a2.name})")

        elif choice == "2":
            env = Corridor(N=5, walls_per_player=5)
            a1 = RandomAgent("Random", seed=123)
            a2 = GreedyPathAgent("Greedy", wall_prob=0.0, seed=321)
            res = evaluate_agents(a1, a2, n_games=50, env_size=5)
            print(f"\nRandom: {res['agent1_win_rate']:.1f}% | Greedy: {res['agent2_win_rate']:.1f}% | Nuls: {res['draw_rate']:.1f}%")

        elif choice == "3":
            print("\nEntraînement RL...")
            from train import run_complete_training
            run_complete_training()

        elif choice == "4":
            from my_agent import MyAgent
            trained = MyAgent("MyAgent_Trained", use_trained=True)
            rnd = RandomAgent("Random_Test")
            greedy = GreedyPathAgent("Greedy_Test", wall_prob=0.1)

            print("\nTest vs Random:")
            res = evaluate_agents(trained, rnd, n_games=30, env_size=5)
            print(f"  Winrate: {res['agent1_win_rate']:.1f}% | longueur: {res['avg_length']:.1f}")

            print("\nTest vs Greedy:")
            res = evaluate_agents(trained, greedy, n_games=30, env_size=5)
            print(f"  Winrate: {res['agent1_win_rate']:.1f}% | longueur: {res['avg_length']:.1f}")

            print("\nStats agent:")
            print(trained.get_stats())

        elif choice == "5":
            benchmark_all_agents(n_games=30)

        elif choice == "6":
            print("\nFin Au revoir!")
            break
        else:
            print("\nChoix invalide.")


if __name__ == "__main__":
    main_menu()
