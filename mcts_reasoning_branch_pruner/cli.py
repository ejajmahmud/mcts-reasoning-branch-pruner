"""CLI for MCTS Reasoning Branch Pruner."""
import argparse
import json
from .core import MctsReasoningCoordinator


def main():
    parser = argparse.ArgumentParser(description="Simulate UCT MCTS reasoning branch pruning")
    parser.add_argument("--c", type=float, default=1.414)
    args = parser.parse_args()

    mcts = MctsReasoningCoordinator(exploration_c=args.c)
    a = mcts.expand(mcts.root_id, "branch_a", "state_a")
    b = mcts.expand(mcts.root_id, "branch_b", "state_b")
    mcts.backpropagate(a, 0.9)
    mcts.backpropagate(b, 0.2)
    dup = mcts.expand(a, "loop_back", "state_b")
    best = mcts.best_child()
    print(json.dumps({"best_action": best.action if best else None, "pruned": mcts.duplicate_prunes, "dup_pruned": mcts.nodes[dup].pruned}, indent=2))


if __name__ == "__main__":
    main()
