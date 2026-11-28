import unittest
from mcts_reasoning_branch_pruner import MctsReasoningCoordinator


class TestMctsReasoningBranchPruner(unittest.TestCase):
    def test_uct_selection_backprop_and_transposition_prune(self):
        mcts = MctsReasoningCoordinator(exploration_c=1.0)
        n1 = mcts.expand(mcts.root_id, "plan_sql", "sql_ast_1")
        n2 = mcts.expand(mcts.root_id, "plan_regex", "regex_1")
        mcts.backpropagate(n1, 0.92)
        mcts.backpropagate(n2, 0.15)
        self.assertEqual(mcts.select_uct(), n1)
        self.assertEqual(mcts.best_child().node_id, n1)

        # Expanding duplicate state_key prunes automatically
        dup = mcts.expand(n1, "repeat_regex", "regex_1")
        self.assertTrue(mcts.nodes[dup].pruned)
        self.assertEqual(mcts.duplicate_prunes, 1)


if __name__ == "__main__":
    unittest.main()
