"""UCT MCTS tree search with transposition-table state deduplication."""
import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class MctsNode:
    node_id: str
    action: str
    state_hash: str
    parent_id: Optional[str] = None
    children: List[str] = field(default_factory=list)
    visits: int = 0
    total_value: float = 0.0
    pruned: bool = False

    @property
    def mean_value(self) -> float:
        return self.total_value / self.visits if self.visits > 0 else 0.0


class MctsReasoningCoordinator:
    """Manages UCT selection, duplicate state pruning, and backpropagation."""

    def __init__(self, exploration_c: float = 1.414):
        self.exploration_c = exploration_c
        self.nodes: Dict[str, MctsNode] = {}
        self._transposition: Dict[str, float] = {}
        self._counter = 0
        self.duplicate_prunes = 0
        self.root_id = self._make_node("ROOT", "root", None)

    def _make_node(self, action: str, state_key: str, parent_id: Optional[str]) -> str:
        self._counter += 1
        nid = f"n_{self._counter}"
        sh = hashlib.sha256(state_key.encode("utf-8")).hexdigest()[:16]
        self.nodes[nid] = MctsNode(node_id=nid, action=action, state_hash=sh, parent_id=parent_id)
        return nid

    def expand(self, parent_id: str, action: str, state_key: str) -> str:
        parent = self.nodes[parent_id]
        nid = self._make_node(action, state_key, parent_id)
        node = self.nodes[nid]
        if node.state_hash in self._transposition:
            node.pruned = True
            self.duplicate_prunes += 1
            cached_val = self._transposition[node.state_hash]
            self.backpropagate(nid, cached_val)
        parent.children.append(nid)
        return nid

    def uct_score(self, node_id: str) -> float:
        node = self.nodes[node_id]
        if node.pruned:
            return -1e9
        if node.visits == 0:
            return float("inf")
        parent = self.nodes[node.parent_id] if node.parent_id else node
        parent_visits = max(1, parent.visits)
        return node.mean_value + self.exploration_c * math.sqrt(math.log(parent_visits) / node.visits)

    def select_uct(self, start_id: Optional[str] = None) -> str:
        cur = start_id or self.root_id
        while self.nodes[cur].children:
            active_children = [cid for cid in self.nodes[cur].children if not self.nodes[cid].pruned]
            if not active_children:
                break
            unvisited = [cid for cid in active_children if self.nodes[cid].visits == 0]
            if unvisited:
                return unvisited[0]
            cur = max(active_children, key=self.uct_score)
        return cur

    def backpropagate(self, node_id: str, reward: float) -> None:
        sh = self.nodes[node_id].state_hash
        if sh not in self._transposition:
            self._transposition[sh] = reward
        cur: Optional[str] = node_id
        while cur is not None:
            n = self.nodes[cur]
            n.visits += 1
            n.total_value += reward
            cur = n.parent_id

    def best_child(self, parent_id: Optional[str] = None) -> Optional[MctsNode]:
        pid = parent_id or self.root_id
        kids = [self.nodes[cid] for cid in self.nodes[pid].children if not self.nodes[cid].pruned]
        if not kids:
            return None
        return max(kids, key=lambda n: (n.mean_value, n.visits))
