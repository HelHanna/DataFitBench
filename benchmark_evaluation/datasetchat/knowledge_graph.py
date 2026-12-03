"""Knowledge graph of DatasetChat: dataset and paper nodes and their relations."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Set


class NodeType(Enum):
    DATASET = "dataset"
    PAPER = "paper"


class RelationType(Enum):
    HAS_PAPER = "has_paper"      # dataset -> paper (via arxiv:<id> tag)
    HAS_DATASET = "has_dataset"  # paper -> other dataset with the same arxiv tag
    SHARES_TAG = "shares_tag"    # seed dataset -> dataset found via a shared tag


@dataclass
class KnowledgeNode:
    id: str
    type: NodeType
    metadata: Dict = field(default_factory=dict)
    tags: Set[str] = field(default_factory=set)
    usages: Set[str] = field(default_factory=set)  # usages this node is a candidate for

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        return isinstance(other, KnowledgeNode) and self.id == other.id


@dataclass
class KnowledgeEdge:
    source: str
    target: str
    relation: RelationType
    metadata: Dict = field(default_factory=dict)


class KnowledgeGraph:
    def __init__(self):
        self.nodes: Dict[str, KnowledgeNode] = {}
        self.edges: List[KnowledgeEdge] = []

    def add_node(self, node: KnowledgeNode) -> KnowledgeNode:
        """Adds the node if new; otherwise merges usages/tags into the existing node."""
        existing = self.nodes.get(node.id)
        if existing is None:
            self.nodes[node.id] = node
            return node
        existing.usages |= node.usages
        existing.tags |= node.tags
        return existing

    def add_edge(self, source: KnowledgeNode, target: KnowledgeNode,
                 relation: RelationType, metadata: Dict = None):
        self.edges.append(KnowledgeEdge(source.id, target.id, relation, metadata or {}))

    def by_type(self, node_type: NodeType) -> List[KnowledgeNode]:
        return [n for n in self.nodes.values() if n.type == node_type]

    def stats(self) -> Dict:
        return {
            "datasets": len(self.by_type(NodeType.DATASET)),
            "papers": len(self.by_type(NodeType.PAPER)),
            "edges": len(self.edges),
        }
