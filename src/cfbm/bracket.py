"""Bracket engine (TDD §8): tree parsing, node probabilities, exact recursion, Monte Carlo check.

Bracket YAML (TDD §8.1). A node is a mapping {name: children} or {name: children, home: x};
children are a 2-list or a 2-key mapping; leaves are `seed_N` tokens (or team ids):

    tree:
      F:
        SF1:
          QF1: [seed_1, {R1: [seed_8, seed_9], home: seed_8}]
          ...

Round labels come from node names (R1*, QF*, SF*, F*) or an explicit `round:` key. Names used
more than once (every first-round node is called `R1`) are qualified by their parent:
`QF1/R1`. The tree comes from config and is never hard-coded.

Exact recursion (TDD §8.3), for node v with children L, R and t in L:
    W_v(t) = W_L(t) * sum_{u in R} W_R(u) * P_v(t, u)
In vector form, W_v = W_L * (P_v @ W_R) + W_R * (P_v @ W_L).
"""
from __future__ import annotations

import datetime as dt
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

ROUND_RE = re.compile(r"^(R1|QF|SF|F)")
META_KEYS = {"home", "round"}
ADV_COLUMNS = ["P_QF", "P_SF", "P_F", "P_title"]
ROUND_TO_ADV = {"QF": "P_QF", "SF": "P_SF", "F": "P_F"}


class BracketError(ValueError):
    pass


@dataclass(eq=False)
class Node:
    name: str
    round: str | None = None
    team: str | None = None
    children: tuple["Node", ...] = ()
    home: str | None = None
    parent: "Node | None" = field(default=None, repr=False)

    @property
    def is_leaf(self) -> bool:
        return self.team is not None

    def teams(self) -> list[str]:
        if self.is_leaf:
            return [self.team]
        return self.children[0].teams() + self.children[1].teams()

    def postorder(self):
        for c in self.children:
            yield from c.postorder()
        yield self


@dataclass
class Bracket:
    season: int
    seeds: dict[str, int]          # team_id -> seed
    root: Node
    first_game_date: dt.date | None
    teams: list[str]               # ordered by seed; defines matrix indices

    @property
    def index(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self.teams)}

    def internal_nodes(self) -> list[Node]:
        return [n for n in self.root.postorder() if not n.is_leaf]

    def leaf(self, team: str) -> Node:
        for n in self.root.postorder():
            if n.is_leaf and n.team == team:
                return n
        raise KeyError(team)

    def meeting_node(self, a: str, b: str) -> Node:
        anc = set()
        n = self.leaf(a)
        while n is not None:
            anc.add(id(n))
            n = n.parent
        n = self.leaf(b)
        while id(n) not in anc:
            n = n.parent
        return n


def _round_of(name: str, explicit: str | None) -> str:
    if explicit:
        if explicit not in ("R1", "QF", "SF", "F"):
            raise BracketError(f"bad round {explicit!r}")
        return explicit
    m = ROUND_RE.match(name.split("/")[-1])
    if not m:
        raise BracketError(f"cannot infer round from node name {name!r}; add `round:`")
    return m.group(1)


def parse_bracket(doc: dict) -> Bracket:
    if "tree" not in doc or "teams" not in doc:
        raise BracketError("bracket needs `teams` and `tree`")
    seed_to_team = {int(k): str(v) for k, v in doc["teams"].items()}
    known = set(seed_to_team.values())
    if len(known) != len(seed_to_team):
        raise BracketError("a team appears under two seeds")

    def resolve(tok) -> str:
        tok = str(tok)
        m = re.fullmatch(r"seed_(\d+)", tok)
        if m:
            s = int(m.group(1))
            if s not in seed_to_team:
                raise BracketError(f"{tok}: no such seed")
            return seed_to_team[s]
        if tok not in known:
            raise BracketError(f"unknown team token {tok!r}")
        return tok

    # Pre-scan node names so duplicates (R1) can be qualified by their parent.
    names: Counter = Counter()

    def scan(value):
        if isinstance(value, list):
            for v in value:
                scan(v)
        elif isinstance(value, dict):
            for k, v in value.items():
                if k not in META_KEYS:
                    names[k] += 1
                    scan(v)

    scan(doc["tree"])

    def named(name: str, value, meta: dict, parent: Node | None) -> Node:
        full = name if names[name] == 1 or parent is None else f"{parent.name}/{name}"
        node = Node(full, _round_of(full, meta.get("round")), parent=parent)
        if isinstance(value, list):
            if len(value) != 2:
                raise BracketError(f"{full}: needs exactly 2 children, got {len(value)}")
            kids = [item(v, node) for v in value]
        elif isinstance(value, dict):
            sub_meta = {k: v for k, v in value.items() if k in META_KEYS}
            if sub_meta:
                raise BracketError(f"{full}: put `home`/`round` next to the node name, not inside it")
            keys = [k for k in value if k not in META_KEYS]
            if len(keys) != 2:
                raise BracketError(f"{full}: needs exactly 2 named children, got {keys}")
            kids = [named(k, value[k], {}, node) for k in keys]
        else:
            raise BracketError(f"{full}: children must be a list or mapping")
        node.children = tuple(kids)
        if "home" in meta and meta["home"] is not None:
            home = resolve(meta["home"])
            if home not in node.teams():
                raise BracketError(f"{full}: home team {home} does not play in this game")
            if node.round != "R1":
                raise BracketError(f"{full}: home field applies to R1 nodes only (TDD §8.2)")
            node.home = home
        return node

    def item(v, parent: Node) -> Node:
        if isinstance(v, (str, int)) and not isinstance(v, bool):
            return Node(name=f"leaf:{resolve(v)}", team=resolve(v), parent=parent)
        if isinstance(v, dict):
            keys = [k for k in v if k not in META_KEYS]
            if len(keys) != 1:
                raise BracketError(f"inline node must have exactly one name, got {keys}")
            return named(keys[0], v[keys[0]], {k: v[k] for k in v if k in META_KEYS}, parent)
        raise BracketError(f"bad bracket item {v!r}")

    tree = doc["tree"]
    root_keys = [k for k in tree if k not in META_KEYS]
    if len(root_keys) != 1:
        raise BracketError("tree must have exactly one root node")
    root = named(root_keys[0], tree[root_keys[0]], {k: tree[k] for k in tree if k in META_KEYS}, None)

    leaves = root.teams()
    dup = [t for t, c in Counter(leaves).items() if c > 1]
    if dup:
        raise BracketError(f"teams appear twice in the tree: {dup}")
    missing = known - set(leaves)
    if missing:
        raise BracketError(f"teams not placed in the tree: {sorted(missing)}")
    seeds = {t: s for s, t in seed_to_team.items()}
    fgd = doc.get("first_game_date")
    if isinstance(fgd, str):
        fgd = dt.date.fromisoformat(fgd)
    return Bracket(int(doc.get("season", 0)), seeds, root, fgd, sorted(leaves, key=seeds.get))


def load_bracket(path: Path) -> Bracket:
    with Path(path).open() as fh:
        return parse_bracket(yaml.safe_load(fh))


# --------------------------------------------------------------------------------------
# Node probabilities
# --------------------------------------------------------------------------------------
NodeProb = Callable[[Node], np.ndarray]


class BracketPredictor:
    """Turns a fitted model + normalization + current-season team values into node-specific
    matrices P_v[t, u] = P(t beats u at node v). P_v + P_v' = 1 by construction."""

    def __init__(self, model, spec, norm, team_values: pd.DataFrame, bracket: Bracket):
        self.model, self.spec, self.bracket = model, spec, bracket
        cols = spec.feature_cols
        missing = [t for t in bracket.teams if t not in team_values.index]
        if missing:
            raise BracketError(f"no team scores for bracket teams {missing}")
        V = team_values.loc[bracket.teams, cols].to_numpy(float)
        V = V * np.array([norm.scale(bracket.season, c) for c in cols])
        self.n = len(bracket.teams)
        self.dX = V[:, None, :] - V[None, :, :]
        self.index = bracket.index

    def _context(self, node: Node | None):
        n = self.n
        H = np.zeros((n, n))
        if node is not None and node.round == "R1" and node.home is not None:
            i = self.index[node.home]
            H[i, :], H[:, i], H[i, i] = 1.0, -1.0, 0.0
        feats = self.dX
        if self.spec.rest_bye:
            f = np.zeros(n)
            if node is not None:
                for c in node.children:
                    if c.is_leaf:
                        f[self.index[c.team]] = 1.0   # this node is the team's first game
            RB = f[:, None] - f[None, :]
            feats = np.concatenate([feats, RB[..., None]], axis=2)
        return feats.reshape(n * n, -1), H.reshape(-1)

    def mu(self, node: Node | None) -> np.ndarray:
        X, h = self._context(node)
        return self.model.mu(X, h).reshape(self.n, self.n)

    def prob(self, node: Node | None) -> np.ndarray:
        X, h = self._context(node)
        return self.model.predict_proba(X, h).reshape(self.n, self.n)

    def neutral_matrix(self) -> np.ndarray:
        """TDD §8.2 pairwise matrix P[i, j] = P(i beats j | neutral site)."""
        return self.prob(None)


# --------------------------------------------------------------------------------------
# Exact recursion and Monte Carlo
# --------------------------------------------------------------------------------------
def exact_win_probs(bracket: Bracket, node_prob: NodeProb) -> dict[str, np.ndarray]:
    idx, n = bracket.index, len(bracket.teams)
    W: dict[str, np.ndarray] = {}
    for node in bracket.root.postorder():
        if node.is_leaf:
            v = np.zeros(n)
            v[idx[node.team]] = 1.0
        else:
            P = node_prob(node)
            L, R = W[node.children[0].name], W[node.children[1].name]
            v = L * (P @ R) + R * (P @ L)
        W[node.name] = v
    return W


def advancement(bracket: Bracket, W: dict[str, np.ndarray]) -> pd.DataFrame:
    """P(reach QF/SF/F) and P(title). Reaching node v = winning the child of v on t's path,
    so bye teams have P_QF = 1 and R1 teams have P_QF = W_R1(t)."""
    idx = bracket.index
    rows = []
    for t in bracket.teams:
        row = {"team": t, "seed": bracket.seeds[t], **{c: np.nan for c in ADV_COLUMNS}}
        child = bracket.leaf(t)
        node = child.parent
        while node is not None:
            col = ROUND_TO_ADV.get(node.round)
            if col:
                row[col] = float(W[child.name][idx[t]])
            child, node = node, node.parent
        row["P_title"] = float(W[bracket.root.name][idx[t]])
        rows.append(row)
    return pd.DataFrame(rows)


def simulate(bracket: Bracket, node_prob: NodeProb, N: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Monte Carlo cross-check (TDD §8.5). Returns per-node win frequencies."""
    idx, n = bracket.index, len(bracket.teams)
    winners: dict[str, np.ndarray] = {}
    freq: dict[str, np.ndarray] = {}
    for node in bracket.root.postorder():
        if node.is_leaf:
            winners[node.name] = np.full(N, idx[node.team])
        else:
            a, b = winners[node.children[0].name], winners[node.children[1].name]
            p = node_prob(node)[a, b]
            winners[node.name] = np.where(rng.random(N) < p, a, b)
        freq[node.name] = np.bincount(winners[node.name], minlength=n) / N
    return freq


def mc_check(bracket: Bracket, node_prob: NodeProb, N: int, seed) -> dict:
    """Title probabilities from the recursion vs simulation, within 3 standard errors (TDD §8.5).
    Note: requiring ALL n teams within 3 SE has a family-wise false-alarm rate of about
    n * 0.27% (~3% for 12 teams), so an isolated miss is not by itself evidence of a bug."""
    W = exact_win_probs(bracket, node_prob)
    freq = simulate(bracket, node_prob, N, np.random.default_rng(seed))
    exact, mc = W[bracket.root.name], freq[bracket.root.name]
    se = np.sqrt(np.maximum(exact * (1 - exact), 1e-300) / N)
    z = np.abs(exact - mc) / np.maximum(se, 1.0 / N)
    return {"N": N, "max_abs_z": float(z.max()), "passed": bool(np.all(z <= 3.0)),
            "teams": [{"team": t, "exact": float(exact[i]), "mc": float(mc[i]), "z": float(z[i])}
                      for i, t in enumerate(bracket.teams)]}


def pair_table(bracket: Bracket) -> list[tuple[str, str, Node]]:
    """Every pair that can meet, oriented better seed first, with the node where they would."""
    out = []
    for a, b in combinations(bracket.teams, 2):
        out.append((a, b, bracket.meeting_node(a, b)))
    return out


def pair_probs(bracket: Bracket, predictor: BracketPredictor, pairs=None) -> tuple[np.ndarray, np.ndarray]:
    pairs = pairs or pair_table(bracket)
    idx = bracket.index
    cache_p, cache_mu = {}, {}
    p, mu = np.empty(len(pairs)), np.empty(len(pairs))
    for k, (a, b, node) in enumerate(pairs):
        if node.name not in cache_p:
            cache_p[node.name], cache_mu[node.name] = predictor.prob(node), predictor.mu(node)
        p[k] = cache_p[node.name][idx[a], idx[b]]
        mu[k] = cache_mu[node.name][idx[a], idx[b]]
    return p, mu
