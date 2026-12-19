"""Positions are row-major cell numbers. Paths may end early and then stay put."""
from collections import deque
from itertools import product, permutations


def at(path, t):
    return path[min(t, len(path)-1)]


def dominates(a, b):
    return all(x <= y for x, y in zip(a, b))


def insert(front, score, paths):
    if any(dominates(old, score) for old in front):
        return
    for old in list(front):
        if dominates(score, old):
            del front[old]
    front[score] = paths


class Grid:
    def __init__(self, rows, starts, goals, T):
        self.rows, self.T = rows, T
        self.s, self.g = tuple(starts), tuple(goals)
        self.ids = range(len(starts))
        w = len(rows[0])
        assert all(len(row) == w for row in rows) and T >= 0
        cells = {i for i, c in enumerate(''.join(rows)) if c == '.'}
        for points in (starts, goals):
            assert len(set(points)) == len(points) == len(starts) > 0 and set(points) <= cells
        self.moves = {u: tuple(v for v in (u-w, u-1, u+1, u+w, u)
                               if v in cells and abs(v%w-u%w)+abs(v//w-u//w) <= 1)
                      for u in cells}
        self.dist, self.base = [], []
        for s, g in zip(starts, goals):
            d = {g: 0}
            q = deque([g])
            while q:
                u = q.popleft()
                for v in self.moves[u]:
                    if v not in d:
                        d[v] = d[u]+1
                        q.append(v)
            self.dist.append(d)
            p = [s]
            while p[-1] in d and p[-1] != g:
                p.append(next(v for v in self.moves[p[-1]] if d[v] < d[p[-1]]))
            self.base.append(tuple(p))

    def check(self, paths):
        """Independent trajectory check and objective reconstruction."""
        assert len(paths) == len(self.s)
        arrivals = []
        w = len(self.rows[0])
        for i, p in enumerate(paths):
            assert p[0] == self.s[i] and p[-1] == self.g[i] and len(p) <= self.T+1
            arrivals.append(p.index(self.g[i]))
            for u, v in zip(p, p[1:]):
                assert v in self.moves and abs(u%w-v%w)+abs(u//w-v//w) <= 1
                assert u != self.g[i] or u == v
        changed = 0
        for i, p in enumerate(paths):
            changed += tuple(p[:arrivals[i]+1]) != self.base[i]
            for other in paths[:i]:
                for t in range(self.T+1):
                    assert at(p,t) != at(other,t)
                    if t:
                        assert (at(p,t-1), at(p,t)) != (at(other,t), at(other,t-1))
        return max(arrivals), sum(arrivals), changed

    def plan_one(self, i, fixed):
        # Time-expanded BFS. A goal must remain available until T.
        q = deque([(self.s[i],)])
        seen = set()
        while q:
            p = q.popleft()
            u, t = p[-1], len(p)-1
            if (u,t) in seen:
                continue
            seen.add((u,t))
            if u == self.g[i]:
                if all(at(r,h) != u for r in fixed for h in range(t,self.T+1)):
                    return p
                continue
            if t == self.T:
                continue
            for v in self.moves[u]:
                if all(at(r,t+1) != v and (at(r,t),at(r,t+1)) != (v,u) for r in fixed):
                    q.append(p+(v,))
        return None

    def priority(self, multi=False):
        front = {}
        orders = permutations(self.ids) if multi else [self.ids]
        for order in orders:
            fixed = {}
            for i in order:
                path = self.plan_one(i, tuple(fixed.values()))
                if not path:
                    break
                fixed[i] = path
            else:
                paths = tuple(fixed[i] for i in self.ids)
                lengths = [len(p)-1 for p in paths]
                score = (max(lengths), sum(lengths),
                         sum(p != b for p,b in zip(paths,self.base)))
                insert(front, score if multi else score[:1], paths)
        return front

    def joint(self, multi=False, width=None):
        # At time t, (positions, changed-agent mask) -> minimum accumulated SOC.
        layer = {(self.s, 0): (0, (self.s,))}
        front = {}
        for t in range(self.T+1):
            nxt = {}
            for (pos, mask), (cost, history) in layer.items():
                if pos == self.g:
                    score = (t, cost, mask.bit_count()) if multi else (t,)
                    insert(front, score, tuple(zip(*history)))
            if (front and not multi) or t == self.T:
                break
            for (pos, mask), (cost, history) in layer.items():
                if pos == self.g:
                    continue
                ds = [d.get(u, self.T+1) for d,u in zip(self.dist,pos)]
                bound = (t+max(ds), cost+sum(ds), mask.bit_count())
                if bound[0] > self.T or any(dominates(a, bound) for a in front):
                    continue
                new_cost = cost + sum(u != g for u,g in zip(pos,self.g))
                choices = [(u,) if u == self.g[i] else
                           tuple(v for v in self.moves[u] if self.dist[i][v]+t+1 <= self.T)
                           for i,u in enumerate(pos)]
                for dest in product(*choices):
                    if len(set(dest)) < len(pos):
                        continue
                    if any(dest[i] == pos[j] and dest[j] == pos[i]
                           for i in self.ids for j in range(i)):
                        continue
                    bits = mask
                    if multi:
                        for i,v in enumerate(dest):
                            if v != at(self.base[i], t+1):
                                bits |= 1 << i
                    key = dest, bits
                    if key not in nxt or new_cost < nxt[key][0]:
                        nxt[key] = new_cost, history+(dest,)
            if not nxt:
                break
            if width and len(nxt) > width:
                def rank(key):
                    pos, bits = key
                    ds = [d[u] for d,u in zip(self.dist,pos)]
                    return max(ds), nxt[key][0]+sum(ds), bits.bit_count(), key
                nxt = {k:nxt[k] for k in sorted(nxt, key=rank)[:width]}
            layer = nxt
        return front
