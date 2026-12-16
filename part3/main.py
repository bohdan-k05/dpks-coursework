import argparse
import math
import os
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ параметри
N_PERIPH = 16          # кількість периферійних (обчислювальних) процесорів
ROWS_PER_NODE = 50     # рядків матриці на процесор -> розмір системи 800
RHO = 0.75             # спектральний радіус матриці ітерацій Якобі (швидкість збіжності)
EPS = 1e-8             # критерій зупинки
MAX_IT = 1000

T_OP = 0.001           # мкс на одну арифметичну операцію (1 нс)
T_S = 20.0             # мкс, стартова затримка передачі однією лінією
T_W = 0.008            # мкс на передачу одного числа double
TAU = 100.0            # мкс, тайм-аут виявлення відмови (heartbeat)

C = 0                  # номер центрального вузла

# кольори серій (фіксовані за топологією)
COLORS = {"proposed": "#257de0", "wheel": "#f47230", "star": "#00b894"}
NAMES = {"proposed": "Зірка з кільцем лідерів", "wheel": "Колесо", "star": "Зірка"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def edge(u, v):
    return (u, v) if u < v else (v, u)


# ------------------------------------------------------------------ топології
class Topology:
    def __init__(self, kind, n):
        self.kind, self.n = kind, n
        self.periph = list(range(1, n + 1))
        self.edges = {edge(C, p) for p in self.periph}
        self.group_of, self.leaders, self.members, self.g = {}, [], [], 0
        if kind == "proposed":
            g = max(2, round(math.sqrt(n)))
            for i, grp in enumerate(np.array_split(np.array(self.periph), g)):
                grp = [int(x) for x in grp]
                self.leaders.append(grp[0])          # лідер — перший вузол групи (j = 0)
                self.members.append(grp)
                for p in grp:
                    self.group_of[p] = i
                    if p != grp[0]:
                        self.edges.add(edge(p, grp[0]))
            for i in range(g):                       # кільце лідерів
                a, b = self.leaders[i], self.leaders[(i + 1) % g]
                if a != b:
                    self.edges.add(edge(a, b))
            self.g = g
        elif kind == "wheel":
            for k in range(n):
                self.edges.add(edge(self.periph[k], self.periph[(k + 1) % n]))
        self.adj = {v: set() for v in [C] + self.periph}
        for u, v in self.edges:
            self.adj[u].add(v)
            self.adj[v].add(u)

    def leader(self, p):
        return self.leaders[self.group_of[p]]

    def is_leader(self, p):
        return self.kind == "proposed" and self.leader(p) == p

    def ring_neighbors(self, i):
        """Сусідні лідери групи i: спочатку L(i-1), потім L(i+1)."""
        return [self.leaders[(i - 1) % self.g], self.leaders[(i + 1) % self.g]]


@dataclass(frozen=True)
class FailMap:
    """Карта відмов: несправні вузли та лінії."""
    nodes: frozenset = frozenset()
    links: frozenset = frozenset()

    def node_ok(self, v):
        return v not in self.nodes

    def add(self, nodes=(), links=()):
        return FailMap(self.nodes | frozenset(nodes),
                       self.links | frozenset(edge(*l) for l in links))


# ------------------------------------------------------------------ обмін
class Exchange:
    """Синхронний обмін по кроках. Усі передачі одного кроку йдуть паралельно."""

    def __init__(self, topo, fm, sizes):
        self.topo, self.fm, self.sizes = topo, fm, sizes
        self.have = {v: set() for v in topo.adj}
        self.step_vol = []          # обсяг найбільшого повідомлення на кожному кроці
        self.center_packets = 0     # скільки пакетів прийняв центр

    def link(self, u, v):
        e = edge(u, v)
        return (e in self.topo.edges and e not in self.fm.links
                and u not in self.fm.nodes and v not in self.fm.nodes)

    def step(self, transfers):
        tr = [(s, d, set(b)) for s, d, b in transfers if b]
        if not tr:
            return False
        for s, d, _ in tr:
            assert self.link(s, d), f"передача по несправній лінії {s}-{d}"
        for _, d, b in tr:
            self.have[d] |= b
        self.step_vol.append(max(sum(self.sizes[x] for x in b) for _, _, b in tr))
        self.center_packets += sum(1 for _, d, _ in tr if d == C)
        return True

    def time(self):
        return sum(T_S + T_W * v for v in self.step_vol)


@dataclass
class Result:
    ok: bool
    mode: str
    steps: int
    time: float
    center_packets: int
    have: dict


def allgather_proposed(topo, fm, sizes, variant="aggregated"):
    """ALL-TO-ALL BROADCAST для топології 'зірка з кільцем лідерів'."""
    ex = Exchange(topo, fm, sizes)
    compute = [p for p in topo.periph if fm.node_ok(p)]
    target = set(compute)
    for p in compute:
        ex.have[p].add(p)

    if fm.node_ok(C):
        # Режим А: збір до центру деревом, розсилка від центру
        mode = "A"
        parent = {}
        for p in compute:                                   # спочатку лідери
            if topo.is_leader(p):
                if ex.link(p, C):
                    parent[p] = C
                else:                                       # обхід через сусіднього лідера
                    for nb in topo.ring_neighbors(topo.group_of[p]):
                        if ex.link(p, nb) and ex.link(nb, C):
                            parent[p] = nb
                            break
        for p in compute:                                   # потім звичайні вузли
            if topo.is_leader(p):
                continue
            L = topo.leader(p)
            order = (L, C) if variant == "aggregated" else (C, L)
            for q in order:
                if ex.link(p, q) and (q == C or q in parent):
                    parent[p] = q
                    break
        children = defaultdict(list)
        for v, pa in parent.items():
            children[pa].append(v)
        sent = set()
        while True:     # вузол передає агрегований блок, коли отримав дані від усіх дочірніх
            tr = [(v, parent[v], ex.have[v]) for v in parent
                  if v not in sent and all(c in sent for c in children[v])]
            if not ex.step(tr):
                break
            sent |= {v for v, _, _ in tr}

        # розсилка повного вектора V: від центру, далі від лідерів тим, хто без лінії до центру
        src = {p: C for p in compute if ex.link(C, p)}
        changed = True
        while changed:
            changed = False
            for p in compute:
                if p in src:
                    continue
                cands = (topo.ring_neighbors(topo.group_of[p]) if topo.is_leader(p)
                         else [topo.leader(p)])
                for q in cands:
                    if q in src and ex.link(q, p):
                        src[p] = q
                        changed = True
                        break
        holders, done = {C}, set()
        while True:
            tr = [(q, p, ex.have[q] - ex.have[p]) for p, q in src.items()
                  if q in holders and p not in done]
            if not ex.step(tr):
                break
            new = {p for _, p, _ in tr}
            done |= new
            holders |= new
    else:
        # Режим Б: група -> лідер, кільце лідерів, лідер -> група
        mode = "B"
        g, L = topo.g, topo.leaders
        ex.step([(p, topo.leader(p), {p}) for p in compute
                 if not topo.is_leader(p) and ex.link(p, topo.leader(p))])
        alive = [i for i in range(g) if fm.node_ok(L[i])]
        new_r = {i: set(ex.have[L[i]]) for i in alive}   # що передати за годинниковою стрілкою
        new_l = {i: set(ex.have[L[i]]) for i in alive}   # що передати проти стрілки
        while True:
            tr = []
            for i in alive:
                r, l = (i + 1) % g, (i - 1) % g
                if r != i and ex.link(L[i], L[r]):
                    tr.append(("r", i, r, new_r[i] - ex.have[L[r]]))
                if l != r and ex.link(L[i], L[l]):
                    tr.append(("l", i, l, new_l[i] - ex.have[L[l]]))
            got_r = defaultdict(set)
            for d, _, j, b in tr:
                if d == "r":
                    got_r[j] |= b
            tr = [(d, i, j, b - got_r[j] if d == "l" else b) for d, i, j, b in tr]
            nr = {i: set() for i in alive}
            nl = {i: set() for i in alive}
            for d, _, j, b in tr:
                (nr if d == "r" else nl)[j] |= b
            if not ex.step([(L[i], L[j], b) for _, i, j, b in tr]):
                break
            new_r, new_l = nr, nl
        ex.step([(L[i], p, ex.have[L[i]] - ex.have[p]) for i in alive
                 for p in topo.members[i] if p != L[i] and ex.link(L[i], p)])

    ok = all(len(ex.have[p]) == len(target) for p in compute)
    return Result(ok, mode, len(ex.step_vol), ex.time(), ex.center_packets, ex.have)


def allgather_flood(topo, fm, sizes):
    """Лавинний all-gather (оптимальний за кроками) для зірки й колеса."""
    ex = Exchange(topo, fm, sizes)
    compute = [p for p in topo.periph if fm.node_ok(p)]
    for p in compute:
        ex.have[p].add(p)
    alive = [v for v in topo.adj if fm.node_ok(v)]
    new = {v: set(ex.have[v]) for v in alive}
    total = len(compute)
    while not all(len(ex.have[p]) == total for p in compute):
        tr = [(v, u, new[v] - ex.have[u]) for v in alive if new[v]
              for u in topo.adj[v] if ex.link(v, u)]
        seen, tr2 = defaultdict(set), []
        for s, d, b in tr:                 # один блок приходить вузлу лише один раз за крок
            b = b - seen[d]
            seen[d] |= b
            tr2.append((s, d, b))
        nxt = defaultdict(set)
        for _, d, b in tr2:
            nxt[d] |= b
        if not ex.step(tr2):
            break
        new = {v: nxt[v] for v in alive}
    ok = all(len(ex.have[p]) == total for p in compute)
    mode = "A" if fm.node_ok(C) else "B"
    return Result(ok, mode, len(ex.step_vol), ex.time(), ex.center_packets, ex.have)


def allgather(topo, fm, sizes, variant="aggregated"):
    if topo.kind == "proposed":
        return allgather_proposed(topo, fm, sizes, variant)
    return allgather_flood(topo, fm, sizes)


def reconfig_time(topo, fm):
    """Тайм-аут виявлення + розсилка нової карти відмов (ONE-TO-ALL) від ініціатора."""
    alive = [v for v in topo.adj if fm.node_ok(v)]
    if not alive:
        return TAU
    if fm.node_ok(C):
        src = C
    elif topo.kind == "proposed":
        src = next((l for l in topo.leaders if fm.node_ok(l)), alive[0])
    else:
        src = alive[0]
    dist, frontier = {src: 0}, [src]
    while frontier:
        nxt = []
        for v in frontier:
            for u in topo.adj[v]:
                e = edge(u, v)
                if u not in dist and fm.node_ok(u) and e not in fm.links:
                    dist[u] = dist[v] + 1
                    nxt.append(u)
        frontier = nxt
    return TAU + max(dist.values()) * (T_S + T_W)


# ------------------------------------------------------------------ метод Якобі
def make_system(n_eq, rho=RHO, seed=1):
    """Симетрична система, для якої спектральний радіус ітерацій Якобі дорівнює rho."""
    rng = np.random.default_rng(seed)
    B = rng.uniform(-1, 1, (n_eq, n_eq))
    B = (B + B.T) / 2
    np.fill_diagonal(B, 0.0)
    d = np.max(np.abs(np.linalg.eigvalsh(B))) / rho
    A = B + d * np.eye(n_eq)
    x_true = rng.uniform(-1, 1, n_eq)
    return A, A @ x_true, x_true


def run_jacobi(topo, A, b, events=None, variant="aggregated"):
    """events: {номер ітерації: (вузли, лінії, опис)} — відмови перед цією ітерацією."""
    events = events or {}
    n_eq = len(b)
    rows = np.array_split(np.arange(n_eq), topo.n)
    R = {p: rows[p - 1] for p in topo.periph}
    sizes = {p: len(R[p]) for p in topo.periph}
    D = np.diag(A)
    x_loc = {p: np.zeros(n_eq) for p in topo.periph}   # локальна копія x на кожному процесорі
    fm, t, log, status = FailMap(), 0.0, [], "не зійшовся"
    for it in range(1, MAX_IT + 1):
        if it in events:
            nodes, links, _ = events[it]
            fm = fm.add(nodes, links)
            t += reconfig_time(topo, fm)
        compute = [p for p in topo.periph if fm.node_ok(p)]
        # 1) локальні обчислення
        new_blk = {p: (b[R[p]] - A[R[p]] @ x_loc[p] + D[R[p]] * x_loc[p][R[p]]) / D[R[p]]
                   for p in compute}
        t_comp = max(2 * sizes[p] * n_eq for p in compute) * T_OP
        # 2) обмін ALL-TO-ALL BROADCAST
        res = allgather(topo, fm, sizes, variant)
        if not res.ok:
            status = f"зупинка на ітерації {it}: частина вузлів недосяжна"
            log.append(dict(it=it, t=t, t_iter=float("nan"), steps=res.steps,
                            mode=res.mode, diff=float("nan"), center=res.center_packets))
            break
        ref = compute[0]
        x_prev = x_loc[ref]
        for p in compute:
            xn = x_loc[p].copy()
            for q in res.have[p]:                 # лише блоки, що фізично дійшли
                xn[R[q]] = new_blk[q]
            x_loc[p] = xn
        diff = float(np.max(np.abs(x_loc[ref] - x_prev)))
        t_iter = t_comp + res.time
        t += t_iter
        log.append(dict(it=it, t=t, t_iter=t_iter, steps=res.steps, mode=res.mode,
                        diff=diff, center=res.center_packets))
        # 3) перевірка збіжності (кожен процесор знає повний вектор, тож перевіряє локально)
        if diff < EPS:
            status = f"зійшовся за {it} ітерацій"
            break
    compute = [p for p in topo.periph if fm.node_ok(p)]
    x = x_loc[compute[0]]
    consistent = all(np.array_equal(x, x_loc[p]) for p in compute)
    return dict(log=log, status=status, x=x, t=t, consistent=consistent)


# ------------------------------------------------------------------ експерименти
def sizes_for(topo, rows=ROWS_PER_NODE):
    return {p: rows for p in topo.periph}


def exp_validation(n=N_PERIPH):
    """Перевірка: кроки обміну в симуляції проти теоретичних значень з розділу 2."""
    P, W, S = Topology("proposed", n), Topology("wheel", n), Topology("star", n)
    g = P.g
    L0, L1 = P.leaders[0], P.leaders[1]
    m2 = P.members[0][1]                      # звичайний вузол групи 0
    cases = [
        ("Без відмов (з агрегацією)", P, FailMap(), "aggregated", "3"),
        ("Без відмов (прямий варіант)", P, FailMap(), "direct", "2"),
        (f"Відмова лінії {m2}–C", P, FailMap().add(links=[(m2, C)]), "aggregated", "4 (+1)"),
        (f"Відмова лінії {m2}–L{0}", P, FailMap().add(links=[(m2, L0)]), "aggregated", "3 (без змін)"),
        (f"Відмова лінії L1–C (вузол {L1})", P, FailMap().add(links=[(L1, C)]), "aggregated", "5 (+1 у кожен бік)"),
        ("Відмова центру", P, FailMap().add(nodes=[C]), "aggregated", f"{g // 2 + 2} (⌊g/2⌋+2)"),
        (f"Центр + ланка кільця L0–L1", P, FailMap().add(nodes=[C], links=[(L0, L1)]), "aggregated", f"≤ {g + 1} (g+1)"),
        (f"Центр + лідер L2 (вузол {P.leaders[2]})", P, FailMap().add(nodes=[C, P.leaders[2]]), "aggregated", "недосяжність"),
        ("Колесо: без відмов", W, FailMap(), "", "2"),
        ("Колесо: відмова центру", W, FailMap().add(nodes=[C]), "", f"{n // 2} (⌊n/2⌋)"),
        ("Зірка: без відмов", S, FailMap(), "", "2"),
        ("Зірка: відмова центру", S, FailMap().add(nodes=[C]), "", "система не працює"),
    ]
    out = []
    for name, topo, fm, var, theory in cases:
        r = allgather(topo, fm, sizes_for(topo), var or "aggregated")
        out.append(dict(name=name, mode=r.mode, steps=r.steps if r.ok else "—", theory=theory,
                        time=f"{r.time:.1f}" if r.ok else "—", center=r.center_packets,
                        ok="так" if r.ok else "ні"))
    return out


def exp_center_failure(A, b, fail_it=15):
    ev = {fail_it: ([C], [], "відмова центру")}
    return {k: run_jacobi(Topology(k, N_PERIPH), A, b, ev) for k in ("proposed", "wheel", "star")}


def exp_cascade(A, b):
    P = Topology("proposed", N_PERIPH)
    L0, L1 = P.leaders[0], P.leaders[1]
    m = P.members[0][1]
    ev = {
        8: ([], [(m, C)], f"лінія {m}–C"),
        16: ([], [(L1, C)], f"лінія L1–C"),
        24: ([C], [], "центр"),
        32: ([], [(L0, L1)], "ланка L0–L1"),
    }
    res = run_jacobi(P, A, b, ev)
    ev2 = {20: ([C, P.leaders[2]], [], "центр + лідер L2")}
    res2 = run_jacobi(P, A, b, ev2)
    return ev, res, ev2, res2


def exp_monte_carlo(K, T0, q_list, runs, seed=7):
    """Випадкові відмови центру та ліній (потік Пуассона, без відновлення).
    q - імовірність відмови окремого елемента за номінальний час задачі T0."""
    rng = np.random.default_rng(seed)
    out = {}
    for kind in ("proposed", "wheel", "star"):
        topo = Topology(kind, N_PERIPH)
        sizes = sizes_for(topo)
        comp = 2 * ROWS_PER_NODE * ROWS_PER_NODE * N_PERIPH * T_OP
        elems = [("n", C)] + [("l", e) for e in sorted(topo.edges)]
        cache = {}

        def state(failed):
            key = frozenset(failed)
            if key not in cache:
                fm = FailMap(frozenset(v for t_, v in key if t_ == "n"),
                             frozenset(v for t_, v in key if t_ == "l"))
                r = allgather(topo, fm, sizes)
                cache[key] = (r.ok, comp + r.time, reconfig_time(topo, fm))
            return cache[key]

        ps, ts = [], []
        for q in q_list:
            succ, times = 0, []
            for _ in range(runs):
                if q == 0:
                    fail_t = np.full(len(elems), np.inf)
                else:
                    lam = -math.log(1 - q) / T0
                    fail_t = rng.exponential(1 / lam, len(elems))
                order = np.argsort(fail_t)
                ptr, failed, t, ok = 0, set(), 0.0, True
                for _ in range(K):
                    changed = False
                    while ptr < len(order) and fail_t[order[ptr]] <= t:
                        failed.add(elems[order[ptr]])
                        ptr += 1
                        changed = True
                    good, t_it, t_rec = state(failed)
                    if changed:
                        t += t_rec
                    if not good:
                        ok = False
                        break
                    t += t_it
                if ok:
                    succ += 1
                    times.append(t / T0)
            ps.append(succ / runs)
            ts.append(float(np.mean(times)) if times else float("nan"))
        out[kind] = (ps, ts)
    return out


def exp_scaling(n_list=(16, 64, 256, 1024)):
    out = []
    for n in n_list:
        row = dict(n=n, N=n + 1)
        for kind in ("proposed", "wheel", "star"):
            topo = Topology(kind, n)
            for tag, fm in (("A", FailMap()), ("B", FailMap().add(nodes=[C]))):
                r = allgather(topo, fm, sizes_for(topo))
                row[f"{kind}_{tag}"] = (r.steps, r.time) if r.ok else None
        out.append(row)
    return out


# ------------------------------------------------------------------ графіки
def style(ax, xlabel, ylabel, title):
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=10)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2)


def plot_center_failure(res, fail_it, out):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k in ("proposed", "star", "wheel"):     # зірку малюємо товщою під колесом: їхні лінії майже збігаються
        lg = res[k]["log"]
        its = [r["it"] for r in lg if not math.isnan(r["t_iter"])]
        ti = [r["t_iter"] for r in lg if not math.isnan(r["t_iter"])]
        ax.step(its, ti, where="mid", color=COLORS[k], lw=5 if k == "star" else 2,
                label=NAMES[k])
        if res[k]["status"].startswith("зупинка"):
            ax.plot(its[-1], ti[-1], "X", ms=10, color=COLORS[k], mec="white", mew=1.5)
            ax.annotate("зупинка", (its[-1], ti[-1]), textcoords="offset points",
                        xytext=(6, -14), color=INK2, fontsize=9)
    top = max(r["t_iter"] for k in res for r in res[k]["log"] if not math.isnan(r["t_iter"]))
    ax.set_ylim(0, top * 1.2)
    ax.axvline(fail_it - 0.5, color=INK2, ls="--", lw=1)
    ax.annotate("відмова центру", (fail_it - 0.5, top * 1.2), textcoords="offset points",
                xytext=(4, -12), color=INK2, fontsize=9)
    style(ax, "Номер ітерації", "Час ітерації, мкс",
          f"Час ітерації методу Якобі (n = {N_PERIPH}), відмова центру перед ітерацією {fail_it}")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_iteration_time_center_failure.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k in ("proposed", "wheel", "star"):
        lg = [r for r in res[k]["log"] if not math.isnan(r["diff"])]
        ax.semilogy([r["t"] / 1000 for r in lg], [r["diff"] for r in lg],
                    color=COLORS[k], lw=2, label=NAMES[k])
        if res[k]["status"].startswith("зупинка"):
            ax.plot(lg[-1]["t"] / 1000, lg[-1]["diff"], "X", ms=10, color=COLORS[k],
                    mec="white", mew=1.5)
    ax.axhline(EPS, color=INK2, ls=":", lw=1)
    ax.annotate(f"eps = {EPS:g}", (0, EPS), textcoords="offset points", xytext=(4, 4),
                color=INK2, fontsize=9)
    style(ax, "Модельний час, мс", "||x(k+1) − x(k)||∞",
          "Збіжність методу Якобі в модельному часі (відмова центру)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_convergence.png"), dpi=150)
    plt.close(fig)


def plot_cascade(ev, res, out):
    lg = res["log"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.step([r["it"] for r in lg], [r["t_iter"] for r in lg], where="mid",
            color=COLORS["proposed"], lw=2)
    top = max(r["t_iter"] for r in lg) * 1.25
    for it, (_, _, name) in ev.items():
        ax.axvline(it - 0.5, color=INK2, ls="--", lw=1)
        ax.annotate(name, (it - 0.5, top), textcoords="offset points", xytext=(3, -12),
                    color=INK2, fontsize=9, rotation=0)
    ax.set_ylim(0, top * 1.02)
    style(ax, "Номер ітерації", "Час ітерації, мкс",
          "Каскад відмов у запропонованій топології: задача доходить до кінця")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_cascade.png"), dpi=150)
    plt.close(fig)


def plot_monte_carlo(q_list, mc, runs, out):
    xs = [q * 100 for q in q_list]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k in ("proposed", "wheel", "star"):
        ax.plot(xs, mc[k][0], color=COLORS[k], lw=2, marker="o", ms=8, mec="white",
                mew=2, label=NAMES[k])
    ax.set_ylim(0, 1.03)
    style(ax, "Імовірність відмови окремого елемента за час задачі, %",
          "Імовірність завершення задачі",
          f"Завершення задачі за випадкових відмов (Монте-Карло, {runs} прогонів)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_mc_success.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k in ("proposed", "wheel"):
        ax.plot(xs, mc[k][1], color=COLORS[k], lw=2, marker="o", ms=8, mec="white",
                mew=2, label=NAMES[k])
    style(ax, "Імовірність відмови окремого елемента за час задачі, %",
          "Середній час виконання / T0",
          "Середній час успішних прогонів відносно часу без відмов")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig5_mc_time.png"), dpi=150)
    plt.close(fig)


def plot_scaling(sc, out):
    Ns = [r["N"] for r in sc]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k in ("proposed", "wheel"):
        ax.loglog(Ns, [r[f"{k}_B"][0] for r in sc], color=COLORS[k], lw=2, marker="o",
                  ms=8, mec="white", mew=2, label=NAMES[k])
        for r in (sc[0], sc[-1]):
            ax.annotate(str(r[f"{k}_B"][0]), (r["N"], r[f"{k}_B"][0]),
                        textcoords="offset points", xytext=(6, -4), color=INK2, fontsize=9)
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) for n in Ns])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    style(ax, "Кількість процесорів N", "Кроків на один обмін all-gather",
          "Тривалість обміну ALL-TO-ALL після відмови центру")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig6_scaling.png"), dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ звіт
def md_table(headers, rows):
    s = "| " + " | ".join(headers) + " |\n|" + "---|" * len(headers) + "\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--runs", type=int, default=2000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rep = []

    n_eq = N_PERIPH * ROWS_PER_NODE
    A, b, x_true = make_system(n_eq)
    P = Topology("proposed", N_PERIPH)
    rep.append(f"# Результати симуляції\n\nСЛАР розміром {n_eq}×{n_eq}, "
               f"n = {N_PERIPH} обчислювальних процесорів (N = {N_PERIPH + 1}), "
               f"g = {P.g} груп по {N_PERIPH // P.g}, лідери: {P.leaders}.\n"
               f"Параметри: T_S = {T_S} мкс, T_W = {T_W} мкс/число, T_OP = {T_OP} мкс, "
               f"TAU = {TAU} мкс, eps = {EPS:g}.\n")

    # 1. Перевірка алгоритму обміну
    val = exp_validation()
    rep.append("## Таблиця 1. Обмін ALL-TO-ALL BROADCAST: симуляція проти теорії (n = 16)\n")
    rep.append(md_table(["Сценарій", "Режим", "Кроків (симуляція)", "Кроків (теорія)",
                         "Час обміну, мкс", "Пакетів у центр", "Доставлено всім"],
                        [[v["name"], v["mode"], v["steps"], v["theory"], v["time"],
                          v["center"], v["ok"]] for v in val]))

    # 2. Без відмов
    base = {k: run_jacobi(Topology(k, N_PERIPH), A, b) for k in ("proposed", "wheel", "star")}
    K = len(base["proposed"]["log"])
    T0 = base["proposed"]["t"]
    err = float(np.max(np.abs(base["proposed"]["x"] - x_true)))
    rep.append("\n## Таблиця 2. Розв'язання без відмов\n")
    rep.append(md_table(["Топологія", "Результат", "Час ітерації, мкс", "Загальний час, мс"],
                        [[NAMES[k], base[k]["status"], f"{base[k]['log'][0]['t_iter']:.1f}",
                          f"{base[k]['t'] / 1000:.2f}"] for k in base]))
    rep.append(f"\nПохибка розв'язку ||x − x*||∞ = {err:.2e}; "
               f"копії вектора x на всіх процесорах однакові: {base['proposed']['consistent']}.\n")

    # 3. Відмова центру
    fail_it = 15
    cf = exp_center_failure(A, b, fail_it)
    rep.append(f"\n## Таблиця 3. Відмова центру перед ітерацією {fail_it}\n")
    rows = []
    for k, r in cf.items():
        good = [x for x in r["log"] if not math.isnan(x["t_iter"])]
        before = good[0]["t_iter"]
        after = good[-1]["t_iter"] if len(good) >= fail_it else "—"
        rows.append([NAMES[k], r["status"], f"{before:.1f}",
                     f"{after:.1f}" if after != "—" else "—",
                     f"{r['t'] / 1000:.2f}" if not r["status"].startswith("зупинка") else "—"])
    rep.append(md_table(["Топологія", "Результат", "Час ітерації до відмови, мкс",
                         "Після відмови, мкс", "Загальний час, мс"], rows))
    plot_center_failure(cf, fail_it, args.out)

    # 4. Каскад відмов
    ev, cas, ev2, cas2 = exp_cascade(A, b)
    rep.append("\n## Таблиця 4. Каскад відмов у запропонованій топології\n")
    rows, lg = [], cas["log"]
    starts = [1] + sorted(ev)
    for i, s in enumerate(starts):
        e = (starts[i + 1] - 1) if i + 1 < len(starts) else lg[-1]["it"]
        seg = [r for r in lg if s <= r["it"] <= e]
        if not seg:
            continue
        name = "—" if s == 1 else ev[s][2]
        rows.append([f"{s}–{e}", name, seg[0]["mode"], seg[0]["steps"],
                     f"{seg[0]['t_iter']:.1f}", seg[0]["center"]])
    rep.append(md_table(["Ітерації", "Нова відмова", "Режим", "Кроків обміну",
                         "Час ітерації, мкс", "Пакетів у центр"], rows))
    err2 = float(np.max(np.abs(cas["x"] - x_true)))
    rep.append(f"\nРезультат: {cas['status']}, похибка {err2:.2e}, загальний час "
               f"{cas['t'] / 1000:.2f} мс (без відмов {T0 / 1000:.2f} мс).\n\n"
               f"Подвійна відмова «{list(ev2.values())[0][2]}» перед ітерацією "
               f"{list(ev2)[0]}: {cas2['status']}. Алгоритм виявляє недосяжну групу за "
               f"картою відмов і не пересилає пакети без кінця.\n")
    plot_cascade(ev, cas, args.out)

    # 5. Монте-Карло
    q_list = [0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
    mc = exp_monte_carlo(K, T0, q_list, args.runs)
    rep.append(f"\n## Таблиця 5. Випадкові відмови центру й ліній (Пуассон, {args.runs} прогонів, "
               f"{K} ітерацій)\n")
    rows = []
    for i, q in enumerate(q_list):
        rows.append([f"{q * 100:g}"] + [f"{mc[k][0][i]:.3f}" for k in ("proposed", "wheel", "star")]
                    + [f"{mc[k][1][i]:.3f}" for k in ("proposed", "wheel")])
    rep.append(md_table(["q, %", "P (запроп.)", "P (колесо)", "P (зірка)",
                         "T/T0 (запроп.)", "T/T0 (колесо)"], rows))
    plot_monte_carlo(q_list, mc, args.runs, args.out)

    # 6. Масштабування
    sc = exp_scaling()
    rep.append("\n## Таблиця 6. Обмін all-gather залежно від N (кроків / мкс)\n")
    f = lambda v: f"{v[0]} / {v[1]:.0f}" if v else "не працює"
    rep.append(md_table(["N", "Запроп., А", "Запроп., Б", "Колесо, А", "Колесо, Б",
                         "Зірка, А", "Зірка, Б"],
                        [[r["N"], f(r["proposed_A"]), f(r["proposed_B"]), f(r["wheel_A"]),
                          f(r["wheel_B"]), f(r["star_A"]), f(r["star_B"])] for r in sc]))
    plot_scaling(sc, args.out)

    text = "\n".join(rep)
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()