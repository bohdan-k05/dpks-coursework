import os
import math
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import DPCSLabCore as core

N_MIN, N_MAX = 2, 32           # межі параметра n (N = n*n + 1): від 5 до 1025 вузлів
DRAW_STEPS = (4, 7)            # для яких n малювати граф (n = 4 -> N = 17)
DRAW_WITHOUT_CENTER = True     # малювати також граф після вилучення центру
SHOW = True                    # показувати рисунки на екрані
CALC_CONNECTIVITY = True       # вершинна зв'язність (найповільніша частина, можна вимкнути)
COMPARE = True                 # рахувати зірку й колесо та будувати графіки порівняння

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

EDGE_COLORS = {'center': 'black', 'ring': 'red', 'leader': 'blue'}
EDGE_LABELS = {'center': 'центр - вузол', 'ring': 'лідер - лідер (кільце)', 'leader': 'лідер - вузол групи'}

COLUMNS = ['N', 'E', 'Ступінь', 'Діаметр', 'Середній діаметр', 'Топологічний трафік', 'Вартість']
if CALC_CONNECTIVITY: COLUMNS.append('Вершинна зв\'язність')


def out(filename: str) -> str:
    """Повний шлях до файлу в папці results."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, filename)


# Нумерація
def leader_of_group(k: int, n: int) -> int:
    return k * n + 1               # лідер групи k

def is_leader(i: int, n: int) -> bool:
    return i != 0 and (i - 1) % n == 0


# Побудова топологій (усі повертають граф із центром у вершині 0)
def build(n: int) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(range(n * n + 1))      # вузли додаємо явно, щоб вони були навіть без ребер
    leaders = [leader_of_group(k, n) for k in range(n)]

    # 1. Центр <-> всі периферійні вузли (базова «зірка», чорні)
    for i in range(1, n * n + 1):
        G.add_edge(0, i, kind='center')

    # 2. Лідер <-> вузли своєї групи (малі зірки всередині груп, сині)
    for k in range(n):
        L = leaders[k]
        for i in range(L + 1, L + n):
            G.add_edge(L, i, kind='leader')                            # [ЗІРКА]

    # 3. Кільце локальних лідерів (червоні)
    #    При n = 2 кільце вироджується в одне ребро (дублікат ребра граф відкидає).
    for k in range(n):
        G.add_edge(leaders[k], leaders[(k + 1) % n], kind='ring')      # [ЗІРКА]

    return G

def build_star(n: int) -> nx.Graph:
    return nx.star_graph(n * n)          # центр 0 + n*n периферійних вузлів

def build_wheel(n: int) -> nx.Graph:
    return nx.wheel_graph(n * n + 1)     # центр 0 + кільце з n*n вузлів

# назва -> (функція побудови, префікс імен файлів)
TOPOLOGIES = {'Запропонована': (build, 'star_leaders')}
if COMPARE:
    TOPOLOGIES['Зірка'] = (build_star, 'star')
    TOPOLOGIES['Колесо'] = (build_wheel, 'wheel')


# Вимірювання характеристик
def without_center(G: nx.Graph, center=0) -> nx.Graph:
    H = G.copy()
    H.remove_node(center)
    return H

def measure(G: nx.Graph) -> dict:
    """Характеристики графа. Для незв'язного графа (напр., зірка без центру)
    діаметр і похідні від нього величини не визначені - записуємо NaN."""
    if G.number_of_nodes() > 1 and G.number_of_edges() > 0 and nx.is_connected(G):
        chars = core.characteristics(G)
        # Формула трафіку в DPCSLabCore.py відрізняється від методичної,
        # тому перераховуємо T = 2*D_avg / S.
        chars['Топологічний трафік'] = 2 * chars['Середній діаметр'] / chars['Ступінь']
        if CALC_CONNECTIVITY:
            chars['Вершинна зв\'язність'] = nx.node_connectivity(G)
    else:
        nan = float('nan')
        chars = {'N': G.number_of_nodes(), 'E': G.number_of_edges(),
                 'Ступінь': max((d for _, d in G.degree()), default=0),
                 'Діаметр': nan, 'Середній діаметр': nan, 'Топологічний трафік': nan, 'Вартість': nan}
        if CALC_CONNECTIVITY:
            chars['Вершинна зв\'язність'] = 0      # граф розпався
    return {c: chars[c] for c in COLUMNS}

def build_tables(builder) -> tuple:
    """Таблиці з центром і без центру для n = N_MIN .. N_MAX."""
    with_c, without_c = {}, {}
    for n in range(N_MIN, N_MAX + 1):
        G = builder(n)
        with_c[n] = measure(G)
        without_c[n] = measure(without_center(G))
    to_df = lambda rows: pd.DataFrame.from_dict(rows, orient='index').rename_axis('n')
    return to_df(with_c), to_df(without_c)


# Візуалізація
def layout(n: int) -> dict:
    """Центр у (0,0), лідери на внутрішньому колі, вузли групи - дугою на зовнішньому."""
    pos = {0: (0.0, 0.0)}
    R_lead, R_node = 1.0, 2.0
    sector = 2 * math.pi / n
    for k in range(n):
        a0 = math.pi / 2 - k * sector                                 # група 0 зверху, далі за годинниковою
        L = leader_of_group(k, n)
        pos[L] = (R_lead * math.cos(a0), R_lead * math.sin(a0))
        members = list(range(L + 1, L + n))
        for j, i in enumerate(members):
            a = a0 + sector * 0.8 * ((j + 0.5) / len(members) - 0.5)  # рівномірно в межах сектора
            pos[i] = (R_node * math.cos(a), R_node * math.sin(a))
    return pos

def visualize(G: nx.Graph, n: int, title: str, filename: str = None):
    pos = layout(n)
    plt.figure(figsize=(10, 10))
    present = []
    for kind, color in EDGE_COLORS.items():
        edges = [(u, v) for u, v, d in G.edges(data=True) if d.get('kind') == kind]
        if not edges: continue
        present.append(kind)
        width = 1.0 if kind == 'center' else 1.8
        rad = 0.25 if kind == 'ring' else 0.0                          # кільце трохи вигинаємо, щоб не зливалося
        extra = {'connectionstyle': f'arc3,rad={rad}', 'arrows': True, 'arrowstyle': '-'} if rad else {}
        nx.draw_networkx_edges(G, pos, edgelist=edges, edge_color=color, width=width, **extra)
    leaders = [v for v in G.nodes if is_leader(v, n)]
    others = [v for v in G.nodes if v != 0 and not is_leader(v, n)]
    if 0 in G:
        nx.draw_networkx_nodes(G, pos, nodelist=[0], node_size=500, node_color='gold', edgecolors='black')
    nx.draw_networkx_nodes(G, pos, nodelist=leaders, node_size=350, node_color='salmon', edgecolors='black')
    nx.draw_networkx_nodes(G, pos, nodelist=others, node_size=250, node_color='skyblue', edgecolors='black')
    if n <= 10:
        nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold')
    handles = [Line2D([], [], color=EDGE_COLORS[k], lw=2, label=EDGE_LABELS[k]) for k in present]
    plt.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False)
    plt.title(title)
    plt.axis('equal'); plt.axis('off'); plt.tight_layout()
    if filename: plt.savefig(filename, dpi=150, bbox_inches='tight')
    if SHOW: plt.show()
    plt.close()


# Графіки порівняння
# Зірка й колесо мають ті самі N, D і S, що й запропонована,
# тому їх малюємо пунктиром поверх товстої червоної лінії, щоб було видно всі криві.
STYLES = {
    'Запропонована': dict(color='red', lw=4, marker='o', ms=5, alpha=.6, zorder=1),
    'Зірка':         dict(color='black', lw=1.5, ls='--', marker='x', ms=4, zorder=3),
    'Колесо':        dict(color='blue', lw=1.5, ls=':', marker='s', ms=3, zorder=3),
}

def plot_comparison(tables: dict, title: str, filename: str = None):
    """tables: {назва топології: DataFrame}. Незв'язні (NaN) криві пропускаються."""
    metrics = [m for m in COLUMNS if m not in ('N', 'E')]
    cols = 3
    rows = math.ceil(len(metrics) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 4.5 * rows), squeeze=False)
    plotted = set()                                                    # у легенду - лише топології з даними
    for ax, m in zip(axes.flat, metrics):
        for name, df in tables.items():
            if df[m].notna().any() and (df[m] > 0).any():
                ax.plot(df['N'], df[m], label=name, **STYLES.get(name, {}))
                plotted.add(name)
        ax.set_title(m); ax.set_xlabel('N'); ax.grid(alpha=.3)
        ax.set_xscale('log', base=2)
        if m != 'Вершинна зв\'язність': ax.set_yscale('log')
    for ax in list(axes.flat)[len(metrics):]: ax.axis('off')
    handles = [Line2D([], [], label=name, **{k: v for k, v in STYLES[name].items() if k != 'zorder'})
               for name in tables if name in STYLES and name in plotted]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    if filename: fig.savefig(filename, dpi=150)
    if SHOW: plt.show()
    plt.close(fig)


def main():
    pd.set_option('display.width', 250)
    fmt = lambda x: f'{x:.3f}'
    with_c, without_c = {}, {}

    for name, (builder, prefix) in TOPOLOGIES.items():
        with_c[name], without_c[name] = build_tables(builder)
        with_c[name].to_csv(out(f'{prefix}_with_center.csv'), encoding='utf-8-sig')
        without_c[name].to_csv(out(f'{prefix}_without_center.csv'), encoding='utf-8-sig')
        print(f'{name} - готово')

    print('\nЗапропонована топологія, з центром:')
    print(with_c['Запропонована'].to_string(float_format=fmt))
    print('\nЗапропонована топологія, без центру:')
    print(without_c['Запропонована'].to_string(float_format=fmt))

    for n in DRAW_STEPS:
        if N_MIN <= n <= N_MAX:
            G = build(n)
            N = G.number_of_nodes()
            visualize(G, n, f'Зірка з кільцем локальних лідерів: n = {n}, N = {N}',
                      out(f'star_leaders_n{n}_with_center.png'))
            if DRAW_WITHOUT_CENTER:
                visualize(without_center(G), n, f'Після відмови центру: n = {n}, N = {N - 1}',
                          out(f'star_leaders_n{n}_without_center.png'))

    if COMPARE:
        plot_comparison(with_c, 'Порівняння топологій з центром', out('comparison_with_center.png'))
        plot_comparison(without_c, 'Порівняння топологій без центру (зірка без центру розпадається)',
                        out('comparison_without_center.png'))

    print(f'\nФайли збережено в {RESULTS_DIR}')


if __name__ == '__main__':
    main()