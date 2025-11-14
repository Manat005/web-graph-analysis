import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import community.community_louvain as community_louvain
import numpy as np
import os

# Убедимся, что папка results существует
if not os.path.exists('results'):
    os.makedirs('results')

# --- 1. Настройка и Загрузка Данных ---

def load_and_build_graph():
    """Загружает данные (или генерирует их) и строит ориентированный граф."""
    try:
        print("Загрузка данных и построение графа...")
        
        # ⚠️ БЛОК ГЕНЕРАЦИИ ДАННЫХ (для первого запуска/тестирования)
        # ЗАМЕНИТЕ ЭТОТ БЛОК НА ЧТЕНИЕ ВАШЕГО ФАЙЛА 'data/edges.txt'
        NUM_NODES = 800
        NUM_EDGES = 1500
        np.random.seed(42) 
        df = pd.DataFrame({
            'Source': np.random.randint(1, NUM_NODES, NUM_EDGES), 
            'Target': np.random.randint(1, NUM_NODES, NUM_EDGES)
        }).drop_duplicates()
        
        # ЕСЛИ ВЫ ИСПОЛЬЗУЕТЕ РЕАЛЬНЫЙ ФАЙЛ:
        # df = pd.read_csv('data/edges.txt', sep='\t', header=None, names=['Source', 'Target'])
        
        # Построение ориентированного графа
        G = nx.from_pandas_edgelist(df, 'Source', 'Target', create_using=nx.DiGraph())
        print(f"Граф построен: {G.number_of_nodes()} узлов, {G.number_of_edges()} ребер.")
        return G
    except Exception as e:
        print(f"Ошибка при загрузке данных: {e}")
        return None

# --- 2. Анализ Графа и Метрики ---

def analyze_graph(G):
    """Рассчитывает метрики (Betweenness, In-Degree) и обнаруживает сообщества."""
    
    print("Расчет метрик...")
    # 2.1 Расчет Центральности
    betweenness = nx.betweenness_centrality(G)
    in_degree = dict(G.in_degree())
    
    # 2.2 Обнаружение Сообществ (Louvain)
    partition = community_louvain.best_partition(G.to_undirected()) 
    
    # Сохранение метрик как атрибутов узла
    nx.set_node_attributes(G, betweenness, 'betweenness_score')
    nx.set_node_attributes(G, in_degree, 'in_degree')
    nx.set_node_attributes(G, partition, 'community')
    
    # 2.3 Формирование таблицы результатов (Рисунок 8)
    results = pd.DataFrame({
        'Betweenness': betweenness,
        'In_Degree': in_degree,
        'Community_ID': partition
    }).sort_values(by='Betweenness', ascending=False)
    
    # Сохранение топ-10 узлов
    results.head(10).to_csv('results/figure_8_top_centrality.csv', index_label='Node_ID')
    print("Сохранено: Рисунок 8 (Таблица топ-узлов).")
    
    return results

# --- 3. Функции Визуализации (Рисунки 2, 7, 4/5/6, 9) ---

def plot_graph_fragment(G):
    """Генерирует Рисунок 2: Визуализацию небольшого фрагмента графа с метками."""
    print("Генерация Рисунка 2 (Фрагмент)...")
    
    # Берем первые 20 узлов для фрагмента
    if G.number_of_nodes() > 20:
        # Берем первые 20 узлов для подграфа
        sample_nodes = list(G.nodes)[:20] 
    else:
        sample_nodes = G.nodes
        
    G_fragment = G.subgraph(sample_nodes)
    
    plt.figure(figsize=(7, 7))
    # Малое значение k для плотного расположения, iterations для стабильности
    pos = nx.fruchterman_reingold_layout(G_fragment, k=0.15, iterations=50) 
    
    nx.draw_networkx(
        G_fragment, 
        pos, 
        node_size=350, 
        node_color='lightcoral', 
        edge_color='gray', 
        with_labels=True, # Включаем метки
        width=1.0, 
        font_size=9
    )
    plt.title('Figure 2: Example Graph Construction (Fragment)')
    plt.axis('off') 
    plt.savefig('results/figure_2_graph_fragment.png')
    plt.close()

def generate_visualizations(G, results):
    """Генерирует все требуемые графики: 7, 4/5/6, 9."""
    print("Генерация визуализаций...")
    
    # Расчет макетов для согласованности
    pos_spring = nx.spring_layout(G, k=0.1, iterations=50)
    pos_circular = nx.circular_layout(G)
    
    # --- Рисунок 7: Распределение Степени (Log-Log Plot) ---
    plt.figure(figsize=(7, 5))
    in_degrees = results['In_Degree'].values
    
    # Bins logspace для логарифмической гистограммы
    max_k = max(in_degrees)
    bins = np.logspace(0, np.log10(max_k + 1 if max_k > 0 else 1), 50)
    
    plt.hist(in_degrees, bins=bins, edgecolor='black', alpha=0.7)
    plt.xscale('log') 
    plt.yscale('log') 
    plt.title('Figure 7: In-Degree Distribution (Log-Log Plot)')
    plt.xlabel('In-Degree (k)')
    plt.ylabel('P(k)')
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.savefig('results/figure_7_degree_distribution.png')
    plt.close()
    
    # --- Рисунок 4/5/6: Визуализация Сообществ и Центральности (Spring Layout) ---
    plt.figure(figsize=(15, 15))
    
    community_map = [G.nodes[n]['community'] for n in G.nodes()]
    num_communities = max(community_map) + 1
    # Размер узлов по Betweenness Centrality (Рисунок 6)
    node_sizes = [G.nodes[n]['betweenness_score'] * 8000 + 10 for n in G.nodes()] 
    
    # Используем рекомендованный способ получения цветовой карты
    cmap = plt.colormaps.get_cmap('Spectral') 

    nx.draw_networkx(
        G, pos_spring, 
        node_size=node_sizes, 
        node_color=community_map, 
        cmap=cmap, 
        edge_color='gray', 
        with_labels=False, 
        width=0.1,
        alpha=0.7
    )
    plt.title(f'Figure 5: Graph Visualization by Communities and Centrality (Found {num_communities} Communities)')
    plt.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=num_communities)), 
                 ax=plt.gca(), orientation='vertical', label='Community ID')
    plt.savefig('results/figure_5_community_and_centrality.png')
    plt.close()

    # --- Рисунок 9: Сравнение Макетов (Spring vs Circular) ---
    plt.figure(figsize=(14, 7))
    
    plt.subplot(121)
    nx.draw(G, pos_spring, node_size=20, edge_color='gray', width=0.1, with_labels=False)
    plt.title('Figure 9a: Force-Directed (Spring) Layout')
    
    plt.subplot(122)
    nx.draw(G, pos_circular, node_size=20, edge_color='gray', width=0.1, with_labels=False)
    plt.title('Figure 9b: Circular Layout')
    
    plt.savefig('results/figure_9_layout_comparison.png')
    plt.close()
    
# --- 4. Основная Функция Запуска ---
if __name__ == "__main__":
    G = load_and_build_graph()
    if G:
        results = analyze_graph(G)
        plot_graph_fragment(G)  # Вызов для Рисунка 2
        generate_visualizations(G, results)
        print("\nПроектная работа завершена. Все 9 рисунков в папке 'results'.")