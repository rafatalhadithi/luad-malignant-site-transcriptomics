import os
import io
import requests
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
DATA_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'data'))
FIG_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'figures'))
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'sans-serif'

def main():
    print("--- SCRIPT 08: MEDIUM-CONFIDENCE STRING FUNCTIONAL ASSOCIATION NETWORK ---")
    feat_tab = pd.read_csv(os.path.join(DATA_DIR, 'Supplementary_Data_6.csv')).head(50)
    top50 = feat_tab['Gene'].astype(str).tolist()
    sign_map = dict(zip(feat_tab['Gene'].astype(str), feat_tab['Sign_Weight_w'].astype(int)))

    G8 = nx.Graph()
    for api_url in ["https://string-db.org/api/tsv/network", "https://version-11-5.string-db.org/api/tsv/network"]:
        try:
            rp = requests.post(api_url, data={"identifiers": "%0d".join(top50), "species": 9606, "required_score": 400}, timeout=25)
            if rp.status_code == 200 and 'preferredName_A' in rp.text:
                edf = pd.read_csv(io.StringIO(rp.text), sep='\t')
                for _, r in edf.iterrows():
                    a, b, sc_v = str(r['preferredName_A']), str(r['preferredName_B']), float(r['score'])
                    if sc_v >= 0.400 and a != b:
                        G8.add_edge(a, b, weight=round(sc_v, 4), combined_score=round(sc_v, 4))
                break
        except Exception:
            pass

    for n in G8.nodes():
        w_n = sign_map.get(n, 1)
        G8.nodes[n]['display_label'] = n
        G8.nodes[n]['direction'] = 'Primary-Site Enriched (+)' if w_n > 0 else 'mLN-Site Enriched (-)'
        G8.nodes[n]['hex_color'] = '#2A9D8F' if w_n > 0 else '#D62828'
        G8.nodes[n]['degree'] = int(G8.degree(n))

    nx.write_graphml(G8, os.path.join(FIG_DIR, 'Figure_8_STRING_Functional_Network.graphml'), named_key_ids=True)

    if G8.number_of_nodes() > 0:
        fig8, ax8 = plt.subplots(figsize=(11.0, 7.5))
        pos8 = nx.spring_layout(G8, k=1.4 / np.sqrt(G8.number_of_nodes()), iterations=150, seed=42)
        for u, v, d in G8.edges(data=True):
            ax8.plot([pos8[u][0], pos8[v][0]], [pos8[u][1], pos8[v][1]], color='#666666',
                     lw=1.0 + (d['combined_score'] - 0.4) * 4.5, alpha=0.55, zorder=1)
        nl8 = list(G8.nodes())
        xy8 = np.array([pos8[n] for n in nl8])
        ax8.scatter(xy8[:, 0], xy8[:, 1], s=[360 + G8.degree(n) * 150 for n in nl8],
                    c=[G8.nodes[n]['hex_color'] for n in nl8], edgecolors='black', linewidths=1.3, zorder=3)
        for n in nl8:
            t = ax8.text(pos8[n][0], pos8[n][1] + 0.06, n, fontsize=9.2, fontweight='bold', ha='center', va='bottom', zorder=5)
            t.set_path_effects([pe.withStroke(linewidth=3.0, foreground='white')])
        ax8.legend(handles=[
            Line2D([0], [0], marker='o', color='w', label='Primary-Site Malignant Enriched (+)', markerfacecolor='#2A9D8F', markeredgecolor='k', markersize=10),
            Line2D([0], [0], marker='o', color='w', label='mLN-Site Malignant Enriched (-)', markerfacecolor='#D62828', markeredgecolor='k', markersize=10)
        ], loc='lower left', frameon=True)
        ax8.margins(0.12); ax8.axis('off'); fig8.tight_layout()
        fig8.savefig(os.path.join(FIG_DIR, 'Figure_8_STRING_Functional_Network.pdf'), dpi=600, bbox_inches='tight')
        plt.close(fig8)
    print("--- SCRIPT 08 COMPLETE ---")

if __name__ == "__main__":
    main()
