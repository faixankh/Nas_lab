from __future__ import annotations

import json
from pathlib import Path
import csv
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, ArrowStyle, FancyArrowPatch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'assets' / 'figures' / 'omega'
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / 'results' / 'omega_study'

with (RES / 'omega_history.json').open() as f:
    history = json.load(f)
with (RES / 'omega_summary.json').open() as f:
    summary = json.load(f)
with (RES / 'omega_leaderboard.csv').open() as f:
    leaderboard = list(csv.DictReader(f))

# Pareto style frontier
lat = [float(r['pred_latency_ms']) for r in history]
acc = [float(r['pred_val_accuracy']) for r in history]
energy = [float(r['pred_energy_mj']) for r in history]
rungs = [int(r['rung']) for r in history]
plt.figure(figsize=(10, 7))
sc = plt.scatter(lat, acc, s=[e*5 for e in energy], c=rungs)
plt.xlabel('Predicted latency (ms)')
plt.ylabel('Predicted validation accuracy (%)')
plt.title('Latency–accuracy search landscape (bubble size = energy)')
cb = plt.colorbar(sc)
cb.set_label('Successive-halving rung')
for row in leaderboard[:5]:
    plt.annotate(row['arch_id'], (float(row['pred_latency_ms']), float(row['pred_val_accuracy'])), fontsize=8)
plt.tight_layout()
plt.savefig(OUT / 'omega_search_landscape.png', dpi=220)
plt.close()

# Rung progression
rung_scores = defaultdict(list)
for r in history:
    rung_scores[int(r['rung'])].append(float(r['composite_score']))
plt.figure(figsize=(10, 6))
xs = sorted(rung_scores)
means = [sum(rung_scores[x])/len(rung_scores[x]) for x in xs]
mins = [min(rung_scores[x]) for x in xs]
maxs = [max(rung_scores[x]) for x in xs]
plt.plot(xs, means, marker='o')
plt.fill_between(xs, mins, maxs, alpha=0.2)
plt.xticks(xs)
plt.xlabel('Rung')
plt.ylabel('Composite score')
plt.title('Multi-fidelity pruning progression')
plt.tight_layout()
plt.savefig(OUT / 'multi_fidelity_progression.png', dpi=220)
plt.close()

# Proxy correlation
zc = [float(r['zero_cost_score']) for r in history]
rob = [float(r['pred_robust_accuracy']) for r in history]
plt.figure(figsize=(9, 6))
plt.scatter(zc, rob, alpha=0.75)
plt.xlabel('Zero-cost score')
plt.ylabel('Predicted robust accuracy (%)')
plt.title('Zero-cost proxy signal vs robust accuracy estimate')
plt.tight_layout()
plt.savefig(OUT / 'proxy_correlation.png', dpi=220)
plt.close()

# leaderboard board
fig, ax = plt.subplots(figsize=(12, 6))
ax.axis('off')
ax.set_title('Top candidate architectures from omega study', fontsize=16, pad=16)
columns = ['arch_id','pred_val_accuracy','pred_robust_accuracy','pred_latency_ms','pred_energy_mj','pred_ece','composite_score']
cell_text = []
for r in leaderboard[:10]:
    cell_text.append([r[c] for c in columns])
table = ax.table(cellText=cell_text, colLabels=columns, loc='center')
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.5)
plt.tight_layout()
plt.savefig(OUT / 'omega_leaderboard_board.png', dpi=220)
plt.close()

# architecture diagram using PIL
img = Image.new('RGB', (1600, 900), 'white')
d = ImageDraw.Draw(img)
# title
try:
    font = None
except Exception:
    font = None

blocks = [
    ('Benchmark adapters', (80,120,320,210)),
    ('Zero-cost proxies', (420,120,660,210)),
    ('One-shot supernet', (760,120,1010,210)),
    ('Multi-fidelity scheduler', (1120,120,1450,210)),
    ('Persistent Optuna studies', (80,360,360,450)),
    ('Surrogate + hardware objectives', (450,360,810,450)),
    ('Report generator', (900,360,1160,450)),
    ('Evidence boards / dashboard', (1220,360,1520,450)),
]
for text, box in blocks:
    d.rounded_rectangle(box, radius=20, outline='black', width=4, fill=(245,248,252))
    d.text((box[0]+20, box[1]+35), text, fill='black')
# arrows
arrow_pairs = [((320,165),(420,165)),((660,165),(760,165)),((1010,165),(1120,165)),((240,210),(220,360)),((540,210),(630,360)),((1280,210),(1280,360)),((360,405),(450,405)),((810,405),(900,405)),((1160,405),(1220,405))]
for p1,p2 in arrow_pairs:
    d.line([p1,p2], fill='black', width=5)
    d.polygon([(p2[0],p2[1]),(p2[0]-16,p2[1]-8),(p2[0]-16,p2[1]+8)], fill='black')
d.text((70,40), 'OmniNAS Lab — postdoc-grade system architecture', fill='black')
img.save(OUT / 'omega_system_architecture.png')

# hero board
fig = plt.figure(figsize=(16, 9))
fig.patch.set_facecolor('white')
ax = fig.add_axes([0,0,1,1]); ax.axis('off')
ax.text(0.04, 0.92, 'OmniNAS Lab Omega', fontsize=28, weight='bold')
ax.text(0.04, 0.87, 'Benchmark-true + protocol-heavy NAS research platform', fontsize=16)
left = [('Backends', 'NAS-Bench-201 / NATS-Bench / HW-NAS-Bench'),('Search', 'Zero-cost ranking + Optuna + multi-fidelity pruning'),('Training', 'One-shot supernet scaffolding + preview/train hooks'),('Outputs', 'leaderboards, Pareto boards, ablations, HTML reports')]
y=0.72
for title, desc in left:
    ax.add_patch(Rectangle((0.04,y-0.05),0.42,0.08,fill=False,linewidth=2))
    ax.text(0.06,y, title, fontsize=15, weight='bold')
    ax.text(0.19,y, desc, fontsize=13)
    y-=0.11
metrics = [('Candidates', str(summary['candidate_count'])),('History rows', str(summary['history_rows'])),('Best accuracy', f"{summary['best_pred_val_accuracy']:.2f}%"),('Best latency', f"{summary['best_pred_latency_ms']:.2f} ms")]
y=0.74
for k,v in metrics:
    ax.add_patch(Rectangle((0.58,y-0.04),0.15,0.10,fill=False,linewidth=2))
    ax.text(0.595,y+0.015,k,fontsize=13,weight='bold')
    ax.text(0.595,y-0.01,v,fontsize=18)
    y-=0.14
ax.text(0.56,0.18,'Key message', fontsize=18, weight='bold')
ax.text(0.56,0.12,'Serious NAS repo = benchmark provenance + search discipline + evidence-rich reporting.', fontsize=15)
plt.savefig(OUT / 'omega_hero_board.png', dpi=220)
plt.close()

# experiment board
fig, axs = plt.subplots(2,2, figsize=(14,10))
axs[0,0].hist(lat, bins=16)
axs[0,0].set_title('Latency distribution')
axs[0,1].hist(acc, bins=16)
axs[0,1].set_title('Accuracy distribution')
axs[1,0].hist(energy, bins=16)
axs[1,0].set_title('Energy distribution')
counts = Counter(rungs)
axs[1,1].bar(list(counts.keys()), list(counts.values()))
axs[1,1].set_title('Survivors by rung')
plt.tight_layout()
plt.savefig(OUT / 'omega_experiment_board.png', dpi=220)
plt.close()

# provenance board
fig, ax = plt.subplots(figsize=(12,6))
ax.axis('off')
ax.set_title('Claim boundary and provenance discipline', fontsize=18)
rows = [
    ('Preview mode', 'Runnable without external assets', 'Good for software validation / GitHub demos'),
    ('Benchmark-backed mode', 'Requires real APIs and benchmark files', 'Allowed for benchmark-backed comparative claims'),
    ('Hardware-aware mode', 'Adds HW-NAS-Bench device-cost provenance', 'Allowed for device-aware Pareto analysis'),
]
y=0.75
for a,b,c in rows:
    ax.add_patch(Rectangle((0.04,y-0.05),0.26,0.10,fill=False,linewidth=2))
    ax.add_patch(Rectangle((0.31,y-0.05),0.28,0.10,fill=False,linewidth=2))
    ax.add_patch(Rectangle((0.60,y-0.05),0.34,0.10,fill=False,linewidth=2))
    ax.text(0.05,y,a,fontsize=13,weight='bold')
    ax.text(0.32,y,b,fontsize=12)
    ax.text(0.61,y,c,fontsize=12)
    y-=0.18
plt.tight_layout()
plt.savefig(OUT / 'omega_provenance_board.png', dpi=220)
plt.close()

# simple animation gif from rung boards
frames=[]
for rung in sorted(set(rungs)):
    plt.figure(figsize=(8,6))
    rr=[r for r in history if int(r['rung'])==rung]
    plt.scatter([float(x['pred_latency_ms']) for x in rr],[float(x['pred_val_accuracy']) for x in rr])
    plt.xlabel('Latency (ms)')
    plt.ylabel('Val accuracy (%)')
    plt.title(f'Rung {rung} search survivors')
    tmp=OUT / f'_frame_{rung}.png'
    plt.tight_layout(); plt.savefig(tmp, dpi=150); plt.close()
    frames.append(Image.open(tmp))
frames[0].save(ROOT / 'assets' / 'animations' / 'omega_search_progress.gif', save_all=True, append_images=frames[1:], duration=700, loop=0)
for rung in sorted(set(rungs)):
    (OUT / f'_frame_{rung}.png').unlink(missing_ok=True)

# html report
html = f"""<!doctype html><html><head><meta charset='utf-8'><title>OmniNAS Omega Report</title>
<style>body{{font-family:Arial,sans-serif;margin:32px;line-height:1.4}} img{{max-width:100%;border:1px solid #ddd;margin:18px 0}} .grid{{display:grid;grid-template-columns:1fr 1fr;gap:24px}}</style></head><body>
<h1>OmniNAS Lab Omega Report</h1>
<p>Best architecture: <b>{summary['best_arch']}</b> &nbsp; Accuracy: <b>{summary['best_pred_val_accuracy']}</b> &nbsp; Latency: <b>{summary['best_pred_latency_ms']}</b> ms</p>
<div class='grid'>
<div><img src='../../assets/figures/omega/omega_search_landscape.png'><img src='../../assets/figures/omega/proxy_correlation.png'></div>
<div><img src='../../assets/figures/omega/multi_fidelity_progression.png'><img src='../../assets/figures/omega/omega_experiment_board.png'></div>
</div>
<img src='../../assets/figures/omega/omega_leaderboard_board.png'>
<img src='../../assets/figures/omega/omega_provenance_board.png'>
</body></html>"""
(ROOT / 'reports' / 'omega' / 'omega_report.html').write_text(html, encoding='utf-8')
