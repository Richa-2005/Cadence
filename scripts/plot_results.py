"""Render aggregate figures from verified offline evaluation exports."""
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from scripts import verify_results as ev
from src.training.aalto_v2_evaluate import evaluate_v2_embeddings, score_v2_cohort

OUT = ev.ROOT / 'figures'
INK, MUTED, GRID = '#142d3d', '#496273', '#dce4e6'
GEN, IMP, MARK = '#007c72', '#c14b2e', '#5746a3'


def rates(genuine, impostor, cutoffs):
    """Accept all ties at the cutoff."""
    g, i = np.sort(genuine.ravel()), np.sort(impostor.ravel())
    if not g.size or not i.size or not np.isfinite(g).all() or not np.isfinite(i).all():
        raise ValueError('Expected finite scores from both classes')
    return (np.searchsorted(i, cutoffs, side='right') / i.size,
            1 - np.searchsorted(g, cutoffs, side='right') / g.size)


def interval_mass(far, frr):
    """Class proportions between measured cutoffs, without interpolation."""
    cumulative = np.array([1 - frr, far])
    shares = np.diff(np.pad(cumulative, ((0, 0), (1, 1)), constant_values=(0, 1)), axis=1)
    if not np.all(shares >= 0):
        raise ValueError('Inconsistent cumulative rates')
    return shares


def scored(genuine, impostor, cutoff, expected):
    x = np.unique(np.r_[0., genuine.ravel(), impostor.ravel(), 2.])
    far, frr = rates(genuine, impostor, x)
    sensitivity = cutoff * np.array([.8, 1., 1.2])
    table = np.column_stack([sensitivity, *rates(genuine, impostor, sensitivity)])
    np.testing.assert_allclose(table[1, 1:], expected, atol=1e-12, rtol=0)
    edges = np.linspace(0, 2, 81)
    mass = np.array([np.histogram(s, edges)[0] / s.size for s in (genuine, impostor)])
    np.testing.assert_allclose(mass.sum(axis=1), 1)
    return x, far, frr, table, mass


def original(seed):
    saved = ev.read(ev.V1 / 'aalto_final_test_v1.json')['models'][seed]
    points = saved['frozen_threshold_results']
    cal = ev.read(ev.V1 / 'enrolment_calibration_v1.json')
    dev = cal['models'][seed]['domains']['aalto']
    ev.check(points['development_eer']['threshold'] == dev['eer_point']['threshold'],
             'Aalto development EER threshold')
    table = np.array(sorted((r['threshold'], r['test_far'], r['test_frr']) for r in points.values()))
    x, far, frr = table.T
    ev.check(len(x) == 3 and x[1] == points['development_far_0.01']['threshold'], 'Aalto cutoff')
    return x, far, frr, table, interval_mass(far, frr)


def cmu(seed):
    scores, genuine = ev.cmu_scores(seed)
    saved = ev.read(ev.V1 / 'cmu_final_test_v1.json')['models'][seed]
    point = saved['frozen_threshold_results']['development_far_0.01']
    return scored(scores[genuine], scores[~genuine], point['threshold'],
                  [point['test_far'], point['test_frr']])


def aalto(model, probes=None):
    folder = ev.PAIRED if probes else ev.EVIDENCE / 'aalto_v2_70_comparison'
    manifest = ev.read(folder / 'trials.json')
    suffix = f'{probes}_attempts' if probes else 'evaluation'
    saved = ev.read(folder / f'{model}_{suffix}.json')
    ev.check(saved.pop('manifest_sha256') == ev.fingerprint(folder / 'trials.json'), model)
    ev.check(manifest['seed'] == (46 if probes else 45), 'Aalto trial seed')
    with np.load(folder / f'{model}_embeddings.npz') as data:
        ids, vectors = data['sample_id'], data['embeddings']
    if not probes:
        replay = evaluate_v2_embeddings(manifest, ids, vectors, 'test', 'normalized_centroid')
        ev.check(replay == saved, 'single-probe comparison')
    lookup = dict(zip(ids.astype(str), vectors.astype(np.float64)))
    g, i = score_v2_cohort(manifest['cohorts']['test'], lookup, 'normalized_centroid', probes)
    cutoff = saved['calibration']['threshold']
    ev.check((g.size, i.size) == (1000 if probes else 5000, 999000), 'Aalto trial counts')
    ev.check((g > cutoff).sum() == saved['false_rejects']
             and (i <= cutoff).sum() == saved['false_accepts'], model)
    return scored(g, i, cutoff, [saved['evaluation_far'], saved['evaluation_frr']])


def style(ax, xlabel, ylabel, xmax, ymax=1):
    ax.set(xlim=(0, xmax), ylim=(0, ymax), xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis='y', color=GRID, linewidth=.7)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=9)
    ax.spines[['left', 'bottom']].set_color(GRID)
    ax.spines[['top', 'right']].set_visible(False)


def panel(fig, y, label, data, sparse, peak):
    x, far, frr, trade, mass = data
    cutoff, fa, fr = trade[1]
    fig.text(.045, y + .292, label, fontsize=15, weight='bold')
    fig.text(.955, y + .292, f'Cutoff  {cutoff:.6f}     /     FAR  {fa:.4%}     /     FRR  {fr:.2%}',
             ha='right', color=MARK, weight='bold', fontsize=12)
    roc, err, dist, table = [fig.add_axes([left, y, width, .215]) for left, width in
                             [(.072, .18), (.324, .192), (.584, .182), (.796, .165)]]
    titles = ('ROC points' if sparse else 'ROC curve', 'Error rates',
              'Score distribution', 'Threshold trade-offs')
    for ax, title in zip((roc, err, dist, table), titles):
        ax.set_title(title, loc='left', fontsize=11, weight='bold', pad=10)
    style(roc, 'False accept rate', 'True accept rate', .1 if sparse else 1)
    roc.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    style(err, 'Distance cutoff', 'Error rate', .5 if sparse else 2)
    if sparse:
        err.set_title('Error rates at frozen cutoffs', loc='left', fontsize=11, weight='bold')
        roc.scatter(far, 1-frr, color=INK, s=32, clip_on=False)
        err.scatter(x, far, color=IMP, s=32, clip_on=False)
        err.scatter(x, frr, color=GEN, s=32)
    else:
        roc.plot([0, 1], [0, 1], '--', color='#a1afb9', lw=1)
        roc.step(far, 1-frr, where='post', color=INK, lw=2)
        err.step(x, far, where='post', color=IMP, lw=2)
        err.step(x, frr, where='post', color=GEN, lw=2)
    roc.scatter(fa, 1-fr, facecolors='white', edgecolors=MARK, s=65, lw=2, zorder=5, clip_on=False)
    err.axvline(cutoff, color=MARK, linestyle='--', lw=1.5)
    for rate, color in [(fa, IMP), (fr, GEN)]:
        err.scatter(cutoff, rate, s=40, c=color, edgecolors='white', zorder=5, clip_on=False)
    if sparse:
        style(dist, 'Successive bins by upper limit', 'Share of class', 4)
        ticks = [f'≤{limit:.3f}' for limit in x] + [f'>{x[-1]:.3f}']
        dist.set_xticks(np.arange(4)+.5, ticks, fontsize=8)
        np.testing.assert_allclose(mass.sum(axis=1), 1)
        np.testing.assert_allclose(mass * 162667, np.rint(mass * 162667), atol=1e-7, rtol=0)
        for i, color in enumerate((GEN, IMP)):
            dist.bar(np.arange(4)+.31+.38*i, mass[i], width=.36, color=color)
    else:
        style(dist, 'Euclidean distance', 'Share of class', 2, peak)
        for values, color in zip(mass, (GEN, IMP)):
            edges = np.linspace(0, 2, len(values)+1)
            dist.stairs(values, edges, color=color, fill=True, alpha=.17)
            dist.stairs(values, edges, color=color, lw=1.6)
        dist.axvline(cutoff, color=MARK, linestyle='--', lw=1.5)
    table.set_axis_off()
    table.set(xlim=(0, 1), ylim=(0, 1))
    for col, name in zip((.26, .65, .99), ('Cutoff', 'FAR', 'FRR')):
        table.text(col, .88, name, ha='right', color=MUTED, fontsize=10)
    table.axhspan(.36, .56, color='#eeebfb')
    for j, (threshold, a, r) in enumerate(trade):
        for col, value in zip((.26, .65, .99), (f'{threshold:.4f}', f'{a:.4%}', f'{r:.2%}')):
            table.text(col, .68-.22*j, value, va='center', ha='right', fontsize=10,
                       color=MARK if j == 1 else INK, weight='bold' if j == 1 else 'normal')
    table.text(.98, .01, 'Frozen cutoffs' if sparse else 'Cutoff × 0.8, 1.0 and 1.2',
               ha='right', color=MUTED, fontsize=9)


def draw(path, title, subtitle, rows, sparse=False):
    fig = plt.figure(figsize=(15, 9), facecolor='white')
    fig.text(.045, .949, 'CADENCE    /    OFFLINE EVALUATION', weight='bold', color=GEN, fontsize=10)
    fig.text(.045, .891, title, weight='bold', fontsize=24)
    fig.text(.045, .852, subtitle, color=MUTED, fontsize=11)
    for pos, color, label in [(.045, GEN, 'Genuine scores · FRR'), (.232, IMP, 'Impostor scores · FAR'),
                              (.424, MARK, 'Frozen cutoff targeting 1% calibration FAR')]:
        fig.text(pos, .808, '●  ' + label, color=color, fontsize=10, weight='bold')
    peak = np.ceil(max(row[-1].max() for _, row in rows) * 100 + .5) / 100
    for y, (label, values) in zip((.469, .097), rows):
        panel(fig, y, label, values, sparse, peak)
    note = ('Only measured points are shown. Bin shares come from differences in cumulative rates at the three full-precision cutoffs.'
            if sparse else 'Distance ≤ cutoff is accepted. Each class totals 100% across bins of width 0.025. Adjacent table rows illustrate sensitivity on test data.')
    fig.text(.045, .016, note, color=MUTED, fontsize=10)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    ev.main()
    plt.rcParams.update({'text.color': INK, 'axes.labelcolor': MUTED,
                         'axes.labelsize': 10, 'axes.titlecolor': INK})
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as temp:
        stage = Path(temp)
        seeds = ('123', '124')
        draw(stage / 'aalto-original.png', 'Aalto   /   Original single-session benchmark',
             'Test split   ·   16,279 users   ·   162,667 genuine and 162,667 impostor decisions per seed   ·   One random wrong identity per probe',
             [(f'v1   /   Seed {s}', original(s)) for s in seeds], sparse=True)
        draw(stage / 'cmu.png', 'CMU   /   Cross-session verification',
             'Test split   ·   41 unseen users   ·   Session 7 → 8   ·   2,050 genuine and 82,000 impostor decisions per seed',
             [(f'v1   /   Seed {s}', cmu(s)) for s in seeds])
        draw(stage / 'aalto-comparison.png', 'Aalto   /   Single-probe comparison cohort',
             'Separate test subset   ·   Trial seed 45   ·   1,000 users   ·   5,000 genuine and 999,000 impostor decisions per seed',
             [(f'v1   /   Seed {s}', aalto('v1_seed'+s)) for s in seeds])
        for version, seed in [('v1', '123'), ('v1', '124'), ('v2', '42'), ('v2', '43')]:
            draw(stage / f'paired-{version}-{seed}.png', f'Aalto   /   Paired probes   ·   {version} seed {seed}',
                 'Confirmation test subset   ·   Trial seed 46   ·   1,000 users   ·   1,000 genuine and 999,000 impostor decisions per mode',
                 [('One probe', aalto(version+'_seed'+seed, 1)),
                  ('Two probes   /   Mean distance', aalto(version+'_seed'+seed, 2))])
        for file in sorted(stage.glob('*.png')):
            file.replace(OUT / file.name)
            print(f'Verified and saved {file.name}')


if __name__ == '__main__':
    main()
