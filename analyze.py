"""Step 4: results -> summary table, paired tests, break-even point and learning-curve figures.

    python analyze.py --target-study L
"""
import argparse

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42    # embed TrueType fonts in PDF figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from p300.data import ROOT

METRICS = {'auc': 'Epoch-level ROC AUC', 'char_acc': 'Character selection accuracy'}
CURVES = {   # method -> (legend label, colour); colours are fixed per method
    'ft_all': ('Fine-tuned EEGNet, all layers', '#257de0'),
    'ft_head': ('Fine-tuned EEGNet, head only', '#f47230'),
    'scratch': ('EEGNet from scratch', '#00b894'),
    'lda_user': ('User-specific sLDA', '#f2a600'),
}
INK, INK_2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'


def load_results(results_dir, target_study):
    files = sorted(results_dir.glob(f'{target_study}_*.csv'))
    assert files, f'no results for Study {target_study} in {results_dir}'
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # Pretraining setting a row depends on; empty for scratch / user-specific sLDA.
    df['pretrain'] = np.where(df.domain == 'none', '', df.domain + ', n=' + df.n_pre.astype(str))
    return df


def per_subject(df, metric):
    """One value per (pretrain, method, fraction, participant): mean over draws and seeds.
    At 0 % the fine-tuned EEGNet is the generic EEGNet, so its curves start there."""
    s = df.groupby(['pretrain', 'method', 'frac', 'target'], as_index=False)[metric].mean()
    generic = s[s.method == 'eegnet_generic']
    return pd.concat([s, generic.assign(method='ft_all'), generic.assign(method='ft_head')], ignore_index=True)


def _wilcoxon_by_frac(x, y, **labels):
    """x, y: Series indexed by (frac, target). Paired test per fraction, Holm-corrected over fractions."""
    both = pd.concat([x.rename('x'), y.rename('y')], axis=1).dropna()
    rows = []
    for frac, g in both.groupby(level='frac'):
        diff = (g.x - g.y).to_numpy()
        p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        rows.append(dict(labels, frac=frac, n=len(diff), n_pos=int((diff > 0).sum()), mean_a=g.x.mean(),
                         mean_b=g.y.mean(), mean_diff=diff.mean(), p=p))
    if rows:
        holm = multipletests([r['p'] for r in rows], method='holm')[1]
        rows = [dict(r, p_holm=h) for r, h in zip(rows, holm)]
    return rows


def _setting(domain, n):
    return f'{domain}, n={n}'


def _domain_n(pre):
    domain, n = pre.split(', n=')
    return domain, int(n)


def paired_tests(s, metric):
    """Paired Wilcoxon signed-rank tests across participants.

    Without pretraining: EEGNet from scratch vs user-specific sLDA. Per pretraining setting:
    generic EEGNet vs generic sLDA (RQ1), fine-tuned EEGNet vs the calibration-only baselines
    (RQ2) and all layers vs head only. Across settings: within- vs cross-domain pretraining and
    largest vs smallest pretraining draw (RQ3)."""
    wide = s.pivot_table(index=['pretrain', 'frac', 'target'], columns='method', values=metric)
    settings = [p for p in wide.index.get_level_values('pretrain').unique() if p]
    has_base = '' in wide.index.get_level_values('pretrain')

    def col(pre, method):
        c = wide.xs(pre, level='pretrain')[method]
        if method in ('ft_all', 'ft_head'):     # their 0 % point is the generic EEGNet, tested separately
            c = c[c.index.get_level_values('frac') > 0]
        return c

    out = []
    if has_base:
        out += _wilcoxon_by_frac(col('', 'scratch'), col('', 'lda_user'), metric=metric, pretrain='',
                                 a='scratch', b='lda_user')
    for pre in settings:
        out += _wilcoxon_by_frac(col(pre, 'eegnet_generic'), col(pre, 'lda_generic'),
                                 metric=metric, pretrain=pre, a='eegnet_generic', b='lda_generic')
        out += _wilcoxon_by_frac(col(pre, 'ft_all'), col(pre, 'ft_head'),
                                 metric=metric, pretrain=pre, a='ft_all', b='ft_head')
        if has_base:
            for a in ('ft_all', 'ft_head'):
                for b in ('lda_user', 'scratch'):
                    out += _wilcoxon_by_frac(col(pre, a), col('', b), metric=metric, pretrain=pre, a=a, b=b)

    sizes = {d: sorted(n for dom, n in map(_domain_n, settings) if dom == d) for d in ('within', 'cross')}
    pretrained = ('eegnet_generic', 'lda_generic', 'ft_all', 'ft_head')
    # Within vs cross at equal pretraining size, plus smallest within vs largest cross
    # (does domain match outweigh data volume?).
    pairs = [(n, n) for n in sizes['within'] if n in sizes['cross']]
    if sizes['within'] and sizes['cross'] and sizes['within'][0] < sizes['cross'][-1]:
        pairs.append((sizes['within'][0], sizes['cross'][-1]))
    for n_within, n_cross in pairs:
        wi, cr = _setting('within', n_within), _setting('cross', n_cross)
        for method in pretrained:
            out += _wilcoxon_by_frac(col(wi, method), col(cr, method), metric=metric, pretrain=f'{wi} vs {cr}',
                                     a=f'{method} [within]', b=f'{method} [cross]')
    # Largest vs smallest pretraining draw of the same domain (does more pretraining data help?).
    for domain, ns in sizes.items():
        if len(ns) > 1:
            big, small = _setting(domain, ns[-1]), _setting(domain, ns[0])
            for method in pretrained:
                out += _wilcoxon_by_frac(col(big, method), col(small, method), metric=metric,
                                         pretrain=f'{big} vs {small}',
                                         a=f'{method} [n={ns[-1]}]', b=f'{method} [n={ns[0]}]')
    return pd.DataFrame(out)


def break_even(s):
    """How much calibration data a method needs to match the fully calibrated user-specific sLDA.

    s: per-participant AUC. Per method and calibration fraction: mean gap to the same participant's
    sLDA trained on the whole pool, and the number of participants at or above it. A method's
    break-even point is the smallest fraction at which the mean gap is >= 0."""
    lda = s[s.method == 'lda_user']
    if lda.empty:
        return pd.DataFrame()
    ref = lda[lda.frac == lda.frac.max()].set_index('target').auc
    out = []
    for (pre, method), g in s[s.method.isin(['ft_all', 'ft_head', 'scratch', 'lda_user'])].groupby(['pretrain', 'method']):
        gap = (g.auc - g.target.map(ref)).groupby(g.frac)
        tab = pd.DataFrame(dict(mean_gap=gap.mean(), n_reached=gap.apply(lambda d: int((d >= 0).sum())),
                                n=gap.count())).reset_index()
        reached = tab.frac[tab.mean_gap >= 0]
        out.append(tab.assign(pretrain=pre, method=method, break_even_frac=reached.min() if len(reached) else np.nan))
    return pd.concat(out, ignore_index=True)[['pretrain', 'method', 'frac', 'mean_gap', 'n_reached', 'n', 'break_even_frac']]


def headline_settings(summary):
    """The largest pretraining draw of each source domain."""
    largest = {}
    for domain, n in map(_domain_n, (p for p in summary.pretrain.unique() if p)):
        largest[domain] = max(n, largest.get(domain, 0))
    return [_setting(d, largest[d]) for d in ('within', 'cross') if d in largest]


def _panel_title(pre):
    if not pre:
        return 'No pretraining'
    domain, n = _domain_n(pre)
    return f'{domain.capitalize()}-domain pretraining, {n:,} epochs'


def plot_curves(summary, metric, n_subjects, path, settings=None, panel=(5.2, 3.9)):
    """One panel per pretraining setting: mean +/- SD over participants against calibration fraction.

    settings restricts the panels to some pretraining settings (default: all of them);
    panel is the (width, height) of one panel in inches."""
    m = summary[summary.metric == metric]
    if settings is None:
        settings = sorted((p for p in m.pretrain.unique() if p),
                          key=lambda p: (_domain_n(p)[0] != 'within', _domain_n(p)[1])) or ['']
    n_cols = min(3, len(settings))
    n_rows = -(-len(settings) // n_cols)
    fig_w, fig_h = panel[0] * n_cols, panel[1] * n_rows + 0.6
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), sharey=True, squeeze=False)
    for ax in axes.flat[len(settings):]:
        ax.set_visible(False)
    legend = {}
    for ax, pre in zip(axes.flat, settings):
        for j, (method, (label, color)) in enumerate(CURVES.items()):
            g = m[(m.method == method) & m.pretrain.isin(['', pre] if method in ('scratch', 'lda_user') else [pre])]
            g = g.sort_values('frac')
            if g.empty:
                continue
            x = 100 * g.frac + (j - 1.5) * 0.8          # small dodge so the SD bars do not overlap
            legend[label] = ax.errorbar(x, g['mean'], yerr=g['std'], color=color, lw=2, marker='o', ms=6,
                                        mec='white', mew=1.2, elinewidth=1, capsize=0, zorder=3)
        ref = m[(m.method == 'lda_generic') & (m.pretrain == pre)]
        if len(ref):
            legend['Generic sLDA, no calibration'] = ax.axhline(ref['mean'].iloc[0], color=INK_2, lw=1,
                                                                ls=(0, (4, 3)), zorder=2)
        ax.set_title(_panel_title(pre), fontsize=10.5, color=INK, loc='left')
        ax.set_xlabel('Calibration data (% of pool)', color=INK_2)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis='y', color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, length=0)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(AXIS)
    for row in axes:
        row[0].set_ylabel(f'{METRICS[metric]}\n(mean ± SD, {n_subjects} participants)', color=INK_2)
    ncol = max(1, min(len(legend), int(fig_w / 2.4)))
    legend_rows = -(-len(legend) // ncol)
    fig.legend(legend.values(), legend.keys(), loc='lower center', ncol=ncol, frameon=False, fontsize=9,
               labelcolor=INK_2)
    fig.tight_layout(rect=(0, (0.06 + 0.22 * legend_rows) / fig_h, 1, 1))
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target-study', default='L')
    ap.add_argument('--results', default='exp/results')
    ap.add_argument('--out', default='exp/analysis')
    args = ap.parse_args()
    out_dir = ROOT / args.out / args.target_study
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(ROOT / args.results, args.target_study)
    subj = {metric: per_subject(df, metric) for metric in METRICS}
    summary = pd.concat([s.groupby(['pretrain', 'method', 'frac'])[metric]
                         .agg(mean='mean', std='std', n='count').reset_index().assign(metric=metric)
                         for metric, s in subj.items()], ignore_index=True)
    tests = pd.concat([paired_tests(s, metric) for metric, s in subj.items()], ignore_index=True)
    timing = (df[df.train_s > 0].groupby(['method', 'frac'])[['train_s', 'passes']].mean().reset_index())

    summary.to_csv(out_dir / 'summary.csv', index=False)
    tests.to_csv(out_dir / 'tests.csv', index=False)
    timing.to_csv(out_dir / 'timing.csv', index=False)
    be = break_even(subj['auc'])
    be.to_csv(out_dir / 'break_even.csv', index=False)
    headline = headline_settings(summary)
    for metric in METRICS:
        plot_curves(summary, metric, df.target.nunique(), out_dir / f'curve_{metric}.png')
        if headline:    # compact figure for the report: the largest draw of each source domain
            plot_curves(summary, metric, df.target.nunique(), out_dir / f'curve_{metric}_main.pdf',
                        settings=headline, panel=(4.3, 2.9))

    pd.set_option('display.width', 200)
    print(summary[summary.metric == 'auc'].pivot_table(index=['pretrain', 'method'], columns='frac', values='mean').round(4))
    print('\nBreak-even (mean AUC >= fully calibrated sLDA):')
    print(be.drop_duplicates(['pretrain', 'method'])[['pretrain', 'method', 'break_even_frac']].to_string(index=False)
          if len(be) else '  needs baseline results')
    print(f'\nWritten to {out_dir}')


if __name__ == '__main__':
    main()
